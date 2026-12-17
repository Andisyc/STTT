"""Compare counterfactual predictions, then execute one WM-guided edit without a physical line search."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .motion import motion_prefix
from .paired_capture import nominal_session, run_branch
from .paired_data import take
from .paired_response import predict_branch
from .planner_film import apply_film

HORIZONS = (10, 20, 40)
TOLERANCE = (.01, .01, .02)
CONDITIONS = ((.22, 0.), (.22, .35), (.22, -.35), (.34, 0.), (.34, -.8), (.34, .8))


def _response(deltas):
    pose = motion_prefix(deltas)[:, :, HORIZONS]
    return pose[:, 1] - pose[:, 0]


def _scores(predicted, truth, shuffle):
    scale = predicted.new_tensor(TOLERANCE)
    y, p = truth / scale, predicted / scale
    signal = y.square().sum()
    valid = y.norm(dim=-1) > 1e-6
    if not bool(valid.any()):
        raise ValueError('no measurable physical response')
    ratio = p[valid].norm(dim=-1) / y[valid].norm(dim=-1)
    return {
        'count': len(y), 'direction_count': int(valid.sum()),
        'median_cosine': float(F.cosine_similarity(p[valid], y[valid]).median()),
        'median_norm_ratio': float(ratio.median()),
        'relative_sse': float((p - y).square().sum() / signal),
        'shuffled_relative_sse': float((p[shuffle] - y).square().sum() / signal),
        'rmse_m_m_rad': (predicted - truth).square().mean(0).sqrt().tolist(),
    }


@torch.no_grad()
def evaluate_forks(rollout, holdout, *, draws, seed, path):
    """Compare only new layer-1 FiLM edits. Permute alternatives within the same physical start."""
    rows = take(holdout, holdout['kind'] == 0)
    origins = rows['origin']
    shuffle = torch.empty_like(origins)
    for origin in origins.unique():
        idx = torch.where(origins == origin)[0]
        if len(idx) < 2:
            raise ValueError('shuffle control needs at least two layer-1 edits per start')
        shuffle[idx] = idx.roll(1)
    truth = _response(rows['delta'])
    estimates = []
    for start in range(0, len(truth), 16):
        b = take(rows, slice(start, start + 16))
        samples = []
        for draw in range(draws):
            stream = seed + start * draws + draw
            old = predict_branch(rollout, b, b['commands'][:, 0], None, None, seed=stream, train_wm=False)
            new = predict_branch(rollout, b, b['commands'][:, 1], b['weights'], b['layer'], seed=stream, train_wm=False)
            samples.append(_response(torch.stack((old[0], new[0]), 1)))
        estimates.append(torch.stack(samples).mean(0))
    predicted = torch.cat(estimates)
    torch.save(dict(physical=truth, predicted=predicted, shuffle=shuffle, origin=origins, horizons=HORIZONS), path)
    result = {str(h): _scores(predicted[:, i], truth[:, i], shuffle) for i, h in enumerate(HORIZONS)}
    final = result['40']
    result['passes_40'] = (final['median_cosine'] >= .6 and .6 <= final['median_norm_ratio'] <= 1.4
                           and final['relative_sse'] < .6 and final['relative_sse'] < final['shuffled_relative_sse'])
    return result


def _schedule():
    rows = torch.tensor([(v, 0., w) for v, w in CONDITIONS], dtype=torch.float64)
    commands = rows[:, None].repeat(1, 100, 1)
    alpha = torch.arange(1, 11, dtype=rows.dtype)[None, :, None] / 10
    commands[1:, :10] = torch.lerp(rows[:-1, None], rows[1:, None], alpha)
    return commands.float().flatten(0, 1)


def _endpoint(values):
    return motion_prefix(values)[:, -1]


def _tracking(trace, commands):
    measured = _endpoint(trace['delta'].view(6, 100, 3))
    target = _endpoint(commands.view(6, 100, 3) * .02)
    errors = measured - target
    errors[:, 2] = torch.atan2(errors[:, 2].sin(), errors[:, 2].cos())
    cost = (errors / errors.new_tensor(TOLERANCE)).square().mean(-1)
    xy_cm = errors[:, :2].norm(dim=1) * 100
    yaw_deg = errors[:, 2].abs().rad2deg()
    return dict(cost=float(cost.mean()), cost_by_condition=cost.tolist(),
                mean_xy_cm=float(xy_cm.mean()), mean_yaw_deg=float(yaw_deg.mean()),
                fast_turn_yaw_deg=float(yaw_deg[-2:].mean()), xy_cm=xy_cm.tolist(), yaw_deg=yaw_deg.tolist(),
                measured_m_m_rad=measured.tolist(), target_m_m_rad=target.tolist(), peak_tilt_deg=float(trace['peak_tilt_deg']))


def _planner_windows(rollout, trace, commands):
    # Two decisions per condition. At decision tick t, the last observation follows action t-1.
    starts = (torch.arange(6)[:, None] * 100 + torch.tensor([30, 60])).flatten()
    past = starts[:, None] + torch.arange(-30, 0)
    future = starts[:, None] + torch.arange(40)
    rows = dict(obs=trace['body'][past], source=rollout.env_to_source(trace['actions'][past]),
                valid=torch.ones_like(past, dtype=torch.bool), ego=trace['delta'][past],
                ego_valid=torch.ones_like(past[..., None], dtype=torch.bool), ego_age=torch.zeros_like(past[..., None], dtype=torch.float32))
    return rows, commands[future], _endpoint(trace['delta'][future])


@torch.no_grad()
def _bounded_edit(rollout, rows, commands, direction, limit):
    # Bound changes in physical joint references at the observed starts, not parameter norm alone.
    def reference():
        return rollout.planner_references(rows['obs'], rows['source'], rows['valid'], commands[:, 0])[..., 6:35]

    original = reference()
    n = len(original)
    layers = torch.ones(n, dtype=torch.long)
    edit = direction / direction.norm().clamp_min(1e-10)
    for _ in range(8):
        with apply_film(rollout.policy, commands[:, :1], edit.expand(n, -1, -1), layers):
            peak = float((reference() - original).abs().max() / rollout.position_scale)
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError('no finite nonzero change to the Planner references')
        if peak <= limit:
            return edit, peak
        edit = edit * (.99 * limit / peak)
    raise ValueError('could not bound the Planner reference change')


def _planner_step(rollout, trace, commands, *, seed, draws, limit):
    rows, cmd, measured = _planner_windows(rollout, trace, commands)
    # Ground the value at the observed baseline. Only the derivative comes from the WM.
    residual = measured - _endpoint(cmd * .02)
    weights = torch.zeros(6, 128, requires_grad=True)
    layers = torch.ones(len(cmd), dtype=torch.long)
    gradient = torch.zeros_like(weights)
    for draw in range(draws):
        motion, _, _ = predict_branch(rollout, rows, cmd, weights.expand(len(cmd), -1, -1), layers,
                                      seed=seed + draw, train_wm=False)
        pose = _endpoint(motion)
        objective = ((residual + (pose - pose.detach())) / pose.new_tensor(TOLERANCE)).square().mean()
        gradient.add_(torch.autograd.grad(objective, weights)[0] / draws)
    return _bounded_edit(rollout, rows, cmd, -gradient, limit)


def evaluate_planner(rollouts, root, policy, wm, output, *, seed, draws, limit):
    """Freeze each single edit before replaying the full schedule. No holdout labels select the step."""
    from ..path_following import command_evaluation_probe as fork

    commands = _schedule()
    with nominal_session(root, policy, wm, seed) as sim:
        snapshot, playback = fork._capture(sim), fork._playback_copy(sim.controller)
        baseline = run_branch(sim, commands, torch.zeros(6, 128), 1)
        result = {'conditions_v_w': CONDITIONS, 'unmodified': _tracking(baseline, commands)}
        torch.save(dict(commands=commands, **baseline), output / 'unmodified.pt')
        for name, rollout in rollouts.items():
            edit, peak = _planner_step(rollout, baseline, commands, seed=seed, draws=draws, limit=limit)
            fork._restore(sim, snapshot)
            sim.bind_controller(fork._playback_copy(playback))
            trace = run_branch(sim, commands, edit, 1)
            torch.testing.assert_close(trace['obs'], baseline['obs'], rtol=0, atol=0)
            result[name] = dict(_tracking(trace, commands), reference_peak_rad=peak,
                                beta_norm=float(edit.norm()))
            torch.save(dict(commands=commands, beta=edit, layer=1, **trace), output / name / 'planner.pt')
        base = result['unmodified']
        for name in rollouts:
            row = result[name]
            row['improves_cost_and_fast_turn'] = (row['cost'] < base['cost']
                                                  and row['fast_turn_yaw_deg'] < base['fast_turn_yaw_deg'])
        return result
