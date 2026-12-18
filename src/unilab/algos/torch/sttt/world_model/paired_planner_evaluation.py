"""0 kg Planner updates: one matched physical replay per frozen edit, never a physical line search."""
from __future__ import annotations

import math

import torch

from .motion import motion_prefix
from .paired_capture import BranchTerminated, _restore_playback, _snapshot, nominal_session, run_branch
from .paired_edits import apply_edits, blank_edit, edit_mask, initialize_edit
from .paired_response import predict_branch

CONDITIONS = ((.22, 0.), (.22, .35), (.22, -.35), (.34, 0.), (.34, -.8), (.34, .8))
TOLERANCE = (.01, .01, .02)
_INTERFACES = {'film_layer1': 0, 'lora_qv_rank2': 3}


class _PlannerFailure(ValueError):
    """An unscorable trajectory or an edit that cannot meet the reference budget."""


def _schedule():
    rows = torch.tensor([(v, 0., w) for v, w in CONDITIONS], dtype=torch.float64)
    commands = rows[:, None].repeat(1, 100, 1)
    alpha = torch.arange(1, 11, dtype=rows.dtype)[None, :, None] / 10
    commands[1:, :10] = torch.lerp(rows[:-1, None], rows[1:, None], alpha)
    return commands.float().flatten(0, 1)


def _endpoint(values):
    return motion_prefix(values)[:, -1]


def _tracking(trace, commands):
    if any(len(trace[key]) != len(commands) for key in ('body', 'actions', 'delta')):
        raise _PlannerFailure('incomplete physical schedule')
    measured = _endpoint(trace['delta'].view(len(CONDITIONS), 100, 3))
    target = _endpoint(commands.view(len(CONDITIONS), 100, 3) * .02)
    errors = measured - target
    errors[:, 2] = torch.atan2(errors[:, 2].sin(), errors[:, 2].cos())
    cost = (errors / errors.new_tensor(TOLERANCE)).square().mean(-1)
    tilt = float(trace['peak_tilt_deg'])
    if not math.isfinite(tilt) or not all(t.isfinite().all() for t in (cost, trace['body'], trace['actions'])):
        raise _PlannerFailure('nonfinite physical trajectory')
    xy_cm = errors[:, :2].norm(dim=1) * 100
    yaw_deg = errors[:, 2].abs().rad2deg()
    return dict(cost=float(cost.mean()), cost_by_condition=cost.tolist(),
                mean_xy_cm=float(xy_cm.mean()), mean_yaw_deg=float(yaw_deg.mean()),
                fast_turn_yaw_deg=float(yaw_deg[-2:].mean()), xy_cm=xy_cm.tolist(), yaw_deg=yaw_deg.tolist(),
                measured_m_m_rad=measured.tolist(), target_m_m_rad=target.tolist(), peak_tilt_deg=tilt)


def _planner_windows(rollout, trace, commands):
    # At decision tick t, the last observation follows action t-1. Include the entire
    # command ramp inside each switch window, with ten preceding ticks of motion.
    blocks = torch.arange(len(CONDITIONS)) * 100
    steady = (blocks[:, None] + torch.tensor([30, 60])).flatten()
    starts = torch.cat((steady, blocks[1:] - 10))
    past = starts[:, None] + torch.arange(-30, 0)
    future = starts[:, None] + torch.arange(40)
    rows = dict(obs=trace['body'][past], source=rollout.env_to_source(trace['actions'][past]),
                valid=torch.ones_like(past, dtype=torch.bool), ego=trace['delta'][past],
                ego_valid=torch.ones_like(past[..., None], dtype=torch.bool),
                ego_age=torch.zeros_like(past[..., None], dtype=torch.float32))
    return rows, commands[future], _endpoint(trace['delta'][future])


@torch.no_grad()
def _bounded_edit(rollout, rows, commands, current, direction, limit):
    """Match joint-reference steps across interfaces on the current policy's observed starts."""
    def reference(edit):
        with apply_edits(rollout.policy, commands[:, :1], edit.expand(len(commands), -1)):
            return rollout.planner_references(rows['obs'], rows['source'], rows['valid'], commands[:, 0])[..., 6:35]

    norm = direction.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise _PlannerFailure('no finite nonzero Planner gradient')
    unit = direction / norm
    original = reference(current)
    # Vary only the length of the fixed WM direction. LoRA's response can be
    # nonlinear, so bracket the target if proportional rescaling overshoots.
    gain, low, high = 1., 0., math.inf
    for _ in range(16):
        candidate = current + gain * unit
        peak = float((reference(candidate) - original).abs().amax()) / rollout.position_scale
        if not math.isfinite(peak) or peak <= 0:
            raise _PlannerFailure('no finite nonzero change to the Planner references')
        if .98 * limit <= peak <= limit:
            return candidate, peak
        if peak > limit:
            high = gain
        else:
            low = gain
        gain *= .99 * limit / peak
        if not low < gain < high:
            gain = (low + high) / 2
    raise _PlannerFailure(f'could not match reference budget {limit:g} rad (last peak {peak:g} rad)')


def _planner_step(rollout, trace, commands, current, kind, *, seed, draws, limit):
    rows, cmd, measured = _planner_windows(rollout, trace, commands)
    residual = measured - _endpoint(cmd * .02)
    mask = edit_mask(rollout.policy, kind)
    active = current[mask].requires_grad_()
    gradient = torch.zeros_like(active)
    for draw in range(draws):
        edit = current.masked_scatter(mask, active)
        motion, _, _ = predict_branch(rollout, rows, cmd, edit.expand(len(cmd), -1),
                                      seed=seed + draw, train_wm=False)
        # Ground the residual in this round's physical replay; only its derivative comes from the WM.
        pose = _endpoint(motion)
        objective = ((residual + (pose - pose.detach())) / pose.new_tensor(TOLERANCE)).square().mean()
        gradient.add_(torch.autograd.grad(objective, active)[0], alpha=1. / draws)
    direction = torch.zeros_like(current).masked_scatter_(mask, -gradient)
    return _bounded_edit(rollout, rows, cmd, current, direction, limit)


def _improves(metrics, reference):
    return (metrics['cost'] < reference['cost']
            and metrics['fast_turn_yaw_deg'] < reference['fast_turn_yaw_deg'])


def evaluate_planner(rollouts, root, policy, wm, output, *, seed, draws, limit, rounds=3):
    """Replay all arms from one reset. Round one also serves as the single-update evaluation."""
    if rounds < 1 or draws < 1 or not 0 < limit <= .08:
        raise ValueError('expected positive rounds and draws and a reference budget in (0, .08] rad')
    commands = _schedule()
    result = dict(conditions_v_w=CONDITIONS, requested_rounds=rounds, reference_limit_rad=limit, status='complete')
    with nominal_session(root, policy, wm, seed) as sim:
        reset = _snapshot(sim)
        actor = sim.controller.policy
        try:
            baseline = run_branch(sim, commands, blank_edit(actor))
            base = _tracking(baseline, commands)
        except (BranchTerminated, _PlannerFailure) as exc:
            result.update(status='failed', unmodified=dict(status='failed', reason=str(exc)))
            return result
        torch.save(dict(commands=commands, **baseline), output / 'unmodified.pt')
        result['unmodified'] = dict(base, status='complete', artifact='unmodified.pt')

        for interface, kind in _INTERFACES.items():
            # Initialize once: in particular every WM starts with identical LoRA A and zero B.
            initial = initialize_edit(actor, kind, torch.Generator().manual_seed(seed))
            for name, rollout in rollouts.items():
                arm = dict(kind=kind, status='complete', rounds=[])
                result.setdefault(name, {})[interface] = arm
                current, trace, previous = initial, baseline, base
                for number in range(1, rounds + 1):
                    stream = seed + (number - 1) * draws
                    row = dict(round=number, seed=stream)
                    arm['rounds'].append(row)
                    try:
                        edit, peak = _planner_step(rollout, trace, commands, current, kind,
                                                   seed=stream, draws=draws, limit=limit)
                        row.update(reference_peak_rad=peak, step_norm=float((edit - current).norm()),
                                   edit_norm=float(edit.norm()))
                        _restore_playback(sim, reset)
                        trace = run_branch(sim, commands, edit)
                        torch.testing.assert_close(trace['obs'], baseline['obs'], rtol=0, atol=0)
                        metrics = _tracking(trace, commands)
                    except (BranchTerminated, _PlannerFailure) as exc:
                        row.update(status='failed', reason=str(exc))
                        arm['status'] = result['status'] = 'failed'
                        break
                    artifact = f'{name}/planner_{interface}_round{number}.pt'
                    torch.save(dict(commands=commands, kind=kind, edit=edit, previous_edit=current, **trace),
                               output / artifact)
                    row.update(metrics, status='complete', artifact=artifact,
                               improves_cost_and_fast_turn=_improves(metrics, base),
                               improves_vs_previous=_improves(metrics, previous))
                    current, previous = edit, metrics
    return result
