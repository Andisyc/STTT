"""Fit a separate linear joint-velocity readout on frozen, episode-disjoint MuJoCo data."""
from __future__ import annotations

import numpy as np
import torch

from ..world_model.reference import categorical_sample
from ..world_model.types import LatentState
from .command_evaluation import _load_check
from .command_evaluation_probe import _physical_pair, _rollout_with_velocity, motion_difference


def _start(updater, window, seed):
    histories, ego = updater._history(window)
    rng = updater._generator(seed)
    start = updater.rollout.encode_command_start(*histories, window.start.command, **ego, generator=rng)
    return start.latent, rng


def _features(model, previous, action, observation, field, rng):
    # Both readers consume exactly the same sampled code AND recurrent belief.
    state = rng.get_state()
    prior, _ = model.prior(previous, action, generator=rng)
    rng.set_state(state)
    post, _, _ = model.posterior(previous, action, observation, generator=rng)
    rows = {'target': observation[:, field]}
    for name, latent in [('prior', prior), ('posterior', post)]:
        rows[name] = latent.feature()
        rows[name + '_original'] = model.decode(latent)[:, field]
    return rows, post


def _window_rows(updater, window, field, seed):
    previous, rng = _start(updater, window, seed)
    actions, observations = (torch.as_tensor(window.sequence[k], device=previous.belief.device,
                             dtype=previous.belief.dtype) for k in ('actions', 'observations'))
    for i in range(len(actions)):
        rows, previous = _features(updater.model, previous, actions[i:i+1], observations[i+1:i+2], field, rng)
        yield rows


def _fit(rows):
    # Dual ridge regression with an intercept; fixed regularization, no validation labels used.
    x, y = (torch.cat([r[k] for r in rows]).double() for k in ('posterior', 'target'))
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    gram = x @ x.T
    ridge = .05 * gram.diagonal().mean().item()
    gram.diagonal().add_(ridge)
    w = x.T @ torch.cholesky_solve(y - my, torch.linalg.cholesky(gram))
    return lambda z: ((z.double() - mx) @ w + my).to(z), ridge


def _paired_delta(updater, window, actions, frames, seed, field, predict, reference=None):
    rows = []
    for action, frame in zip(actions, frames, strict=True):
        z, rng = _start(updater, window, seed)
        row, _ = _features(updater.model, z, z.belief.new_tensor(action[None]),
                           z.belief.new_tensor(frame[None]), field, rng)
        rows.append(row)
    truth = rows[1]['target'] - rows[0]['target']
    result = {'measured_rms': _rms(truth)}
    for name in ('prior', 'posterior'):
        old, new = rows
        orig = new[name + '_original'] - old[name + '_original']
        if reference is not None:
            torch.testing.assert_close(orig[0], orig.new_tensor(reference[name]), rtol=1e-4, atol=1e-7)
            torch.testing.assert_close(truth[0], truth.new_tensor(reference['mujoco']), rtol=1e-5, atol=1e-7)
        result[name] = {head: {'error_rms': _rms(d - truth), 'cosine': torch.nn.functional.cosine_similarity(d, truth).item()}
                        for head, d in [('original', orig), ('readout', predict(new[name]) - predict(old[name]))]}
    return result


def _rms(x):
    return x.square().mean().sqrt().item()


def _resample_tick7(model, one_step, logits, field, draw, rng, count=1024):
    # Repeat only the production categorical draw. Belief, action and probabilities stay fixed.
    rng.set_state(draw)
    state = categorical_sample(logits.expand(count, -1, -1), model.config.unimix, generator=rng)
    velocity = model.decode(LatentState(state, one_step.belief.expand(count, -1)))[:, field]
    torch.testing.assert_close(state[:1], one_step.state)
    return velocity, state.argmax(-1)


def _crossed_traces(u, window, actions, frames, field, predict, seed):
    """Replay identical physical inputs for both latent sources, then intervene on velocity alone."""
    model = u.model
    pairs = {}
    corrected_tick7 = []
    tick7_draws = []
    for branch in range(2):
        prior, rng = _start(u, window, seed)
        post, post_rng = _start(u, window, seed)
        obs = torch.as_tensor(frames[branch], device=prior.belief.device, dtype=prior.belief.dtype)
        env = torch.as_tensor(actions[branch], device=obs.device, dtype=obs.dtype)
        traces = {}
        for k in range(1, len(obs)):
            # Private RNG streams begin identically; each transition consumes one draw per group.
            if k == 6:  # frames[0] is tick 1; post has seen observations only through tick 6.
                draw = rng.get_state()
                one_step, logits = model.prior(post, env[k-1:k], generator=rng)
                tick7_draws.append(_resample_tick7(model, one_step, logits, field, draw, rng))
                rng.set_state(draw)  # same seventh-tick draw on the uncorrected path
                corrected_tick7.append(model.decode(one_step)[:, field])
            prior, _ = model.prior(prior, env[k-1:k], generator=rng)
            post, _, _ = model.posterior(post, env[k-1:k], obs[k:k+1], generator=post_rng)
            for name, z in (('prior', prior), ('posterior', post)):
                for head, value in (('original', model.decode(z)[:, field]), ('readout', predict(z.feature()))):
                    traces.setdefault(name + '_' + head, [obs[:1, field]]).append(value)
        for key, trace in traces.items():
            pairs.setdefault(key, []).append(torch.cat(trace))
    truth = obs.new_tensor(frames[:, :, field])
    delta = truth[1, 1:] - truth[0, 1:]
    scores = {}
    for key, pair in pairs.items():
        v = torch.stack(pair)
        error = (v[1, 1:] - v[0, 1:]) - delta
        poses, _ = _rollout_with_velocity(u, window, seed, v, field)
        scores[key] = {'velocity_delta_rmse': _rms(error), 'velocity_rmse': _rms(v[:, 1:] - truth[:, 1:]),
                       'tick_delta_rmse': error.square().mean(-1).sqrt().tolist(),
                       'yaw_change_deg': float(np.rad2deg(motion_difference(poses[1], poses[0])[2]))}
    result = {'seed': seed, 'true_velocity_delta_rms': _rms(delta), 'cases': scores}
    if corrected_tick7:
        observed = delta[5]  # delta[0] is the new-minus-old velocity at tick 2
        corrected = (corrected_tick7[1] - corrected_tick7[0]).squeeze(0)
        result['tick6_to_7'] = {
            'measured_delta_rms': _rms(observed),
            'free_prior_error': scores['prior_original']['tick_delta_rmse'][5],
            'corrected6_prior7_error': _rms(corrected - observed),
            'observed7_posterior_error': scores['posterior_original']['tick_delta_rmse'][5],
        }
        (old_v, old_code), (new_v, new_code) = tick7_draws
        diff = new_v - old_v
        errors = (diff - observed).square().mean(-1).sqrt()
        torch.testing.assert_close(diff[0], corrected, rtol=1e-4, atol=1e-6)
        changed = (old_code != new_code).any(-1)
        signal = _rms(observed)
        result['tick7_sampling'] = {
            'draws': len(errors), 'median_error': errors.quantile(.5).item(),
            'p95_error': errors.quantile(.95).item(), 'max_error': errors.max().item(),
            'mean_prediction_error': _rms(diff.mean(0) - observed),
            'over_signal': (errors > signal).sum().item(),
            'over_5x_signal': (errors > 5 * signal).sum().item(),
            'changed_code': changed.sum().item(),
            'over_5x_with_changed_code': ((errors > 5 * signal) & changed).sum().item(),
        }
    return result


@torch.no_grad()
def evaluate_readout(session, cfg, route, target_window, action_streams, policy_frames, seed, reference):
    actions = [stream[0] for stream in action_streams]
    frames = policy_frames[:, 1]
    ctl = session.controller
    ctl.freeze_for_evaluation()
    u = ctl.updater
    counters = u.update_counters()
    layout = (u.rollout.preprocessing['observation_layout'] if u.rollout.spec.family == 'legacy' else
              [('gyro', 3), ('dof_pos', 29), ('dof_vel', 29), ('gravity', 3)])
    offset = 0
    for name, width in layout:
        if name == 'dof_vel' and width == 29:
            field = slice(offset, offset + width)
            break
        offset += width
    else:
        raise ValueError('expected a recorded 29-joint velocity field')
    h, n = u.window_steps, route.total_control_steps
    train, heldout = [], []
    # Reset both physics and policy histories per trajectory. Interleave command-table
    # offsets across splits; hold out whole trajectories, not frames from the fit data.
    train_phases = (1, 4, 7, 10, 2, 5, 8, 11)
    steps = 12 * h
    def collect(phase):
        session.reset()
        start = phase * n // 12
        windows = []
        ctl.on_window = windows.append
        try:
            for tick in range(steps):
                cmd = route.command_at_control_step((start + tick) % n)
                session.set_external_command(cmd[None, :])
                session.step_once()
                _load_check(session, cfg.payload_kg)
        finally:
            ctl.on_window = None
        if len(windows) * h != steps:
            raise RuntimeError('incomplete readout trajectory')
        return [r for j, window in enumerate(windows) for r in
                _window_rows(u, window, field, 10000 + phase * steps + j)]

    for phase in train_phases:
        train.extend(collect(phase))
    predict, ridge = _fit(train)
    for phase in (3, 6, 9):
        start = phase * n // 12
        samples = collect(phase)
        score = {'route_offset': start, 'ticks': len(samples)}
        truth = torch.cat([r['target'] for r in samples])
        for name in ('prior', 'posterior'):
            score[name] = {'original_rmse': _rms(torch.cat([r[name + '_original'] for r in samples]) - truth),
                           'readout_rmse': _rms(predict(torch.cat([r[name] for r in samples])) - truth)}
        # The published actor is NEW; the second physical fork executes the OLD actor.
        cmds = np.stack([route.command_at_control_step((start + steps + i) % n) for i in range(h)])
        old_actions = np.empty((h, 29), np.float32)
        fork_frames = np.empty((2, h, frames.shape[-1]), dtype=frames.dtype)
        w, _, _ = _physical_pair(session, cmds, u.actor_snapshot()[1], target_window.theta_exec, cfg,
                                 after_env_actions=old_actions, policy_frames=fork_frames)
        score['paired_delta'] = _paired_delta(u, w, [old_actions[0], w.sequence['actions'][0]],
                                              fork_frames[::-1, 1], 20000 + phase, field, predict)
        heldout.append(score)
    # Reproduce the target probe's policy-computed ENV actions, not their near-identical
    # simulated samples. Even small first-tick rounding differences enter both decoders.
    computed = []
    histories, _ = u._history(target_window)
    published = u.actor_snapshot()[1]
    try:
        for theta, recorded in zip((target_window.theta_exec, published), actions, strict=True):
            u.layout.copy_to_(u._actor, theta)
            _, action = u.rollout.policy_step(*histories, target_window.start.command)
            torch.testing.assert_close(action[0], action.new_tensor(recorded), atol=1e-6, rtol=1e-5)
            computed.append(action[0].cpu().numpy())
    finally:
        u.layout.copy_to_(u._actor, published)
    target = _paired_delta(u, target_window, computed, frames, seed, field, predict, reference)
    crossed = [_crossed_traces(u, target_window, action_streams, policy_frames, field, predict, seed + i)
               for i in range(8)]
    # At the first transition the physical and imagined actions agree to playback precision.
    for source in ('prior', 'posterior'):
        for head in ('original', 'readout'):
            np.testing.assert_allclose(crossed[0]['cases'][source + '_' + head]['tick_delta_rmse'][0],
                                       target[source][head]['error_rms'], atol=1e-7, rtol=1e-4)
    if u.update_counters() != counters:
        raise RuntimeError('calibration weights changed during readout evaluation')
    return {'fit_episodes': 8, 'fit_frames': len(train), 'ridge': ridge, 'heldout': heldout,
            'target_tick2_delta': target, 'crossed_velocity_traces': crossed, 'snapshot_updates': counters}
