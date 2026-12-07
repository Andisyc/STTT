"""Cold diagnostic branches, never called by online calibration or during the Gerono pass."""
from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager

import numpy as np
import torch

from unilab.algos.torch.sttt.world_model.planner_diagnostics import capture_rng, replay_rng
from unilab.algos.torch.sttt.world_model.sequence_collection import _path_delta
from .evaluation import _truth
from .planner_lora import adapter_parameters, load_adapter_state


def window_digest(window):
    # Exclude timestamps/IDs: resetting the clock must not relabel training evidence as held out.
    digest = hashlib.sha256()
    for key in ('observations', 'actions', 'source_actions', 'commands'):
        digest.update(np.ascontiguousarray(window.sequence[key]))
    return digest.hexdigest()


def motion_difference(after, before):
    diff = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    diff[2] = np.arctan2(np.sin(diff[2]), np.cos(diff[2]))
    return diff


def direction_score(before, after, target, predicted, weights):
    residual = motion_difference(before, target)
    changed = motion_difference(after, before)
    def loss(error):
        return float(.5 * np.dot(weights, error**2))
    def cosine(a, b):
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.clip(np.dot(a, b) / scale, -1, 1)) if scale > 0 else None
    return {'real_before': before.tolist(), 'real_after': after.tolist(), 'target': target.tolist(),
            'real_direction': changed.tolist(), 'predicted_Jd': predicted.tolist(),
            'real_loss_before': loss(residual), 'real_loss_after': loss(motion_difference(after, target)),
            'linearized_loss_after': loss(motion_difference(before + predicted, target)),
            'direction_cosine_weighted': cosine(np.sqrt(weights) * changed, np.sqrt(weights) * predicted),
            'direction_error_m_m_rad': motion_difference(predicted, changed).tolist()}


def _matched_motion(before, after, target, forecast, weights):
    """All three estimates use the same physical change; only the first two are Jd."""
    old_residual, new_residual = motion_difference(before, target), motion_difference(after, target)
    before_loss = .5 * np.dot(weights, old_residual**2)
    after_loss = .5 * np.dot(weights, new_residual**2)
    measured = motion_difference(after, before)
    def agreement(predicted):
        error = motion_difference(predicted, measured)
        denominator = np.sqrt(np.dot(weights, measured**2) * np.dot(weights, predicted**2))
        return {'direction_error_m_m_rad': error.tolist(), 'direction_loss': float(.5 * np.dot(weights, error**2)),
                'direction_cosine_weighted': (float(np.clip(np.dot(weights * measured, predicted) / denominator,
                                                            -1., 1.)) if denominator > 0 else None)}

    linear = {}
    for method in ('anchored', 'free'):
        jd = np.asarray(forecast[f'{method}_Jd'])
        remaining = motion_difference(before + jd, target)
        linear[method] = {'Jd': jd.tolist(), 'linearized_loss_after': float(.5 * np.dot(weights, remaining**2)),
                          **agreement(jd)}
    old, new = forecast['free_wm_before'], forecast['free_wm_after']
    nonlinear = motion_difference(new, old)
    return {'real_before': before.tolist(), 'real_after': after.tolist(), 'target': target.tolist(),
            'real_residual_before_m_m_rad': old_residual.tolist(), 'real_residual_after_m_m_rad': new_residual.tolist(),
            'absolute_error_reduction_m_m_rad': (np.abs(old_residual) - np.abs(new_residual)).tolist(),
            'real_direction': measured.tolist(), 'real_loss_before': float(before_loss),
            'real_loss_after': float(after_loss), 'actual_residual_loss_improvement': float(before_loss - after_loss),
            'linear': linear, 'free_nonlinear': {'before': old, 'after': new, 'change': nonlinear.tolist(),
                                                **agreement(nonlinear)}}


def matched_step_report(updater, window, theta_before, theta_after, seed, before, after, segment_motion):
    if torch.equal(theta_before, theta_after):
        raise ValueError('matched diagnostics require a nonzero applied Planner step')
    if not window.segments:
        return {'available': False, 'reason': 'no_valid_tracking_segments'}
    forecast = updater.probe_matched_step(window, theta_before, theta_after, seed=seed)
    weights = np.asarray(updater.config.axis_weights)
    old, new = segment_motion
    segments = [{'ticks': [a, b], **_matched_motion(x, y, target, prediction, weights)}
                for (a, b), x, y, target, prediction in zip(window.segments, old, new, window.segment_targets,
                                                           forecast['segments'], strict=True)]
    return {'available': True, **_matched_motion(before, after, window.command_delta, forecast, weights),
            'segments': segments, 'segment_loss_improvement': sum(s['actual_residual_loss_improvement']
                                                                  for s in segments)}


def _playback_copy(playback):
    # Own all episode-local histories, masks, pending actions/reset state. The policy itself
    # is shared deliberately: only its manifested Planner parameters are swapped per fork.
    plain = copy.copy(playback)
    plain.future_transform = lambda query: query.planner_future
    return copy.deepcopy(plain, {id(plain.policy): plain.policy})


class _RecordedCommands:
    def __init__(self, playback, commands, frames=None):
        self.playback, self.commands, self.index = playback, commands, 0
        self.frames = frames

    def act(self, observation, command):
        # The official 7D command includes phase; the fork cannot substitute a different
        # phase or zero-pad it. Proprioception and SOURCE action histories evolve normally.
        if self.frames is not None:
            self.frames[self.index] = self.playback.project_observation(observation)[0].detach().cpu().numpy()
        row = self.commands[self.index:self.index + 1]
        self.index += 1
        return self.playback.act(observation, row)

    def on_env_step(self, **kwargs):
        return self.playback.on_env_step(**kwargs)


def _capture(session):
    wrapper = session.wrapped_env
    return (session.env.capture_rollout_snapshot(), session.step_count, wrapper.episode_lengths.clone(),
            wrapper.episode_returns.clone())


def _restore(session, state):
    snapshot, session.step_count, lengths, returns = state
    session.env.restore_rollout_snapshot(snapshot)  # Includes task histories and Python/NumPy RNG.
    session.wrapped_env.episode_lengths.copy_(lengths)
    session.wrapped_env.episode_returns.copy_(returns)
    session.refresh_observation()  # Read the restored owner, never refresh/resample the environment.


@contextmanager
def _same_rng(policy, rng, mps):
    old = torch.mps.get_rng_state() if mps is not None else None
    try:
        if mps is not None:
            torch.mps.set_rng_state(mps)
        with replay_rng(policy, rng):
            yield
    finally:
        if old is not None:
            torch.mps.set_rng_state(old)


def _mean_sample_candidate(updater, window, diagnostics, prior_cov, draws):
    """Same measured error, start posterior and pre-window P; average J before a single solve."""
    theta = window.theta_exec
    error = updater.solver.theta.new_tensor(diagnostics['measured_error'])
    seed = diagnostics['seed']
    _, total = updater._forecast_at(window, theta, seed, jacobian=True)
    def solve(j):
        j = j.to(prior_cov)
        step, norm, variance, _ = updater.solver._bounded_step(j, error, prior_cov @ j.T)
        return theta.to(step) + step, norm, variance, (j @ step).tolist()

    single, _, _, _ = solve(total)
    torch.testing.assert_close(single, updater.solver.theta, atol=1e-7, rtol=1e-5)
    for offset in range(1, draws):
        _, j = updater._forecast_at(window, theta, seed, jacobian=True, prior_seed=(seed + offset) % 2**63)
        total.add_(j)
    return solve(total.div_(draws))


def _replay_env_actions(session, origin, commands, actions, mass):
    """Apply recorded ENV actions at the same wrapper boundary as step_once, without a policy call."""
    from .command_evaluation import _load_check
    _restore(session, origin)
    start = _truth(session.env)
    rows = torch.as_tensor(actions, device=session.device)
    for command, row in zip(commands, rows, strict=True):
        session.set_external_command(command[None, :3])
        session.obs, _, _, _ = session.wrapped_env.step(row.unsqueeze(0))
        session.step_count += 1
        _load_check(session, mass)
        np.testing.assert_array_equal(session.info['current_actions'][0], row.detach().cpu().numpy())
    return _path_delta(start, _truth(session.env))


def _physical_pair(session, commands, before, after, cfg, *, after_env_actions=None, policy_frames=None,
                   sample_comparison=None, action_replay=None, velocity_swap=None, forecast_seed=None,
                   segment_motion=None):
    """Replay a measured window with two policies. With after=None, use its own committed update."""
    from .command_evaluation import _load_check
    ctl = session.controller
    updater = ctl.updater
    version, reference = updater.actor_snapshot()
    if (ctl.frozen != (after is not None) or ctl.backlog or not ctl.collector.at_boundary
            or not torch.equal(before, reference)):
        raise RuntimeError('paired fork requires the executing actor at an idle window boundary')
    if after is not None and torch.equal(before, after):
        raise ValueError('physical fork requires different old and new Planner weights')
    if sample_comparison is not None:
        if updater.config.algorithm != 'recursive_v5' or after is not None or not torch.equal(before, updater.solver.theta):
            raise RuntimeError('sample comparison requires a synchronous pre-update solver')
        prior_cov = updater.solver.P.clone()
    origin = _capture(session)
    histories = _playback_copy(ctl.playback)
    rng = capture_rng(histories.policy)
    mps = torch.mps.get_rng_state() if updater.rollout.device.type == 'mps' else None
    windows = []
    ctl.on_window = windows.append
    try:
        for row in commands:
            session.set_external_command(row[None, :3])
            session.step_once()
            _load_check(session, cfg.payload_kg)
    finally:
        ctl.on_window = None
    if len(windows) != 1:
        raise ValueError('the diagnostic did not collect exactly one full, simulation-aligned physical window')
    window = windows[0]
    if not np.allclose(window.sequence['commands'][:, :3], commands[:, :3], rtol=0, atol=1e-7):
        raise RuntimeError('diagnostic physical window did not receive the prescribed command table')
    current = _capture(session)
    parameters = adapter_parameters(histories.policy)
    reference = updater.actor_snapshot()[1]
    if after is None:
        ctl.flush_learning()
        published, reference = updater.actor_snapshot()
        if published != version + 1 or window.actor_version != version or torch.equal(before, reference):
            status = ctl.last_update.diagnostics.get('status', 'no nonzero step')
            raise RuntimeError(f'selected window did not commit a nonzero adjacent Planner step: {status}')
        after = reference
    candidates = [before, after]
    if sample_comparison is not None:
        candidate, norm, variance, predicted = _mean_sample_candidate(
            updater, window, ctl.last_update.diagnostics, prior_cov, sample_comparison['draws'])
        del prior_cov
        candidates.append(candidate)
        sample_comparison.update(step_norm=norm, sigma_sq=variance, predicted_Jd=predicted)
    measured = []
    split_ticks = {b for _, b in window.segments[:-1]} if segment_motion is not None else set()
    try:
        for branch, theta in enumerate(candidates):
            _restore(session, origin)
            updater.layout.copy_to_(parameters, theta)
            controller = _RecordedCommands(_playback_copy(histories), window.sequence['commands'],
                                           None if policy_frames is None or branch > 1 else policy_frames[branch])
            session.bind_controller(controller)
            start = _truth(session.env)
            boundaries = {0: start} if segment_motion is not None and branch < 2 else None
            with _same_rng(histories.policy, rng, mps):
                for i, row in enumerate(commands):
                    session.set_external_command(row[None, :3])
                    session.step_once()
                    _load_check(session, cfg.payload_kg)
                    if boundaries is not None and i + 1 in split_ticks:
                        boundaries[i + 1] = _truth(session.env)
                    if branch == 0:
                        source = controller.playback.last_source_action.detach().cpu().numpy()[0]
                        actual = np.asarray(session.info['current_actions'])[0]
                        if (not np.allclose(source, window.sequence['source_actions'][i], rtol=1e-5, atol=1e-6)
                                or not np.allclose(actual, window.sequence['actions'][i], rtol=1e-5, atol=1e-6)):
                            raise RuntimeError('restored nominal branch does not reproduce recorded SOURCE/ENV actions')
                    elif branch == 1 and after_env_actions is not None:
                        after_env_actions[i] = session.info['current_actions'][0]
            end = _truth(session.env)
            measured.append(_path_delta(start, end))
            if boundaries is not None:
                boundaries[len(commands)] = end
                segment_motion.append([_path_delta(boundaries[a], boundaries[b]) for a, b in window.segments])
        if action_replay is not None:
            seed = ctl.last_update.diagnostics['seed'] if forecast_seed is None else forecast_seed
            simulated, forecast = [], []
            for theta, recorded, expected in zip((before, after),
                    (window.sequence['actions'], after_env_actions), measured[:2], strict=True):
                with _same_rng(histories.policy, rng, mps):
                    control = _replay_env_actions(session, origin, commands, recorded, cfg.payload_kg)
                np.testing.assert_allclose(control, expected, rtol=1e-5, atol=1e-7,
                                           err_msg='executed action replay did not recover physical endpoint')
                endpoint, imagined = updater._forecast_at(window, theta, seed, jacobian=False)
                forecast.append(endpoint.detach().cpu().numpy())
                with _same_rng(histories.policy, rng, mps):
                    simulated.append(_replay_env_actions(session, origin, commands, imagined, cfg.payload_kg))
            action_replay.update(ticks=len(commands), before=simulated[0].tolist(), after=simulated[1].tolist(),
                                 change=motion_difference(simulated[1], simulated[0]).tolist(),
                                 wm_change=motion_difference(forecast[1], forecast[0]).tolist())
        if velocity_swap is not None:
            metrics, swapped_actions = velocity_swap_window(
                updater, window, policy_frames, ctl.last_update.diagnostics, after_env_actions)
            velocity_swap.update(metrics)
            if action_replay is not None:
                endpoints = []
                for actions in swapped_actions:
                    with _same_rng(histories.policy, rng, mps):
                        endpoints.append(_replay_env_actions(session, origin, commands, actions, cfg.payload_kg))
                action_replay['with_measured_velocity'] = {
                    'before': endpoints[0].tolist(), 'after': endpoints[1].tolist(),
                    'change': motion_difference(endpoints[1], endpoints[0]).tolist()}
    finally:
        updater.layout.copy_to_(parameters, reference)
        session.bind_controller(ctl)
        _restore(session, current)
    if not np.allclose(measured[0], window.measured_delta, rtol=1e-5, atol=1e-6):
        raise RuntimeError('restored nominal branch does not reproduce the recorded physical displacement')
    if sample_comparison is not None:
        trial = measured.pop()
        sample_comparison.update(direction_score(measured[0], trial, window.command_delta,
            np.asarray(sample_comparison['predicted_Jd']), np.asarray(updater.config.axis_weights)))
    return window, *measured


def velocity_swap_window(updater, window, frames, diagnostics, after_actions):
    """Substitute measured velocity in decoded frames only; use the ordinary full WM forecast."""
    layout = (updater.rollout.preprocessing['observation_layout'] if updater.rollout.spec.family == 'legacy'
              else (('gyro', 3), ('dof_pos', 29), ('dof_vel', 29), ('gravity', 3)))
    offset = 0
    for name, width in layout:
        if name == 'dof_vel' and width == 29:
            field = slice(offset, offset + width)
            break
        offset += width
    else:
        raise ValueError('expected a 29-joint velocity field')
    np.testing.assert_allclose(frames[0, :, field], window.sequence['observations'][:-1, field], atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(frames[0, 0, field], frames[1, 0, field])
    poses, actions = _rollout_with_velocity(updater, window, diagnostics['seed'], frames[:, :, field], field)
    real_actions = actions[0].new_tensor(after_actions - window.sequence['actions'])
    action_error = ((actions[1] - actions[0]) - real_actions).square().mean(-1).sqrt().tolist()
    return {'ticks': len(action_error), 'wm_before': poses[0], 'wm_after': poses[1],
            'wm_change': motion_difference(poses[1], poses[0]).tolist(), 'action_delta_error_rms': action_error}, actions


def _rollout_with_velocity(updater, window, seed, velocities, field):
    poses, actions = [], []
    for branch, theta in enumerate((window.theta_exec, updater.actor_snapshot()[1])):
        measured = torch.as_tensor(velocities[branch], device=updater.rollout.device, dtype=updater.rollout.dtype)
        tick = 1  # Tick 0 already starts from measured history; decode produces the NEXT policy frame.
        def replace_velocity(_module, _inputs, body):
            nonlocal tick
            body[:, field] = measured[tick]
            tick += 1
            return body
        with updater.model.proprio_decoder.register_forward_hook(replace_velocity):
            pose, action = updater._forecast_at(window, theta, seed, jacobian=False)
        if tick != len(measured):
            raise RuntimeError('velocity substitution and action ticks were not aligned')
        poses.append(pose.tolist())
        actions.append(action)
    return poses, actions


def evaluate_heldout(session, cfg, snapshots, seed):
    """Compare identical out-of-fit windows under WM snapshots before/after later commands."""
    from .command_evaluation import _load_check
    if 'theta_after' not in snapshots:
        raise RuntimeError('calibration produced no nonzero applied Planner update to test')
    ctl = session.controller
    ctl.freeze_for_evaluation()
    updater = ctl.updater
    device = updater.rollout.device
    before, after = (snapshots[k].to(device) for k in ('theta_before', 'theta_after'))
    direction = after - before
    if not bool(direction.any()):
        raise ValueError('paired branches require an actual nonzero parameter update')
    commands = snapshots['calibration_commands']
    ends = np.cumsum(snapshots['calibration_ticks'])
    weights = np.asarray(updater.config.axis_weights)
    h = updater.window_steps
    off = snapshots['first_update_offset']
    def table(start, count):
        return commands[np.searchsorted(ends, np.arange(start, start + count), side='right')]
    # Revisit the precise committed update window (not a different target velocity).
    for row in table(0, off):
        session.set_external_command(row[None, :])
        session.step_once()
        _load_check(session, cfg.payload_kg)
    segments = []
    real, initial, changed = _physical_pair(session, table(off, h), before, after, cfg, segment_motion=segments)
    if window_digest(real) != snapshots['first_update_digest']:
        raise RuntimeError('reconstructed update origin differs from the actual calibration window')
    fitted = snapshots['first_window']
    if fitted.segments and fitted.segments != real.segments:
        raise RuntimeError('physical replay and original fit disagree on segment boundaries')
    version, wm_state = snapshots['first_wm']
    load_adapter_state(updater.model, wm_state)
    calibration = {'wm_version': version, 'seed': snapshots['first_update_seed'],
                   'window_sha256': snapshots['first_update_digest'],
                   **matched_step_report(updater, fitted, before, after, snapshots['first_update_seed'],
                                         initial, changed, segments)}
    cases = []
    for i, row in enumerate(commands):
        session.reset()
        # Approach each old command from a different, mixed-velocity warmup (not one
        # of its training segments). Enforce disjointness from *all* actual fit windows below.
        warmup = (row + commands[(i + 1) % len(commands)]) * .5
        for _ in range(h):
            session.set_external_command(warmup[None, :])
            session.step_once()
            _load_check(session, cfg.payload_kg)
        segments = []
        heldout, initial, changed = _physical_pair(session, np.broadcast_to(row, (h, 3)), before, after, cfg,
                                                  segment_motion=segments)
        digest = window_digest(heldout)
        if digest in snapshots['trained'] or any(case['window_sha256'] == digest for case in cases):
            raise ValueError('held-out probe overlaps a fit window or duplicates an earlier probe')
        scores = {}
        phases = {'before_calibration': (0, snapshots['before_calibration'])}
        if i in snapshots['after_command']:
            phases['after_own_command'] = snapshots['after_command'][i]
        phases['after_sequence'] = (snapshots['final_wm_version'], snapshots['after_sequence'])
        for phase, (version, wm_state) in phases.items():
            load_adapter_state(updater.model, wm_state)
            matched = matched_step_report(updater, heldout, before, after, seed + i, initial, changed, segments)
            if not matched['available']:
                raise ValueError('steady simulation holdout did not produce a valid measured segment')
            prediction_error = motion_difference(matched['free_nonlinear']['before'], initial)
            scores[phase] = {'wm_version': version, 'prediction_error_m_m_rad': prediction_error.tolist(),
                             'prediction_loss': float(.5 * np.dot(weights, prediction_error**2)), **matched}
        later = scores['after_sequence']
        earlier = scores.get('after_own_command', later)
        cases.append({'command_index': i, 'window_sha256': digest, 'seed': seed + i, 'stages': scores,
                      'subsequent_commands': len(commands) - 1 - i,
                      'later_minus_early_prediction_loss': later['prediction_loss'] - earlier['prediction_loss'],
                      'later_minus_early_direction_loss': {k: later['linear'][k]['direction_loss']
                                                           - earlier['linear'][k]['direction_loss']
                                                           for k in ('anchored', 'free')}})
    return {'complete': True, 'pose_source': 'simulation', 'versions_before_after': snapshots['pair_versions'],
            'applied_step_l2': float(direction.norm()), 'fitted_window': calibration, 'heldout_windows': cases,
            'loss_weights': weights.tolist(), 'trained_windows_unique': len(snapshots['trained'])}
