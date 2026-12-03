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


def _playback_copy(playback):
    # Own all episode-local histories, masks, pending actions/reset state. The policy itself
    # is shared deliberately: only its manifested Planner parameters are swapped per fork.
    plain = copy.copy(playback)
    plain.future_transform = lambda query: query.planner_future
    return copy.deepcopy(plain, {id(plain.policy): plain.policy})


class _RecordedCommands:
    def __init__(self, playback, commands):
        self.playback, self.commands, self.index = playback, commands, 0

    def act(self, observation, command):
        # The official 7D command includes phase; the fork cannot substitute a different
        # phase or zero-pad it. Proprioception and SOURCE action histories evolve normally.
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


def _physical_pair(session, commands, before, after, cfg):
    """First collect the real labeled window, then replay its two parameterizations from its origin."""
    from .command_evaluation import _load_check
    ctl = session.controller
    updater = ctl.updater
    if not ctl.frozen or ctl.backlog or not ctl.collector.at_boundary:
        raise RuntimeError('paired forks require frozen learning, an empty queue and an exact H-step origin')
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
    if not torch.equal(before, reference):
        raise ValueError('replayed nominal window is not the actual pre-update Planner')
    measured = []
    try:
        for branch, theta in enumerate((before, after)):
            _restore(session, origin)
            updater.layout.copy_to_(parameters, theta)
            controller = _RecordedCommands(_playback_copy(histories), window.sequence['commands'])
            session.bind_controller(controller)
            start = _truth(session.env)
            with _same_rng(histories.policy, rng, mps):
                for i, row in enumerate(commands):
                    session.set_external_command(row[None, :3])
                    session.step_once()
                    _load_check(session, cfg.payload_kg)
                    if branch == 0:
                        source = controller.playback.last_source_action.detach().cpu().numpy()[0]
                        actual = np.asarray(session.info['current_actions'])[0]
                        if (not np.allclose(source, window.sequence['source_actions'][i], rtol=1e-5, atol=1e-6)
                                or not np.allclose(actual, window.sequence['actions'][i], rtol=1e-5, atol=1e-6)):
                            raise RuntimeError('restored nominal branch does not reproduce recorded SOURCE/ENV actions')
            measured.append(_path_delta(start, _truth(session.env)))
    finally:
        updater.layout.copy_to_(parameters, reference)
        session.bind_controller(ctl)
        _restore(session, current)
    if not np.allclose(measured[0], window.measured_delta, rtol=1e-5, atol=1e-6):
        raise RuntimeError('restored nominal branch does not reproduce the recorded physical displacement')
    return window, *measured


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
    commands = np.asarray(cfg.calibration_commands, dtype=float)
    weights = np.asarray(updater.config.axis_weights)
    h = updater.window_steps
    off = snapshots['first_update_offset']
    def table(start, count):
        return commands[np.arange(start, start + count) // (h * cfg.windows_per_command)]
    # Revisit the precise committed update window (not a different target velocity).
    for row in table(0, off):
        session.set_external_command(row[None, :])
        session.step_once()
        _load_check(session, cfg.payload_kg)
    real, initial, changed = _physical_pair(session, table(off, h), before, after, cfg)
    if window_digest(real) != snapshots['first_update_digest']:
        raise RuntimeError('reconstructed update origin differs from the actual calibration window')
    calibration = direction_score(initial, changed, real.command_delta, snapshots['first_update_Jd'], weights)
    cases = []
    for i, row in enumerate(commands):
        session.reset()
        # Approach each old command from a different, mixed-velocity warmup (not one
        # of its training segments). Enforce disjointness from *all* actual fit windows below.
        warmup = (commands[0] + commands[(i + 1) % len(commands)]) * .5
        for _ in range(h):
            session.set_external_command(warmup[None, :])
            session.step_once()
            _load_check(session, cfg.payload_kg)
        heldout, initial, changed = _physical_pair(session, np.broadcast_to(row, (h, 3)), before, after, cfg)
        digest = window_digest(heldout)
        if digest in snapshots['trained'] or any(case['window_sha256'] == digest for case in cases):
            raise ValueError('held-out probe overlaps a fit window or duplicates an earlier probe')
        scores = {}
        phases = {'before_calibration': (0, snapshots['before_calibration'])}
        if i in snapshots['after_command']:
            phases['after_own_command'] = snapshots['after_command'][i]
        phases['after_sequence'] = (snapshots['final_version'], snapshots['after_sequence'])
        for phase, (version, wm_state) in phases.items():
            load_adapter_state(updater.model, wm_state)
            pred, jd = updater.predict_heldout(heldout, before, direction=direction, seed=seed + i)
            pred, jd = pred.detach().cpu().numpy(), jd.detach().cpu().numpy()
            prediction_error = motion_difference(pred, initial)
            scores[phase] = {'wm_version': version, 'prediction_m_m_rad': pred.tolist(),
                             'prediction_error_m_m_rad': prediction_error.tolist(),
                             'prediction_loss': float(.5 * np.dot(weights, prediction_error**2)),
                             **direction_score(initial, changed, heldout.command_delta, jd, weights)}
        later = scores['after_sequence']
        earlier = scores.get('after_own_command', later)
        def direction_loss(result):
            return float(.5 * np.dot(weights, np.square(result['direction_error_m_m_rad'])))
        cases.append({'command_index': i, 'window_sha256': digest, 'seed': seed + i, 'stages': scores,
                      'subsequent_commands': len(commands) - 1 - i,
                      'later_minus_early_prediction_loss': later['prediction_loss'] - earlier['prediction_loss'],
                      'later_minus_early_direction_loss': direction_loss(later) - direction_loss(earlier)})
    return {'complete': True, 'pose_source': 'simulation', 'versions_before_after': snapshots['pair_versions'],
            'applied_step_l2': float(direction.norm()), 'fitted_window': calibration, 'heldout_windows': cases,
            'loss_weights': weights.tolist(), 'trained_windows_unique': len(snapshots['trained'])}
