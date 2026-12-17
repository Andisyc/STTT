"""Live checkpoints for the CPU G1/MuJoCo Gerono training runner.

Restore into a fresh, identically configured session with the same solver
already installed. Only load trusted local files: the environment and pose
snapshots contain Python objects. Runner callbacks, route and logs stay with
the caller; the checkpoint does not serialize a session or its worker.
"""

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from unilab.algos.torch.distill.fada.playback import FADAPlaybackController
from unilab.algos.torch.sttt.odometry_runtime import _SimulationPoseRuntime
from unilab.algos.torch.sttt.path_following.command_runtime import CommandTrackingController
from unilab.algos.torch.sttt.path_following.relative_batch_solver import RelativeBatchSolver
from unilab.envs.locomotion.g1.walk_runtime_payload import TRUTH_KEY_ACTIVE


_FORMAT = 'sttt-gerono-live-v1'
_CONTROLLER = ('_steps', '_current_ego', '_causal_rows', 'trace', 'completed_windows',
               'admitted_windows', 'processed_windows', 'updated_windows', 'rejected_windows',
               'peak_backlog', 'last_update', 'last_pose_update')
_COLLECTOR = ('_window_id', '_next_transition', '_last_aligned', '_sequence_id', '_end_ns', '_epoch')
_PLAYBACK = ('_observation_history', '_action_history', '_history_valid_mask', '_pending_reset',
             '_last_source_action')
_POSE = ('_timeline', '_sequence_id', '_last_valid_ns', '_lost', '_received_poses',
         '_tracking_epoch', '_last_measurement_ns')
_SESSION = ('step_count', 'action_obs', 'actions', 'command_control_steps', 'last_update_stats')


def _capture(owner, fields):
    return {name: getattr(owner, name) for name in fields}


def _restore(owner, fields, values):
    if values.keys() != set(fields):
        raise ValueError(f'invalid live checkpoint fields for {type(owner).__name__}')
    for name in fields:
        setattr(owner, name, values[name])


def _owners(s):
    c = s.controller
    if (not isinstance(c, CommandTrackingController) or s._closed or s.autoreset_enabled
            or s.num_envs != 1 or torch.device(s.device).type != 'cpu'
            or s.command_program is not None or s.footprint_recorder is not None
            or s.official_adapter is not None or s.env._backend.backend_type != 'mujoco'
            or not isinstance(c.playback, FADAPlaybackController) or c.inner is not c.playback
            or not isinstance(c.poses, _SimulationPoseRuntime)):
        raise ValueError('live Gerono checkpoints require the CPU legacy FADA/G1/MuJoCo simulation-pose session')
    u = c.updater
    if not isinstance(u.solver, RelativeBatchSolver):
        raise ValueError('install the relative batch solver before saving or restoring a live checkpoint')
    payload = s.env.cfg.runtime_payload
    if (not payload.enabled or payload.attach_time_s != 0 or u.wm_ensemble is not None
            or u._frozen or u._legacy_playback):
        raise ValueError('live Gerono checkpoints require a fixed payload and a trainable single WM')
    if (c._closed or c._failed or c._terminal or c.frozen or c._before is not None
            or c._identification_actor is not None or c.backlog or not c.collector.at_boundary
            or c.collector.awaiting_labels):
        raise RuntimeError('live Gerono checkpoint requires an idle, healthy, flushed collection boundary')
    return c, u


def _identity(s, c, u):
    solver_type = type(u.solver)
    return (solver_type.__module__, solver_type.__qualname__, u.contract, u.tracker_sha256,
            u.wm_sha256, asdict(u.config), asdict(c.config), asdict(s.env.cfg.runtime_payload))


def _require_boundary(s, c, u, w):
    clock = c.poses.clock
    if (type(w) is not int or w <= 0 or w != c.processed_windows or w != u.wm_updates
            or w != u._published_wm_updates or u.published_version != u.solver.version
            or s.step_count != c._steps or s.step_count != w * u.window_steps
            or c.collector._next_transition != s.step_count
            or c.collector._end_ns != clock.timestamp_ns
            or u._last_window != (clock.sequence_id, c.collector._window_id - 1)
            or not bool(np.all(s.info[TRUTH_KEY_ACTIVE]))):
        raise ValueError('live Gerono checkpoint is not at the requested published physical window')
    u._require_pair()


def save_live(path, s, w):
    """Atomically save the current published window, without advancing the session."""
    c, u = _owners(s)
    _require_boundary(s, c, u, w)
    checkpoint = {
        'format': _FORMAT,
        'identity': _identity(s, c, u),
        'window': w,
        'environment': s.env.capture_rollout_snapshot(),
        'torch_rng': torch.get_rng_state(),
        'session': _capture(s, _SESSION),
        'wrapper_returns': s.wrapped_env.episode_returns,
        'wrapper_lengths': s.wrapped_env.episode_lengths,
        'controller': _capture(c, _CONTROLLER),
        'collector': _capture(c.collector, _COLLECTOR),
        'discarded': c.discarded_windows,
        'ego_receipts': c._ego.receipts,
        'pose': _capture(c.poses, _POSE),
        'playback': _capture(c.playback, _PLAYBACK),
        'solver': u.solver.state_dict(),
        'wm': u.model.state_dict(),
        'optimizer': u.model_optimizer.state_dict(),
        'last_window': u._last_window,
        'wm_replay': None if u.wm_pool is None else (u.wm_pool.state_dict(), u.wm_replay_rng.getstate()),
    }
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.',
                                suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(checkpoint, handle)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore_live(path, s) -> int:
    """Restore a trusted live artifact into a new reset session and return its window."""
    c, u = _owners(s)
    if s.step_count or c._steps or c.processed_windows or u.wm_updates or u.solver.version:
        raise RuntimeError('restore_live requires a freshly reset Gerono session and solver')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('format') != _FORMAT or checkpoint['identity'] != _identity(s, c, u):
        raise ValueError('live checkpoint was created for a different Gerono solver or session')
    w = checkpoint['window']
    snapshot = checkpoint['environment']
    replay = checkpoint['wm_replay']
    if (type(w) is not int or w <= 0 or snapshot.autoreset
            or not bool(np.all(snapshot.state.info[TRUTH_KEY_ACTIVE]))
            or (replay is None) != (u.wm_pool is None)):
        raise ValueError('invalid Gerono environment or WM replay checkpoint')

    u.solver.load_state_dict(checkpoint['solver'])
    u.model.load_state_dict(checkpoint['wm'], strict=True)
    u._load_optimizer(checkpoint['optimizer'], w)
    if replay is not None:
        pool, rng = replay
        u.wm_pool.load_state_dict(pool)
        u.wm_replay_rng.setstate(rng)
    u._last_window = checkpoint['last_window']
    u.wm_updates = u._completed_wm_updates = w
    u.layout.copy_to_(u._actor, u.solver.theta)
    u._snapshot = (-1, u.solver.theta)
    u._published_wm_updates = -1
    u.publish()

    # The rollout snapshot carries the payload's info flags, not the inertial
    # fields of the native model. Install the payload on the fresh model first.
    s.env._runtime_payload.before_physics(s.env.state.info)
    if not bool(np.all(s.info[TRUTH_KEY_ACTIVE])):
        raise RuntimeError('could not install the fixed Gerono payload on restore')
    s.env.restore_rollout_snapshot(snapshot)
    s.wrapped_env.episode_returns.copy_(checkpoint['wrapper_returns'])
    s.wrapped_env.episode_lengths.copy_(checkpoint['wrapper_lengths'])
    s.refresh_observation()  # Wrap restored observations; do not recompute env state or step.
    _restore(s, _SESSION, checkpoint['session'])
    _restore(c, _CONTROLLER, checkpoint['controller'])
    _restore(c.collector, _COLLECTOR, checkpoint['collector'])
    c.discarded_windows.update(checkpoint['discarded'])  # Keep the collector's shared Counter.
    c._ego.receipts = checkpoint['ego_receipts']
    _restore(c.poses, _POSE, checkpoint['pose'])
    _restore(c.playback, _PLAYBACK, checkpoint['playback'])
    torch.set_rng_state(checkpoint['torch_rng'])  # Python/NumPy RNG are in the environment snapshot.
    _require_boundary(s, c, u, w)
    return w
