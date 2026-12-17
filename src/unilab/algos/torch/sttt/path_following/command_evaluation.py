"""Finite, fixed-load velocity calibration, frozen transfer, and independent controls."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra._internal.utils import create_config_search_path
from hydra.types import RunMode
from omegaconf import OmegaConf, open_dict

from unilab.algos.torch.sttt.pose_data import ControlInterval
from unilab.algos.torch.sttt.world_model.sequence_collection import _path_delta
from unilab.visualization.demo_commands import FigureEightCommandConfig, FigureEightCommandProgram
from unilab.visualization.playback_distill_sessions import create_fada_playback_session
from unilab.visualization.playback_sessions import RslRlPlaybackConfig
from .evaluation import _file_identity, _payload, _plain, _publish, _truth
from .planner_lora import adapter_state


@dataclass(frozen=True)
class Phase:
    kind: str
    steps: int
    command: np.ndarray | None
    index: int | None

    def target(self, step, eight):
        return eight.command_at_control_step(step) if self.command is None else self.command


def command_schedule(commands, steps_per_command, eight, *, approach_s):
    commands = np.asarray(commands, dtype=float)
    if commands.ndim != 2 or commands.shape[1] != 3 or not np.isfinite(commands).all():
        raise ValueError('calibration_commands requires finite [vx, vy, yaw_rate] rows')
    vx, vy, yaw = commands.T
    if (not np.any((vx > 0) & (vy == 0) & (yaw == 0)) or not np.any((vy != 0) & (vx == 0) & (yaw == 0))
            or not np.any(yaw > 0) or not np.any(yaw < 0)):
        raise ValueError('calibration requires forward, sideways and both turn directions')
    if type(steps_per_command) is not int or steps_per_command < 1:
        raise ValueError('each calibration command requires a positive integral number of ticks')
    if not np.isfinite(approach_s) or approach_s <= 0:
        raise ValueError('approach_s must be finite and positive')
    approach_steps = max(1, int(np.ceil(approach_s / eight.ctrl_dt - 1e-9)))
    return [*(Phase('calibration', steps_per_command, cmd, i) for i, cmd in enumerate(commands)),
            Phase('straight_approach', approach_steps, np.array([.33, 0., 0.]), None),
            Phase('gerono_first_pass', eight.total_control_steps, None, None),
            *(Phase('old_command_retest', steps_per_command, cmd, i) for i, cmd in enumerate(commands))]


def straight_left_schedule(settings, window_steps, eight):
    """Learn straight and left; the first return to straight is already frozen."""
    straight = np.asarray(settings['straight_command'], dtype=float)
    left = np.asarray(settings['left_command'], dtype=float)
    if (straight.shape != (3,) or left.shape != (3,) or not np.isfinite([straight, left]).all()
            or straight[0] <= 0 or np.any(straight[1:] != 0) or left[2] <= 0):
        raise ValueError('retention schedule needs a forward straight command and a positive yaw-rate command')
    lengths = [settings[k] for k in ('straight_windows', 'left_windows', 'return_windows')]
    if any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError('retention schedule lengths must be positive whole windows')
    return [Phase('calibration', lengths[0] * window_steps, straight, 0),
            Phase('calibration', lengths[1] * window_steps, left, 1),
            Phase('first_straight_return', lengths[2] * window_steps, straight, 0),
            Phase('gerono_first_pass', eight.total_control_steps, None, None)]


def frozen_schedule(controller, arm, phases):
    """The holdout iterator cannot expose its first command before admission stops and drains."""
    if arm != 'adapted':
        controller.freeze_for_evaluation()
    for phase in phases:
        if phase.kind != 'calibration' and not controller.frozen:
            controller.freeze_for_evaluation()
        if phase.kind != 'calibration' or arm != 'adapted':
            if not controller.frozen or controller.backlog or controller.processed_windows != controller.admitted_windows:
                raise RuntimeError('frozen command phase has unprocessed learning')
        yield phase


@dataclass
class VelocityScore:
    duration_s: float = 0.
    squared: np.ndarray = field(default_factory=lambda: np.zeros(3))
    absolute: np.ndarray = field(default_factory=lambda: np.zeros(3))
    signed: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def observe(self, desired, measured_displacement, duration_s):
        if duration_s <= 0 or not np.isfinite(duration_s):
            raise ValueError('velocity scores require advancing physical time')
        velocity = measured_displacement / duration_s
        error = velocity - desired
        self.duration_s += duration_s
        self.signed += error * duration_s
        self.squared += error**2 * duration_s
        self.absolute += np.abs(error) * duration_s
        return velocity

    def summary(self):
        return {'duration_s': self.duration_s, 'rmse': np.sqrt(self.squared / self.duration_s).tolist(),
                'mae': (self.absolute / self.duration_s).tolist(), 'bias': (self.signed / self.duration_s).tolist()}


class VelocityPI:
    """Command-only baseline. No WM, Planner weights, simulator truth, or path reference inputs."""

    def __init__(self, settings, bounds, max_age_s):
        self.kp, self.ki, self.limit = (np.asarray(settings[k], dtype=float) for k in ('kp', 'ki', 'integral_limit'))
        if any(x.shape != (3,) or not np.isfinite(x).all() or np.any(x < 0) for x in (self.kp, self.ki, self.limit)):
            raise ValueError('velocity PI gains and integral limits must be finite nonnegative triples')
        self.bounds, self.max_age_ns = bounds, round(max_age_s * 1e9)
        self.integral = np.zeros(3)
        self.measurement = None

    def observe(self, update):
        if update.invalidated or update.status == 'lost':
            self.measurement = None
            self.integral.fill(0.)
        elif update.aligned:
            interval = update.aligned[-1]
            a, b = interval.start_pose, interval.end_pose
            self.measurement = (b.timestamp_ns, _path_delta(a, b) / ((b.timestamp_ns - a.timestamp_ns) * 1e-9))

    def command(self, desired, timestamp_ns, dt):
        if self.measurement is None or not 0 <= timestamp_ns - self.measurement[0] <= self.max_age_ns:
            self.integral.fill(0.)
            return desired
        error = desired - self.measurement[1]
        self.integral = np.clip(self.integral + dt * error, -self.limit, self.limit)
        return np.clip(desired + self.kp * error + self.ki * self.integral, *self.bounds)


def _load_check(session, mass):
    active, _, actual = _payload(session.info)
    if active != (mass > 0) or not np.isclose(actual, mass, rtol=1e-6, atol=0):
        raise ValueError(f'expected fixed {mass} kg payload, observed active={active}, mass={actual}')
    state = session.env.state
    if np.any(state.terminated) or np.any(state.truncated):
        raise RuntimeError('physical episode terminated or truncated before the end of the prescribed protocol')


def _configuration(cfg, root, files, seed):
    loader = ConfigLoaderImpl(config_search_path=create_config_search_path(str(root / 'conf/distill')))
    node = loader.load_configuration(config_name='config', overrides=[
        'task=g1_walk_flat/mujoco', 'recording_profile=figure_eight', 'path_following=planner_command_lora',
        *list(cfg.source_overrides)], run_mode=RunMode.RUN, from_shell=False)
    with open_dict(node):
        del node['hydra']
    for key, value in {'training.play_checkpoint_path': files['policy']['path'],
                       'official_playback.profile_path': files['profile']['path'] if 'profile' in files else None,
                       'training.play_use_checkpoint_profile': 'profile' not in files,
                       'path_following.checkpoint_path': files['wm']['path'],
                       'path_following.tracker_checkpoint_path': files['tracker']['path'] if 'tracker' in files else None,
                       'path_following.pose.odometry_source': cfg.pose_source,
                       'online_adaptation.enabled': False, 'demo.figure_eight.enabled': False,
                       'demo.footprints.enabled': False, 'video_recording.enabled': False,
                       'env.runtime_payload.enabled': cfg.payload_kg > 0, 'env.runtime_payload.added_mass_kg': cfg.payload_kg,
                       'env.runtime_payload.attach_time_s': 0., 'algo.seed': seed, 'training.seed': seed}.items():
        OmegaConf.update(node, key, value, force_add=True)
    if (node.training.task_name != 'G1WalkFlat' or node.training.sim_backend != 'mujoco' or
            not node.path_following.enabled or node.path_following.mode != 'planner_command_lora' or node.interactive.keyboard or
            node.env.commands.heading_command or node.env.commands.resampling_time != 0 or
            node.path_following.get('resume_checkpoint_path') or node.path_following.get('save_checkpoint_path')):
        raise ValueError('command comparison requires fresh, single-owner G1/MuJoCo command calibration, without resume/save')
    return node


@contextmanager
def _session(node, files, root, device, deps, seed):
    random.seed(seed)
    np.random.seed(seed)
    if str(device) == 'cpu':
        torch.default_generator.manual_seed(seed)
    else:
        torch.manual_seed(seed)
    playback = RslRlPlaybackConfig(task='G1WalkFlat', load_run='-1', checkpoint=None, action_mode='policy',
        policy_obs_mode='actor', algo_log_name='distill', log_root=None, num_envs=1,
        checkpoint_path=files['policy']['path'], keyboard=False)
    session, _, resolved = create_fada_playback_session(playback_cfg=playback, cfg=node, root_dir=root,
        device=device, deps=deps, log=lambda message: None)
    owner = session.controller
    try:
        if resolved is None or Path(resolved).resolve() != Path(files['policy']['path']):
            raise ValueError('resolved comparison policy differs from requested source')
        session.set_autoreset(False)
        session.reset()
        yield session
    finally:
        # Standalone controls borrow only the bound Planner/Tracker; release the real owner.
        session.bind_controller(owner)
        session.close()


def _snapshot(controller):
    return (controller.processed_windows, controller.updated_windows, controller.admitted_windows,
            controller.updater.wm_updates, controller.updater.actor_snapshot()[0])


def _resources(records, controller):
    result = {'peak_backlog_windows': controller.peak_backlog, 'rejected_windows': controller.rejected_windows,
              'discarded': dict(controller.discarded_windows), 'admitted_windows': controller.admitted_windows,
              'processed_windows': controller.processed_windows,
              'nonzero_planner_commits': sum(r['planner_step_applied'] for r in records),
              'final_backlog': controller.backlog}
    for key in ('wm_elapsed_s', 'jacobian_elapsed_s', 'solve_elapsed_s', 'elapsed_s',
                'cuda_peak_allocated_bytes', 'process_peak_rss_bytes'):
        values = [row[key] for row in records if row.get(key) is not None]
        result[key] = {'mean': float(np.mean(values)), 'max': max(values)} if values else None
    return result


def _run_arm(session, arm, cfg, directory, snapshots, expected_origin):
    from .command_evaluation_probe import window_digest
    ctl = session.controller
    updater = ctl.updater
    dt = float(session.env.cfg.ctrl_dt)
    limits = np.asarray(session.env.cfg.commands.vel_limit)
    retention = cfg.get('straight_left_retest')
    eight = FigureEightCommandProgram.from_config(FigureEightCommandConfig(**cfg.figure_eight), ctrl_dt=dt)
    eight.validate_environment(session.env.cfg, keyboard=False)
    if retention is not None and retention.enabled:
        phases = straight_left_schedule(retention, updater.window_steps, eight)
    else:
        phases = command_schedule(cfg.calibration_commands, cfg.windows_per_command * updater.window_steps, eight,
                                  approach_s=cfg.approach_s)
    calibration = [p for p in phases if p.kind == 'calibration']
    commands = np.stack([p.command for p in calibration])
    if np.any(commands < limits[0]) or np.any(commands > limits[1]):
        raise ValueError('calibration command exceeds the deployed environment bounds')
    pi = VelocityPI(cfg.velocity_pi, limits, ctl.config.pose.max_pose_age_s) if arm == 'velocity_pi' else None
    stamp = hashlib.sha256(np.ascontiguousarray(session.env.get_physics_state_snapshot())).hexdigest()
    if expected_origin is not None and expected_origin != stamp:
        raise ValueError('comparison arm reset into a different physical state')
    records, summaries = [], []
    previous = _truth(session.env)
    initial_ns = previous.timestamp_ns
    if arm == 'adapted':
        snapshots['calibration_commands'] = commands
        snapshots['calibration_ticks'] = [p.steps for p in calibration]
        snapshots['before_calibration'] = adapter_state(updater.model)
        snapshots['after_command'] = {}
        snapshots['theta_before'] = updater.actor_snapshot()[1].detach().cpu().clone()

        def recorded(window, result):
            digest = window_digest(window)
            snapshots['trained'].add(digest)
            diagnostics = result.diagnostics
            applied = _write_calibration_window(window_log, window, result, settings=updater.config)
            resources = {k: diagnostics.get(k) for k in ('wm_elapsed_s', 'jacobian_elapsed_s', 'solve_elapsed_s',
                         'elapsed_s', 'cuda_peak_allocated_bytes', 'process_peak_rss_bytes')}
            records.append({**resources, 'planner_step_applied': applied})
            version, vector = updater.actor_snapshot()
            if 'theta_after' not in snapshots and applied:
                if version != diagnostics['new_version'] or not torch.equal(
                        vector.cpu() - snapshots['theta_before'], result.planner_step.cpu()):
                    raise ValueError('paired diagnostic requires the actual adjacent pre/post Planner versions')
                snapshots['pair_versions'] = [diagnostics['old_version'], version]
                snapshots['first_update_digest'] = digest
                snapshots['first_update_offset'] = round((int(window.sequence['timestamps_ns'][0]) - initial_ns) / (dt * 1e9))
                snapshots['theta_after'] = vector.detach().cpu().clone()
                snapshots['first_window'] = window
                snapshots['first_update_seed'] = diagnostics['seed']
                snapshots['first_wm'] = (updater.wm_updates, adapter_state(updater.model))
    else:
        # Preserve the bound (including legacy) Planner -> Tracker call and all its history.
        ctl.freeze_for_evaluation()
        ctl.playback.future_transform = lambda query: query.planner_future
        session.bind_controller(ctl.playback)
    directory.mkdir()
    freeze = None
    expected_updates = sum(p.steps for p in calibration) // updater.window_steps if arm == 'adapted' else 0
    with ExitStack() as stack:
        if arm == 'adapted':
            window_log = stack.enter_context((directory / 'learning_windows.jsonl').open('w', encoding='utf-8'))
            ctl.on_update = recorded
            stack.callback(setattr, ctl, 'on_update', None)
        stream = stack.enter_context((directory / 'trajectory.csv').open('w', newline=''))
        writer = csv.writer(stream)
        writer.writerow(['phase', 'command_index', 'step', 'timestamp_ns', 'target_vx', 'target_vy', 'target_yaw_rate',
                         'issued_vx', 'issued_vy', 'issued_yaw_rate', 'measured_vx', 'measured_vy', 'measured_yaw_rate',
                         'world_x', 'world_y', 'world_yaw_rad'])
        for phase in frozen_schedule(ctl, arm, phases):
            if ctl.frozen and freeze is None:
                freeze = _snapshot(ctl)
                if arm == 'adapted':
                    snapshots['after_sequence'] = adapter_state(updater.model)
                    snapshots['final_wm_version'] = updater.wm_updates
            score = VelocityScore()
            for step in range(phase.steps):
                target = phase.target(step, eight)
                issued = target if pi is None else pi.command(target, previous.timestamp_ns, dt)
                session.set_external_command(issued[None, :])
                if not np.allclose(session.info['commands'][0, :3], issued, rtol=1e-6, atol=1e-7):
                    raise ValueError('command canonicalization changed the prescribed policy input')
                if pi is not None:
                    start = ctl.poses.begin_step()
                session.step_once()
                _load_check(session, cfg.payload_kg)
                pose = _truth(session.env)
                elapsed = (pose.timestamp_ns - previous.timestamp_ns) * 1e-9
                if not np.isclose(elapsed, dt, rtol=0, atol=1e-8):
                    raise ValueError('velocity evaluation clock does not match deployed control period')
                velocity = score.observe(target, _path_delta(previous, pose), elapsed)
                matrix = pose.navigation_from_pelvis
                writer.writerow([phase.kind, phase.index, step, pose.timestamp_ns, *target, *issued, *velocity,
                                 *matrix[:2, 3], np.arctan2(matrix[1, 0], matrix[0, 0])])
                if pi is not None:
                    actual = np.asarray(session.info['current_actions'])[0]
                    interval = ControlInterval(start.sequence_id, session.step_count - 1, start.timestamp_ns,
                                               pose.timestamp_ns, actual, issued)
                    pi.observe(ctl.poses.complete_step(interval))
                previous = pose
            if phase.kind == 'calibration' and phase.index < len(commands) - 1 and arm == 'adapted':
                # Capture the WM immediately after this command, not after a later command.
                ctl.flush_learning()
                snapshots['after_command'][phase.index] = (updater.wm_updates, adapter_state(updater.model))
            if freeze is not None and freeze != _snapshot(ctl):
                raise RuntimeError('parameters or update counters changed during frozen evaluation')
            summaries.append({'phase': phase.kind, 'index': phase.index, 'target': phase.command,
                              'steps': phase.steps, **score.summary()})
    resources = _resources(records, ctl)
    return {'arm': arm, 'reset_state_sha256': stamp, 'phases': summaries, 'frozen_counters': freeze,
            'velocity_axes': ['body_vx_m_s', 'body_vy_m_s', 'yaw_rate_rad_s'], 'learning_resources': resources,
            'full_calibration_coverage': ctl.processed_windows == expected_updates and ctl.rejected_windows == 0,
            'complete': True}


def _write_calibration_window(stream, window, result, *, settings, windows_per_lap=None, lap_started=None):
    times = window.sequence['timestamps_ns']
    diagnostics = result.diagnostics
    applied = diagnostics['new_version'] == diagnostics['old_version'] + 1 and bool(result.planner_step.any())
    row = {'start_ns': int(times[0]), 'end_ns': int(times[-1]), 'segments': list(window.segments),
           'segment_targets': window.segment_targets.tolist(), 'segment_measured': window.segment_measured.tolist(),
           **diagnostics, 'algorithm': settings.algorithm, 'planner_step_applied': applied}
    if windows_per_lap is not None:
        lap, index = divmod(window.window_id, windows_per_lap)
        row.update(lap=lap + 1, window_in_lap=index, lap_elapsed_s=perf_counter() - lap_started)
        if 'prior_matching_clip' in diagnostics:
            prior = diagnostics['prior_matching_clip']
            row['prior_matching_lap'] = None if prior is None else 1 + prior[1] // windows_per_lap
            first = diagnostics['batch_window_ids'][0]
            row['batch_first_lap'], row['batch_first_window_in_lap'] = 1 + first // windows_per_lap, first % windows_per_lap
    if applied and settings.algorithm == 'anchored' and getattr(settings, 'planner_solver_mode', 'legacy') != 'lexicographic':
        error = np.asarray(diagnostics['segmented_error']).reshape(len(window.segments), 3)
        effect = np.asarray(diagnostics['segmented_Jd']).reshape(error.shape)
        row['segment_linear_loss_before'] = (.5 * error**2 @ settings.axis_weights).tolist()
        if 'segment_linear_loss_after' not in diagnostics:
            row['segment_linear_loss_after'] = (.5 * (error + effect)**2 @ settings.axis_weights).tolist()
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    return applied


def _gerono_configuration(cfg, root):
    files = {}
    for name, path in (('policy', cfg.policy_checkpoint), ('tracker', cfg.tracker_checkpoint_path),
                       ('wm', cfg.world_model_checkpoint)):
        if not path:
            raise ValueError(f'missing {name} checkpoint')
        files[name] = {'path': str((root / path).resolve(strict=True))}
    node = _configuration(cfg, root, files, cfg.seed)
    node.path_following.deployment_gait_frequency_hz = cfg.deployment_gait_frequency_hz
    if cfg.get('lex_calibration_path') is not None:
        calibration_path = root / cfg.lex_calibration_path
        limits = OmegaConf.load(calibration_path)
        if set(limits) != {'lex_reference_scales', 'lex_step_limit', 'lex_slot_limit'}:
            raise ValueError(f'invalid lexicographic reference calibration: {calibration_path}')
        for name, value in limits.items():
            OmegaConf.update(node, f'path_following.learning.online.{name}', value, force_add=True)
    return node, files


def _gerono_route(session, cfg):
    route = FigureEightCommandProgram.from_config(FigureEightCommandConfig(**cfg.figure_eight),
                                                   ctrl_dt=session.env.cfg.ctrl_dt)
    route.validate_environment(session.env.cfg, keyboard=False)
    return route


def _advance_gerono(session, cfg, route, steps):
    ctl = session.controller
    offset = cfg.get('calibration_shift_segments', 0) * route.segment_steps
    for step in range(steps):
        session.set_external_command(route.command_at_control_step(step + offset)[None, :])
        session.step_once()
        _load_check(session, cfg.payload_kg)
        if ctl.collector.at_boundary and ctl.backlog:
            ctl.flush_learning()


def calibrate_gerono_lap(cfg, *, root_dir):
    """Keep the same physics and learning state through all laps, then freeze and export."""
    root = Path(root_dir)
    if not cfg.output_checkpoint:
        raise ValueError('set output_checkpoint to a new file')
    output = root / cfg.output_checkpoint
    if output.exists():
        raise FileExistsError(output)
    laps, shift = cfg.get('calibration_laps', 1), cfg.get('calibration_shift_segments', 0)
    if type(laps) is not int or laps < 1 or type(shift) is not int or shift < 0:
        raise ValueError('calibration needs positive lap count and nonnegative integral segment shift')
    node, files = _gerono_configuration(cfg, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix('.windows.jsonl')
    print(f'Calibration window log: {log_path}', flush=True)
    with log_path.open('x', encoding='utf-8') as stream, _session(node, files, root, cfg.device, None, cfg.seed) as session:
        ctl = session.controller
        route = _gerono_route(session, cfg)
        windows, remainder = divmod(route.total_control_steps, ctl.updater.window_steps)
        if not windows or remainder:
            raise ValueError('Gerono cycle must contain a whole number of calibration windows')
        if shift >= len(route.commands):
            raise ValueError('calibration segment shift outside the command table')
        for lap in range(laps):
            started = perf_counter()
            ctl.on_update = partial(_write_calibration_window, stream, settings=ctl.updater.config,
                                    windows_per_lap=windows, lap_started=started)
            _advance_gerono(session, cfg, route, route.total_control_steps)
            if laps > 1:
                if ctl.processed_windows != windows * (lap + 1) or ctl.rejected_windows:
                    raise RuntimeError(f'incomplete calibration at lap {lap + 1}')
                ctl.updater.save(output.with_name(f'{output.stem}_lap{lap + 1}{output.suffix}'))
            print(f'Online lap {lap + 1}/{laps}: {perf_counter() - started:.2f} s', flush=True)
        ctl.freeze_for_evaluation()
        if ctl.processed_windows != windows * laps or ctl.rejected_windows:
            raise RuntimeError(f'incomplete calibration: {ctl.processed_windows}/{windows * laps} windows processed')
        ctl.updater.save(output)
    return output


def probe_gerono_window(cfg, *, root_dir):
    """Reconstruct one logged update, then measure its physical effect without exporting weights."""
    from .command_evaluation_probe import _physical_pair, direction_score, matched_step_report

    root = Path(root_dir)
    with (root / cfg.calibration_log).open(encoding='utf-8') as stream:
        original = next((row for row in map(json.loads, stream) if row['window_id'] == cfg.window_id), None)
    if original is None or cfg.pose_source != 'simulation':
        raise ValueError('select an existing logged Gerono window and simulation odometry')
    if (original.get('planner_step_applied') is False or original['new_version'] != original['old_version'] + 1
            or not original.get('step_norm', 0) > 0):
        raise ValueError(f"selected window has no applied Planner step: {original.get('status', 'zero step')}")
    if original.get('planner_batch_windows', 1) > 1 and original.get('batch_tangent') != 'continuous':
        raise ValueError('archived independent-window updates require their original solver for exact replay')
    if original.get('algorithm') == 'anchored' and original.get('memory_kind') != 'trajectory_replay_v2':
        raise ValueError('archived Planner updates require their original memory and solver for exact replay')
    node, files = _gerono_configuration(cfg, root)
    if original.get('algorithm') == 'anchored':
        OmegaConf.update(node, 'path_following.learning.planner_batch_windows',
                         original.get('planner_batch_windows', 1), force_add=True)
    with _session(node, files, root, cfg.device, None, cfg.seed) as session:
        draws = cfg.get('planner_update_samples', 0)
        if type(draws) is not int or draws < 0 or draws == 1:
            raise ValueError('planner_update_samples must be zero (disabled) or at least two')
        comparison = {'draws': draws} if draws else None
        action_replay = {} if cfg.get('replay_wm_actions', False) else None
        ctl = session.controller
        algorithm = ctl.updater.config.algorithm
        if algorithm != original.get('algorithm', 'recursive_v5'):
            raise ValueError('select the algorithm from the calibration log; archived logs require recursive_v5')
        legacy = algorithm == 'recursive_v5'
        if not legacy and (draws or cfg.get('velocity_readout', False)):
            raise ValueError('sampled-P and velocity readout diagnostics require an explicit recursive_v5 baseline')
        velocity_swap = {} if legacy else None
        route = _gerono_route(session, cfg)
        h = ctl.updater.window_steps
        start = cfg.window_id * h
        if not 0 <= start <= route.total_control_steps - h:
            raise ValueError('window is outside the calibration lap')
        _advance_gerono(session, cfg, route, start)
        commands = np.stack([route.command_at_control_step(i) for i in range(start, start + h)])
        after_env_actions = (np.empty((h, *session.env.action_space.shape), dtype=np.float32)
                             if legacy or action_replay is not None else None)
        policy_frames = np.empty((2, h, ctl.playback.spec.obs_dim), dtype=np.float32) if legacy else None
        segments = []
        window, before, after = _physical_pair(session, commands, ctl.updater.actor_snapshot()[1], None, cfg,
                                               after_env_actions=after_env_actions, policy_frames=policy_frames,
                                               sample_comparison=comparison, action_replay=action_replay,
                                               velocity_swap=velocity_swap, segment_motion=segments)
        diagnostics = ctl.last_update.diagnostics
        times = window.sequence['timestamps_ns']
        if (int(times[0]), int(times[-1])) != (original['start_ns'], original['end_ns']):
            raise ValueError('replayed window timestamps differ from calibration log')
        linear_key = 'Jd' if legacy else 'segmented_Jd'
        for key in ('sequence_id', 'window_id', 'exec_version', 'old_version', 'new_version', 'seed',
                    'command_delta', 'measured_delta', linear_key, 'step_norm'):
            np.testing.assert_allclose(diagnostics[key], original[key], rtol=1e-5, atol=1e-7,
                                       err_msg=f'original calibration mismatch: {key}')
        matched = matched_step_report(ctl.updater, window, window.theta_exec, ctl.updater.actor_snapshot()[1],
                                      diagnostics['seed'], before, after, segments)
        # The physical pair above starts at the last window, not at the start of
        # its batch. Its isolated Jd agrees with the solve only for a single window.
        if matched['available'] and not legacy and len(diagnostics['batch_window_ids']) == 1:
            recomputed = [s['linear']['anchored']['Jd'] for s in matched['segments']]
            np.testing.assert_allclose(recomputed, np.reshape(diagnostics[linear_key], (-1, 3)), atol=1e-7, rtol=1e-5,
                                       err_msg='matched anchored derivative differs from the committed window')
        result = {'window_id': window.window_id, 'start_ns': int(times[0]), 'end_ns': int(times[-1]),
                  'exec_version': window.actor_version, 'new_version': diagnostics['new_version'], 'algorithm': algorithm,
                  'step_norm': diagnostics['step_norm'], 'seed': diagnostics['seed'],
                  'post_fit_wm_version': ctl.updater.wm_updates, 'matched_step': matched}
        if action_replay is not None:
            if matched['available']:
                np.testing.assert_allclose(action_replay['wm_change'], matched['free_nonlinear']['change'], atol=1e-7)
            result['mujoco_wm_actions'] = action_replay
        if not legacy:
            return result
        # Historical v5 diagnostics intentionally use its own recursive solve and full, unanchored WM.
        second_frames = policy_frames[:, 1] if h >= 2 else None
        result.update(ctl.updater.probe_committed_step(window, diagnostics, after_env_actions, second_frames))
        result.update(ctl.updater.probe_executed_actions(window, after_env_actions, diagnostics['seed']))
        result.update(direction_score(before, after, window.command_delta, np.asarray(original['Jd']),
                                      np.asarray(ctl.updater.config.axis_weights)))
        result['per_tick_velocity_swap'] = velocity_swap
        if h >= 2:
            np.testing.assert_allclose(velocity_swap['action_delta_error_rms'][1],
                                       result['second_tick_measured_groups']['dof_vel']['delta_error_rms'],
                                       rtol=1e-5, atol=1e-7)
        if cfg.get('velocity_readout', False):
            from .velocity_readout_probe import evaluate_readout
            reference = result['second_tick_decoder_pair']['dof_vel_delta_observation_units']['new_minus_old']
            result['velocity_readout'] = evaluate_readout(session, cfg, route, window,
                [window.sequence['actions'], after_env_actions], policy_frames, diagnostics['seed'], reference)
        if comparison is not None:
            result['mean_sample_update'] = comparison
        return result


def run_command_evaluation(cfg, *, root_dir=None, playback_deps=None):
    from .command_evaluation_probe import evaluate_heldout
    root = Path(root_dir).resolve() if root_dir is not None else Path(__file__).resolve().parents[6]
    if not cfg.output_dir or not cfg.seeds or not all(type(s) is int and 0 <= s < 2**32 for s in cfg.seeds) or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError('command evaluation needs explicit output and unique uint32 seeds')
    if (type(cfg.windows_per_command) is not int or cfg.windows_per_command < 1 or
            not np.isfinite(cfg.payload_kg) or cfg.payload_kg <= 0 or cfg.pose_source not in ('simulation', 'cuvslam')):
        raise ValueError('command evaluation needs positive windows, fixed payload mass and a supported pose source')
    def resolve(path):
        if not path:
            raise ValueError('command evaluation requires explicit policy, Tracker and WM checkpoints')
        return (root / Path(path).expanduser()).resolve()
    files = {name: _file_identity(resolve(path)) for name, path in (
        ('policy', cfg.policy_checkpoint), ('tracker', cfg.tracker_checkpoint_path), ('wm', cfg.world_model_checkpoint))}
    if cfg.profile_path:
        files['profile'] = _file_identity(resolve(cfg.profile_path))
    output = resolve(cfg.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'command evaluation output must be empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    report = {'format': 'sttt_command_evaluation', 'schema_version': 2, 'complete': False,
              'evaluation_config': _plain(cfg), 'checkpoints': files, 'cases': []}
    _publish(output / 'summary.json', report)
    for seed in cfg.seeds:
        node = _configuration(cfg, root, files, seed)
        item = {'seed': seed, 'arms': {}, 'complete': False}
        report['cases'].append(item)
        _publish(output / f'seed_{seed}_source.json', node)
        snapshots = {'trained': set()}
        origin = None
        for arm in ('adapted', 'frozen_nominal', 'velocity_pi'):
            directory = output / f'{arm}__seed_{seed}'
            try:
                with _session(node, files, root, str(cfg.device), playback_deps, seed) as session:
                    result = _run_arm(session, arm, cfg, directory, snapshots, origin)
                origin = result['reset_state_sha256']
            except Exception as exc:
                result = {'arm': arm, 'complete': False, 'error': {'type': type(exc).__name__, 'message': str(exc)}}
            item['arms'][arm] = result
            session = None
            _publish(output / 'summary.json', report)
        if item['arms']['adapted']['complete']:
            try:
                # Rewinding a camera/SLAM stream is not supported. This separate physical fork always
                # uses simulation measurement; it never replaces the controller's configured source above.
                OmegaConf.update(node, 'path_following.pose.odometry_source', 'simulation')
                with _session(node, files, root, str(cfg.device), playback_deps, seed) as session:
                    item['heldout'] = evaluate_heldout(session, cfg, snapshots, seed)
            except Exception as exc:
                item['heldout'] = {'complete': False, 'error': {'type': type(exc).__name__, 'message': str(exc)}}
            session = None
        if all(arm['complete'] for arm in item['arms'].values()):
            # Compare matching targets only; never compare a PI tracking score against its corrected input.
            adapted = item['arms']['adapted']['phases']
            item['adapted_minus_baseline_rmse'] = {
                name: [{'phase': a['phase'], 'index': a['index'],
                        'delta': (np.asarray(a['rmse']) - b['rmse']).tolist()}
                       for a, b in zip(adapted, item['arms'][name]['phases'], strict=True)]
                for name in ('frozen_nominal', 'velocity_pi')}
        item['complete'] = (all(a['complete'] and a['full_calibration_coverage'] for a in item['arms'].values())
                            and item.get('heldout', {}).get('complete', False))
        _publish(output / 'summary.json', report)
    report['complete'] = all(item['complete'] for item in report['cases'])
    _publish(output / 'summary.json', report)
    return report
