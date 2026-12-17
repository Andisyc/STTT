"""Cold binding for command tracking; the playback session still owns env.step."""
from __future__ import annotations

from contextlib import nullcontext
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from omegaconf import OmegaConf

from unilab.algos.torch.distill.fada.legacy_deployment import LegacyFADAPlaybackProfile
from unilab.algos.torch.distill.fada.runtime_policy import OfficialFADAPlaybackProfile
from unilab.algos.torch.distill.fada.frozen_tracker import bind_frozen_tracker, checkpoint_digest
from unilab.algos.torch.sttt.pose_data import PoseRuntimeConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, load_world_model
from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater, CommandOnlineConfig, checkpoint_gait_frequency

from .planner_runtime import bound_rollout_factory, validate_wm_policy
from .runtime import PathFollowingRuntimeConfig


@dataclass(frozen=True)
class CommandRuntimeSetup:
    loaded: LoadedWorldModel
    learning: CommandOnlineConfig
    runtime: PathFollowingRuntimeConfig
    resume_checkpoint_path: Path | None
    save_checkpoint_path: Path | None
    wm_sha256: str
    tracker_sha256: str
    execution_profile: LegacyFADAPlaybackProfile | OfficialFADAPlaybackProfile
    nominal_probe_basis_seed: int | None = None
    frozen_playback: bool = False

    def bind(self, playback, env):
        if env.cfg.reward_config.gait_frequency != self.execution_profile.gait_frequency:
            raise ValueError('environment and STTT deployment gait clocks differ')
        factory = bound_rollout_factory(self.loaded, playback, env)
        if self.nominal_probe_basis_seed is not None:
            from unilab.algos.torch.sttt.world_model.nominal_response import FrozenResponseProbe
            return FrozenResponseProbe(factory(self.loaded.model), self.learning, self.nominal_probe_basis_seed,
                                       source_sha256=self.tracker_sha256, wm_sha256=self.wm_sha256)
        identity = dict(tracker_sha256=self.tracker_sha256, wm_sha256=self.wm_sha256)
        if self.resume_checkpoint_path is None:
            return CommandLoRAUpdater(self.loaded, factory(self.loaded.model), self.learning, **identity)
        updater = CommandLoRAUpdater.restore(self.resume_checkpoint_path, factory,
            device=str(next(self.loaded.model.parameters()).device), expected_contract=self.loaded.contract,
            frozen=self.frozen_playback, **identity)
        if updater.config != self.learning:
            raise ValueError('cannot resume command tracking with different learning settings')
        # Binding creates a new physical environment, not a continuation of the saved pending windows.
        if (updater.config.wm_ensemble_size > 1 or updater.config.wm_replay_mode == 'kernel_dopt') and not self.frozen_playback:
            updater.begin_new_collection()
        return updater


def prepare_command_tracking(node, *, cfg, playback_cfg, root_dir, checkpoint_path, policy, profile, spec, device):
    settings = OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else dict(node)
    basis_seed = settings.pop('nominal_probe_basis_seed', None) if isinstance(settings, dict) else None
    oat_baseline = settings.pop('frozen_oat_baseline', False) if isinstance(settings, dict) else False
    expected = {'enabled', 'mode', 'checkpoint_path', 'tracker_checkpoint_path', 'learning_config_path', 'learning',
                'update_interval_steps', 'max_cached_queries', 'max_pending_windows', 'max_trace_records',
                'resume_checkpoint_path', 'save_checkpoint_path', 'deployment_gait_frequency_hz', 'pose'}
    if not isinstance(settings, dict) or set(settings) != expected or settings['mode'] != 'planner_command_lora' or settings['enabled'] is not True:
        raise ValueError('use path_following=planner_command_lora; path/critic settings are not command tracking')
    if playback_cfg.action_mode != 'policy' or playback_cfg.num_envs != 1:
        raise ValueError('command calibration requires a single policy environment')
    if OmegaConf.select(cfg, 'training.task_name') != 'G1WalkFlat' or OmegaConf.select(cfg, 'training.sim_backend') != 'mujoco':
        raise ValueError('command calibration requires task=g1_walk_flat/mujoco')
    for key in ('online_adaptation.enabled', 'env.commands.heading_command'):
        if OmegaConf.select(cfg, key, default=False):
            raise ValueError(f'disable {key} for calibrated Tracker and body-frame velocity commands')
    if OmegaConf.select(cfg, 'env.commands.resampling_time') != 0:
        raise ValueError('external velocity commands require env.commands.resampling_time=0')
    if (OmegaConf.select(cfg, 'env.runtime_payload.enabled', default=False)
            and OmegaConf.select(cfg, 'env.runtime_payload.attach_time_s', default=0.) != 0.):
        raise ValueError('command calibration requires a fixed load from reset: set runtime_payload.attach_time_s=0')

    def resolve(key):
        value = settings[key]
        return (Path(root_dir) / Path(value).expanduser()).resolve() if value else None

    wm, tracker, options = (resolve(k) for k in ('checkpoint_path', 'tracker_checkpoint_path', 'learning_config_path'))
    if wm is None or options is None or (basis_seed is None and tracker is None):
        raise ValueError('command tracking needs checkpoint_path (WM), tracker_checkpoint_path (calibrated IDM), and learning_config_path')
    resume, save = resolve('resume_checkpoint_path'), resolve('save_checkpoint_path')
    if basis_seed is not None and (type(basis_seed) is not int or tracker or resume or save or
            str(device) != 'cpu' or settings['deployment_gait_frequency_hz'] != 1.5 or
            OmegaConf.select(cfg, 'env.runtime_payload.enabled', default=False)):
        raise ValueError('nominal probes require the original IDM, fresh 0 kg CPU playback at 1.5 Hz')
    figure_eight = OmegaConf.select(cfg, 'demo.figure_eight.enabled', default=False)
    if oat_baseline and (not figure_eight or resume or save or not tracker):
        raise ValueError('the frozen OAT baseline requires a figure eight, a calibrated Tracker and no STTT resume/save')
    if figure_eight and resume is None and not oat_baseline:
        raise ValueError('the held-out figure eight requires a saved calibration in resume_checkpoint_path')
    if save is not None and save.exists() and save != resume:
        raise FileExistsError('choose a new output file or explicitly resume it')
    # Initializing a different WM architecture must not advance the source environment's RNG.
    with torch.random.fork_rng(devices=[]) if basis_seed is not None else nullcontext():
        loaded = load_world_model(wm, device=device)
    if basis_seed is not None and loaded.contract['data']['window_steps'] != 10:
        raise ValueError('nominal response requires a ten-tick WM contract')
    source_digest = checkpoint_digest(Path(checkpoint_path))
    validate_wm_policy(loaded, source_digest, profile, spec)
    hz = settings['deployment_gait_frequency_hz']
    if hz is not None and (type(hz) not in (float, int) or not math.isfinite(hz) or hz <= 0):
        raise ValueError('deployment_gait_frequency_hz must be finite and positive')
    if resume is not None:
        # Resolve the execution clock before creating the environment; do not read the dense P tensor here.
        saved = torch.load(resume, map_location='cpu', weights_only=True, mmap=True)
        saved_hz = checkpoint_gait_frequency(saved)
        if hz is not None and hz != saved_hz:
            raise ValueError('requested deployment gait frequency differs from the saved calibration')
        hz = saved_hz
        saved_learning = CommandOnlineConfig.from_checkpoint(saved, frozen=figure_eight)
        if save is not None and saved['schema_version'] < 7 and saved_learning.algorithm == 'anchored':
            raise ValueError('legacy anchored playback cannot write a calibration checkpoint')
    execution_profile = profile if hz is None else replace(profile, gait_frequency=float(hz))
    if resume is not None and figure_eight:
        # A frozen demo replays its checkpoint, not the current training defaults or archived overrides.
        learning = saved_learning
    else:
        defaults = OmegaConf.load(options)
        if resume is not None:
            # Resume the archived dynamics and sampling policy, not today's defaults.
            for key in ('wm_ensemble_size', 'wm_prior_scale', 'wm_replay_capacity', 'wm_replay_draws',
                        'wm_replay_mode', 'wm_replay_kernel_sigma',
                        'on_target_check_batch_sum', 'history_objective_mode', 'history_nullspace_weight',
                        'wm_prefit_x_tolerance_m', 'axis_weights', 'history_yaw_guard', 'forward_stall_guard',
                        'history_directional_yaw',
                        'planner_solver_mode', 'lex_reference_scales', 'lex_step_limit', 'lex_slot_limit',
                        'trajectory_sampling', 'd_optimal_epsilon', 'd_optimal_tau', 'old_reference_weight'):
                defaults.online[key] = getattr(saved_learning, key)
        config = OmegaConf.to_container(OmegaConf.merge(defaults, settings['learning']), resolve=True)
        if not isinstance(config, dict) or set(config) != {'online'} or not isinstance(config['online'], dict):
            raise ValueError('command learning configuration requires only an online section')
        if basis_seed is not None or oat_baseline:
            config['online'].update(wm_ensemble_size=1, wm_prior_scale=None)
        learning = CommandOnlineConfig.from_mapping(config['online'])
        if resume is None and learning.wm_ensemble_size > 1 and learning.wm_prior_scale is None:
            from unilab.algos.torch.sttt.world_model.command_prior_calibration import resolve_prior_scale
            learning = replace(learning, wm_prior_scale=resolve_prior_scale(wm, learning))
    pose = PoseRuntimeConfig(**settings['pose'])
    if pose.odometry_source == 'cuvslam' and not pose.sensor.capture_initial_frame:
        raise ValueError('cuVSLAM requires initial-frame capture')
    counts = {k: settings[k] for k in ('max_cached_queries', 'max_pending_windows', 'max_trace_records')}
    if any(type(v) is not int or v < 1 for v in counts.values()):
        raise ValueError('command window capacities must be positive integers')
    h = loaded.contract['data']['window_steps']
    cadence = settings['update_interval_steps']
    if cadence is not None and (type(cadence) is not int or cadence != h):
        raise ValueError('each real WM window owns exactly one update')
    if counts['max_cached_queries'] < max(h, spec.history_length, 2):
        raise ValueError('max_cached_queries must cover a full control window and history')
    runtime = PathFollowingRuntimeConfig(update_interval_steps=h, pose=pose, **counts)
    if tracker is not None:
        bind_frozen_tracker(policy.idm, tracker, source_digest)
    return CommandRuntimeSetup(loaded, learning, runtime, resume, save, checkpoint_digest(wm),
                               checkpoint_digest(tracker) if tracker else source_digest, execution_profile,
                               basis_seed, frozen_playback=figure_eight)
