"""Cold binding for command tracking; the playback session still owns env.step."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from unilab.algos.torch.distill.fada.frozen_tracker import bind_frozen_tracker, checkpoint_digest
from unilab.algos.torch.sttt.pose_data import PoseRuntimeConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, load_world_model
from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater, CommandOnlineConfig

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

    def bind(self, playback, env):
        factory = bound_rollout_factory(self.loaded, playback, env)
        identity = dict(tracker_sha256=self.tracker_sha256, wm_sha256=self.wm_sha256)
        if self.resume_checkpoint_path is None:
            return CommandLoRAUpdater(self.loaded, factory(self.loaded.model), self.learning, **identity)
        updater = CommandLoRAUpdater.restore(self.resume_checkpoint_path, factory,
            device=str(next(self.loaded.model.parameters()).device), expected_contract=self.loaded.contract, **identity)
        if updater.config != self.learning:
            raise ValueError('cannot resume command tracking with different learning settings')
        return updater


def prepare_command_tracking(node, *, cfg, playback_cfg, root_dir, checkpoint_path, policy, profile, spec, device):
    settings = OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else dict(node)
    expected = {'enabled', 'mode', 'checkpoint_path', 'tracker_checkpoint_path', 'learning_config_path', 'learning',
                'update_interval_steps', 'max_cached_queries', 'max_pending_windows', 'max_trace_records',
                'resume_checkpoint_path', 'save_checkpoint_path', 'pose'}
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
    if wm is None or tracker is None or options is None:
        raise ValueError('command tracking needs checkpoint_path (WM), tracker_checkpoint_path (calibrated IDM), and learning_config_path')
    resume, save = resolve('resume_checkpoint_path'), resolve('save_checkpoint_path')
    if OmegaConf.select(cfg, 'demo.figure_eight.enabled', default=False) and resume is None:
        raise ValueError('the held-out figure eight requires a saved calibration in resume_checkpoint_path')
    if save is not None and save.exists() and save != resume:
        raise FileExistsError('choose a new output file or explicitly resume it')
    loaded = load_world_model(wm, device=device)
    source_digest = checkpoint_digest(Path(checkpoint_path))
    validate_wm_policy(loaded, source_digest, profile, spec)
    config = OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(options), settings['learning']), resolve=True)
    if not isinstance(config, dict) or set(config) != {'online'} or not isinstance(config['online'], dict):
        raise ValueError('command learning configuration requires only an online section')
    learning = CommandOnlineConfig.from_mapping(config['online'])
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
    bind_frozen_tracker(policy.idm, tracker, source_digest)
    return CommandRuntimeSetup(loaded, learning, runtime, resume, save, checkpoint_digest(wm), checkpoint_digest(tracker))
