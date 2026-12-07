"""HORA, generic distillation, and FADA playback session factories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from unilab.visualization.playback_policy_sessions import (
    _ensure_scripts_dir,
    _resolve_task_checkpoint_from_playback_cfg,
    select_torch_device,
)
from unilab.visualization.playback_sessions import (
    _HORA_DISTILL_CHECKPOINT_UNAVAILABLE,
    FADAPlaybackSession,
    RslRlPlaybackConfig,
    RslRlPlaybackSession,
)

if TYPE_CHECKING:
    from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureTransform

LogFn = Callable[[str], None]

def _default_hora_distill_playback_deps(root_dir: str | Path) -> dict[str, Any]:
    _ensure_scripts_dir(root_dir)
    from train_hora_distill import (
        _apply_teacher_defaults,
        _build_play_env_cfg_override,
        _cfg_with_checkpoint_runtime,
        _format_stage2_play_checkpoint_error,
        _resolve_stage2_checkpoint_path,
        _student_policy,
    )

    from unilab.algos.torch.hora.distill import (
        build_student_actor_and_normalizer,
        load_distilled_checkpoint,
    )
    from unilab.algos.torch.hora.rsl_rl import HoraRslRlVecEnvWrapper
    from unilab.training import create_env, get_log_root

    return {
        "apply_teacher_defaults": _apply_teacher_defaults,
        "build_play_env_cfg_override": _build_play_env_cfg_override,
        "build_student_actor_and_normalizer": build_student_actor_and_normalizer,
        "cfg_with_checkpoint_runtime": _cfg_with_checkpoint_runtime,
        "create_env": create_env,
        "format_stage2_play_checkpoint_error": _format_stage2_play_checkpoint_error,
        "get_log_root": get_log_root,
        "load_distilled_checkpoint": load_distilled_checkpoint,
        "resolve_stage2_checkpoint_path": _resolve_stage2_checkpoint_path,
        "student_policy": _student_policy,
        "wrapper_cls": HoraRslRlVecEnvWrapper,
        "checkpoint_reader": torch.load,
    }


def create_hora_distill_playback_session(
    *,
    playback_cfg: RslRlPlaybackConfig,
    cfg: Any,
    root_dir: str | Path,
    device: str | None,
    deps: Mapping[str, Any] | None = None,
    log: LogFn = print,
) -> tuple[RslRlPlaybackSession, str, str | None]:
    """Create an interactive playback session for HORA stage-2 student checkpoints."""

    resolved_deps = dict(_default_hora_distill_playback_deps(root_dir) if deps is None else deps)
    device_name = select_torch_device() if device is None else str(device)
    load_path, load_path_dir = resolved_deps["resolve_stage2_checkpoint_path"](cfg)
    checkpoint_path = str(load_path) if load_path is not None else None
    policy: Callable[[Any], Any] | None = None

    if playback_cfg.action_mode == "policy":
        if load_path is None or load_path_dir is None or not Path(load_path).exists():
            task_log_root = resolved_deps["get_log_root"](Path(root_dir), cfg) / str(
                cfg.training.task_name
            )
            log(
                resolved_deps["format_stage2_play_checkpoint_error"](
                    cfg,
                    task_log_root=task_log_root,
                    load_path=load_path,
                    load_path_dir=load_path_dir,
                )
            )
            log("WARNING: falling back to zero actions.")
            runtime_cfg = resolved_deps["apply_teacher_defaults"](cfg)
        else:
            log(f"Loading distilled checkpoint: {load_path}")
            checkpoint = resolved_deps["checkpoint_reader"](
                load_path, map_location="cpu", weights_only=False
            )
            if "model_state_dict" not in checkpoint:
                raise ValueError(
                    f"Checkpoint at {load_path} is not a HORA distillation checkpoint "
                    f"(found keys: {set(checkpoint.keys())})."
                )
            runtime_cfg = resolved_deps["cfg_with_checkpoint_runtime"](cfg, checkpoint)
    else:
        runtime_cfg = resolved_deps["apply_teacher_defaults"](cfg)

    env_cfg_override = resolved_deps["build_play_env_cfg_override"](runtime_cfg)
    create_env = resolved_deps["create_env"]
    try:
        env = create_env(
            runtime_cfg,
            num_envs=int(playback_cfg.num_envs),
            env_cfg_override=env_cfg_override,
            sim_backend="mujoco",
            task_name=str(runtime_cfg.training.task_name),
        )
    except TypeError:
        if deps is None:
            raise
        env = create_env(
            runtime_cfg,
            num_envs=int(playback_cfg.num_envs),
            env_cfg_override=env_cfg_override,
        )
    if env is None:
        raise RuntimeError("Playback env factory did not return an environment.")

    policy_obs_mode = "actor"
    wrapper_cls = resolved_deps["wrapper_cls"]
    wrapped_env = wrapper_cls(env, device=device_name, policy_obs_mode=policy_obs_mode)
    torch_device = torch.device(device_name)

    if playback_cfg.action_mode == "policy" and load_path is not None and Path(load_path).exists():
        actor, hist_normalizer = resolved_deps["build_student_actor_and_normalizer"](
            wrapped_env,
            runtime_cfg,
            device=torch_device,
        )
        resolved_deps["load_distilled_checkpoint"](
            actor,
            hist_normalizer,
            load_path,
            device=torch_device,
        )
        actor.eval()
        hist_normalizer.eval()
        student_policy = resolved_deps["student_policy"]

        def policy(obs: Any) -> Any:
            return student_policy(actor, hist_normalizer, obs, device=torch_device)

    log(f"Policy obs mode: {policy_obs_mode}")
    log(f"Action mode: {playback_cfg.action_mode}")
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=wrapped_env,
        device=device_name,
        action_mode=playback_cfg.action_mode,
        policy=policy,
        num_envs=playback_cfg.num_envs,
    )
    return session, policy_obs_mode, checkpoint_path


def _apply_distill_playback_reset_contract(
    env_cfg_override: Mapping[str, Any] | None, task_name: str
) -> dict[str, Any] | None:
    """Force standing-only reset sampling for G1 distill playback owners."""

    task_key = str(task_name).lower().split("/", 1)[0].replace("-", "_")
    task_key = task_key.replace("_", "")
    if task_key not in {"g1walkflat", "g1walkheight"}:
        return dict(env_cfg_override) if env_cfg_override is not None else None
    merged = dict(env_cfg_override or {})
    commands_override = dict(merged.get("commands") or {})
    commands_override["rel_standing_envs"] = 1.0
    if "rel_transition_envs" in commands_override:
        commands_override["rel_transition_envs"] = 0.0
    merged["commands"] = commands_override
    if "standing_reset_base_qvel_limit" in merged:
        merged["standing_reset_base_qvel_limit"] = 0.0
    return merged


def _apply_keyboard_playback_reset_contract(
    env_cfg_override: Mapping[str, Any] | None,
    task_name: str,
    *,
    enabled: bool,
) -> dict[str, Any]:
    """Return deterministic standing reset overrides for keyboard-driven G1 playback."""

    # B1: OFF 路径只复制原配置, 保持训练和非键盘回放的 reset 分布不变.
    merged = dict(env_cfg_override or {})
    if not enabled:
        return merged

    task_key = str(task_name).lower().split("/", 1)[0].replace("-", "_")
    task_key = task_key.replace("_", "")
    if task_key not in {"g1walkflat", "g1walkheight"}:
        return merged

    # B2: ON 路径在 env 创建前原子化派生静止 command 与零根部速度 reset 合同.
    commands_override = dict(merged.get("commands") or {})
    commands_override["rel_standing_envs"] = 1.0
    commands_override["rel_transition_envs"] = 0.0
    merged["commands"] = commands_override
    merged["reset_base_qvel_limit"] = 0.0
    merged["standing_reset_base_qvel_limit"] = 0.0
    return merged


def _default_distill_playback_deps(root_dir: str | Path) -> dict[str, Any]:
    _ensure_scripts_dir(root_dir)
    from unilab.algos.torch.distill import load_distillation_student_policy
    from unilab.algos.torch.hora.rsl_rl import HoraRslRlVecEnvWrapper
    from unilab.training import BackendAdapter, create_env, ensure_registries

    ensure_registries()

    return {
        "build_env_cfg_override": lambda cfg: BackendAdapter(
            cfg,
            root_dir=root_dir,
            algo_name="distill",
        ).build_play_env_cfg_override(),
        "create_env": create_env,
        "load_student_policy": load_distillation_student_policy,
        "resolve_checkpoint": _resolve_task_checkpoint_from_playback_cfg,
        "wrapper_cls": HoraRslRlVecEnvWrapper,
    }


def _default_fada_playback_deps(root_dir: str | Path) -> dict[str, Any]:
    _ensure_scripts_dir(root_dir)
    from unilab.algos.torch.distill import load_fada_deployable_policy_checkpoint
    from unilab.algos.torch.hora.rsl_rl import HoraRslRlVecEnvWrapper
    from unilab.training import BackendAdapter, create_env, ensure_registries

    ensure_registries()
    return {
        "build_env_cfg_override": lambda cfg: BackendAdapter(
            cfg,
            root_dir=root_dir,
            algo_name="distill",
        ).build_play_env_cfg_override(),
        "create_env": create_env,
        "load_fada_policy": load_fada_deployable_policy_checkpoint,
        "resolve_checkpoint": _resolve_task_checkpoint_from_playback_cfg,
        "wrapper_cls": HoraRslRlVecEnvWrapper,
    }


def create_distill_playback_session(
    *,
    playback_cfg: RslRlPlaybackConfig,
    cfg: Any,
    root_dir: str | Path,
    device: str | None,
    deps: Mapping[str, Any] | None = None,
    log: LogFn = print,
) -> tuple[RslRlPlaybackSession, str, str | None]:
    """Create a playback session for generic distillation student checkpoints."""

    resolved_deps = dict(_default_distill_playback_deps(root_dir) if deps is None else deps)
    device_name = select_torch_device() if device is None else str(device)
    checkpoint = resolved_deps["resolve_checkpoint"](playback_cfg, cfg, root_dir)
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    policy_obs_mode = playback_cfg.policy_obs_mode
    if policy_obs_mode == "auto":
        policy_obs_mode = "actor"

    create_env = resolved_deps["create_env"]
    task_name = str(getattr(cfg.training, "task_name", playback_cfg.task))
    build_env_cfg_override = resolved_deps.get("build_env_cfg_override")
    env_cfg_override = build_env_cfg_override(cfg) if build_env_cfg_override is not None else {}
    env_cfg_override = _apply_distill_playback_reset_contract(env_cfg_override, task_name)
    try:
        env = create_env(
            cfg,
            num_envs=int(playback_cfg.num_envs),
            env_cfg_override=env_cfg_override,
            sim_backend="mujoco",
            task_name=task_name,
        )
    except TypeError:
        if deps is None:
            raise
        try:
            env = create_env(
                cfg,
                num_envs=int(playback_cfg.num_envs),
                env_cfg_override=env_cfg_override,
            )
        except TypeError:
            env = create_env(cfg, num_envs=int(playback_cfg.num_envs))
    if env is None:
        raise RuntimeError("Playback env factory did not return an environment.")

    wrapper_cls = resolved_deps["wrapper_cls"]
    wrapped_env = wrapper_cls(env, device=device_name, policy_obs_mode=policy_obs_mode)
    policy: Callable[[Any], Any] | None = None

    if playback_cfg.action_mode == "policy":
        if checkpoint is None or not Path(checkpoint).exists():
            log(
                "WARNING: no generic distillation student checkpoint found - "
                "falling back to zero actions."
            )
        else:
            log(f"Loading distillation student checkpoint: {checkpoint}")
            loaded_student = resolved_deps.get("load_student_policy")
            if loaded_student is None:
                from unilab.algos.torch.distill import load_distillation_student_policy

                loaded_student = load_distillation_student_policy
            from .playback_distill_policy import load_distill_playback_policy

            policy = load_distill_playback_policy(
                checkpoint=checkpoint,
                cfg=cfg,
                env=env,
                device=device_name,
                load_student_policy=loaded_student,
                log=log,
            )

    log(f"Policy obs mode: {policy_obs_mode}")
    log(f"Action mode: {playback_cfg.action_mode}")
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=wrapped_env,
        device=device_name,
        action_mode=playback_cfg.action_mode,
        policy=policy,
        num_envs=playback_cfg.num_envs,
    )
    return session, policy_obs_mode, checkpoint_path


def create_fada_playback_session(
    *,
    playback_cfg: RslRlPlaybackConfig,
    cfg: Any,
    root_dir: str | Path,
    device: str | None,
    prepare_rollout_branch: bool = False,
    future_transform: FADAFutureTransform | None = None,
    deps: Mapping[str, Any] | None = None,
    log: LogFn = print,
) -> tuple[FADAPlaybackSession, str, str | None]:
    """Create playback; optional official future transforms run before Tracker inference."""

    # B1: policy 模式先严格恢复 checkpoint, 避免加载失败后遗留已创建的环境资源.
    from omegaconf import OmegaConf

    online_node = getattr(cfg, "online_adaptation", None)
    online_enabled = bool(getattr(online_node, "enabled", False))
    path_node = getattr(cfg, "path_following", None)
    path_enabled = bool(getattr(path_node, "enabled", False))
    path_setup = None
    latent_setup = None
    planner_setup = None
    command_setup = None
    path_mode = getattr(path_node, "mode", "response")
    wm_modes = {"latent_wm", "planner_wm_lora", "planner_command_lora"}
    if path_enabled and path_mode not in {"response", *wm_modes}:
        raise ValueError(f"unknown path_following mode: {path_mode}")
    official_playback = None
    if path_enabled and (future_transform is not None or prepare_rollout_branch):
        raise ValueError("path following owns the future transform and cannot use isolated rollouts")
    if getattr(cfg, "spatial_adaptation", None) is not None:
        raise ValueError(
            "spatial_adaptation config belongs to the retired spatial implementation; "
            "remove it before using Planner-IDM playback"
        )
    if future_transform is not None:
        if not callable(future_transform):
            raise TypeError("future_transform must be callable")
        if playback_cfg.action_mode != "policy":
            raise ValueError("future_transform requires official policy playback")
    online = None
    if online_enabled:
        from unilab.algos.torch.distill.fada.online_controller import (
            FADAOnlineAdaptationConfig,
        )

        online_kwargs = (
            OmegaConf.to_container(online_node, resolve=True)
            if OmegaConf.is_config(online_node) else (vars(online_node) if online_node is not None else {})
        )
        online = FADAOnlineAdaptationConfig(**{**online_kwargs, "enabled": True})
        if playback_cfg.action_mode != "policy":
            raise ValueError("FADA online adaptation requires policy action mode")
        if int(playback_cfg.num_envs) != 1:
            raise ValueError("FADA online adaptation requires exactly one env")

    resolved_deps = dict(_default_fada_playback_deps(root_dir) if deps is None else deps)
    device_name = select_torch_device() if device is None else str(device)
    checkpoint = resolved_deps["resolve_checkpoint"](playback_cfg, cfg, root_dir)
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    policy_obs_mode = playback_cfg.policy_obs_mode
    if policy_obs_mode == "auto":
        policy_obs_mode = "actor"
    controller = None
    architecture = None
    official_profile = None
    legacy_profile = None
    official_adapter = None
    if playback_cfg.action_mode == "policy":
        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "FADA policy playback requires training.play_checkpoint_path or a resolvable run."
            )
        from unilab.algos.torch.distill.fada_playback import FADAPlaybackController

        loaded = resolved_deps["load_fada_policy"](checkpoint, device=device_name)
        from unilab.algos.torch.distill.fada.checkpoint import LoadedOfficialFADAStudentPolicy
        if isinstance(loaded, LoadedOfficialFADAStudentPolicy):
            from unilab.algos.torch.distill.fada.official_deployment import load_official_playback_profile
            from unilab.algos.torch.distill.fada.runtime_policy import get_fada_runtime_spec
            architecture = get_fada_runtime_spec(loaded.policy)
            # Bind the actual source control contract before creating any env.
            official_profile = load_official_playback_profile(
                cfg, root_dir=root_dir, source_identity=loaded.checkpoint["source_identity"]
            )
        else:
            architecture = loaded.policy.config
            if future_transform is not None or (path_enabled and path_mode in wm_modes) or OmegaConf.select(cfg, "training.play_use_checkpoint_profile", default=False):
                from unilab.algos.torch.distill.fada.legacy_deployment import legacy_profile_from_checkpoint
                from unilab.algos.torch.distill.fada.runtime_policy import get_fada_runtime_spec
                legacy_profile = legacy_profile_from_checkpoint(loaded.checkpoint)
                loaded.policy.legacy_preprocessing = legacy_profile.preprocessing
                architecture = get_fada_runtime_spec(loaded.policy)

        if path_enabled:
            if official_profile is None and (legacy_profile is None or path_mode not in wm_modes):
                raise ValueError("response path following requires official playback; WM modes also admit bound g1_fada_state_v2")
            if path_mode == "latent_wm":
                from unilab.algos.torch.sttt.path_following.latent_runtime import prepare_latent_path_following

                latent_setup = prepare_latent_path_following(
                    path_node, cfg=cfg, playback_cfg=playback_cfg, root_dir=root_dir,
                    checkpoint_path=checkpoint_path, policy=loaded.policy,
                    profile=official_profile if official_profile is not None else legacy_profile,
                    spec=architecture, device=device_name,
                )
            elif path_mode == "planner_command_lora":
                from unilab.algos.torch.sttt.path_following.command_setup import prepare_command_tracking

                command_setup = prepare_command_tracking(
                    path_node, cfg=cfg, playback_cfg=playback_cfg, root_dir=root_dir,
                    checkpoint_path=checkpoint_path, policy=loaded.policy,
                    profile=official_profile if official_profile is not None else legacy_profile,
                    spec=architecture, device=device_name,
                )
                if legacy_profile is not None:
                    legacy_profile = command_setup.execution_profile
                else:
                    official_profile = command_setup.execution_profile
            elif path_mode == "planner_wm_lora":
                from unilab.algos.torch.sttt.path_following.planner_runtime import prepare_planner_path_following

                planner_setup = prepare_planner_path_following(
                    path_node, cfg=cfg, playback_cfg=playback_cfg, root_dir=root_dir,
                    checkpoint_path=checkpoint_path, policy=loaded.policy,
                    profile=official_profile if official_profile is not None else legacy_profile,
                    spec=architecture, device=device_name,
                )
            else:
                from unilab.algos.torch.sttt.path_following.runtime import prepare_path_following

                path_setup = prepare_path_following(
                    path_node, cfg=cfg, playback_cfg=playback_cfg, root_dir=root_dir,
                    checkpoint_path=checkpoint_path, policy=loaded.policy, profile=official_profile,
                    spec=architecture, device=device_name,
                )

        if online is not None:
            from unilab.algos.torch.distill.fada.observation import (
                FADA_G1_STATE_OBSERVATION_CONTRACT,
            )

            if official_profile is None and architecture.observation_contract != FADA_G1_STATE_OBSERVATION_CONTRACT:
                raise ValueError("Online snapshot adaptation requires g1_fada_state_v2")
        elif official_profile is None:
            controller = FADAPlaybackController(loaded.policy, device=device_name)
        log(f"Loading FADA Planner-IDM checkpoint: {checkpoint}")
        completed_name = (
            "completed_steps" if "completed_steps" in loaded.checkpoint else "completed_iterations"
        )
        log(
            "FADA checkpoint diagnostics: "
            f"{completed_name}={int(loaded.checkpoint[completed_name])}, "
            f"obs_dim={architecture.obs_dim}, action_dim={architecture.action_dim}, "
            f"command_dim={architecture.command_dim}, history={architecture.history_length}, "
            f"horizon={architecture.prediction_horizon}"
        )

    if path_enabled and all(item is None for item in (path_setup, latent_setup, planner_setup, command_setup)):
        raise ValueError("path following requires official policy action mode")

    # B2: 通过 distill task config 构造环境, 键盘模式先收敛为静止零速 reset, 再核对 policy IO.
    create_env = resolved_deps["create_env"]
    task_name = str(getattr(cfg.training, "task_name", playback_cfg.task))
    if official_profile is not None and task_name != "G1WalkFlat":
        raise ValueError("official Locomotion playback requires task=g1_walk_flat/mujoco")
    build_env_cfg_override = resolved_deps.get("build_env_cfg_override")
    env_cfg_override = build_env_cfg_override(cfg) if build_env_cfg_override is not None else {}
    env_cfg_override = _apply_keyboard_playback_reset_contract(
        env_cfg_override,
        task_name,
        enabled=playback_cfg.keyboard,
    )
    if official_profile is not None:
        from unilab.algos.torch.distill.fada.official_deployment import (
            build_official_playback_env_override,
        )
        env_cfg_override = build_official_playback_env_override(official_profile, env_cfg_override)
    elif legacy_profile is not None:
        from unilab.algos.torch.distill.fada.legacy_deployment import build_legacy_playback_env_override
        env_cfg_override = build_legacy_playback_env_override(legacy_profile, env_cfg_override)
    if playback_cfg.keyboard:
        log("Keyboard playback reset: standing command with zero base velocity.")
    demo = getattr(getattr(cfg, "demo", None), "figure_eight", None)
    recording = getattr(cfg, "video_recording", None)
    if (demo is not None and demo.enabled and recording is not None and recording.enabled
            and recording.duration_s is not None):
        env_cfg_override["max_episode_seconds"] = max(
            float(env_cfg_override.get("max_episode_seconds") or 0.), float(recording.duration_s) + 1.,
        )
    env = create_env(
        cfg,
        num_envs=int(playback_cfg.num_envs),
        env_cfg_override=env_cfg_override,
        sim_backend="mujoco",
        task_name=task_name,
    )
    if env is None:
        raise RuntimeError("Playback env factory did not return an environment.")
    wrapped_env = None
    try:
        if prepare_rollout_branch:
            env.prepare_isolated_rollout_branch()
        command_program = None
        if demo is not None and bool(getattr(demo, "enabled", False)):
            from unilab.visualization.demo_commands import (
                FigureEightCommandConfig,
                FigureEightCommandProgram,
            )

            command_program = FigureEightCommandProgram.from_config(
                FigureEightCommandConfig(
                    width_m=float(demo.width_m), height_m=float(demo.height_m),
                    speed_m_s=float(demo.speed_m_s),
                    segment_duration_s=float(demo.segment_duration_s),
                    source=getattr(demo, "source", "analytic"),
                ),
                ctrl_dt=float(env.cfg.ctrl_dt),
                prediction_horizon=(architecture.prediction_horizon if architecture is not None else 1),
                window_size=(online.window_size if online is not None else 0),
                update_interval=(online.update_interval if online is not None else 0),
            )
            command_program.validate_environment(
                env.cfg, keyboard=playback_cfg.keyboard or bool(getattr(
                    getattr(cfg, "interactive", None), "keyboard", False,
                )),
            )
        footprint_recorder = None
        footprints = getattr(getattr(cfg, "demo", None), "footprints", None)
        if footprints is not None and bool(getattr(footprints, "enabled", False)):
            from unilab.visualization.footprints import FootprintRecorder

            footprint_recorder = FootprintRecorder(
                num_envs=int(playback_cfg.num_envs), ctrl_dt=float(env.cfg.ctrl_dt),
                max_records=footprints.max_records,
            )
        wrapped_env = resolved_deps["wrapper_cls"](
            env, device=device_name, policy_obs_mode=policy_obs_mode
        )
        if official_profile is not None:
            from unilab.algos.torch.distill.fada.official_deployment import OfficialFADADeploymentAdapter
            from unilab.algos.torch.distill.fada.official_playback import OfficialFADAPlaybackController
            official_adapter = OfficialFADADeploymentAdapter(env, official_profile, device=device_name)
            controller = OfficialFADAPlaybackController(
                loaded.policy, profile=official_profile,
                target_joint_names=official_adapter.target_joint_names, device=device_name,
                future_transform=future_transform,
            )
            official_playback = controller
        elif architecture is not None:
            from unilab.algos.torch.distill.fada_observation import (
                raw_observation_dim_for_fada_contract,
            )

            observed_obs_dim = int(wrapped_env.num_obs)
            observed_action_dim = int(env.action_space.shape[0])
            expected_raw_obs_dim = raw_observation_dim_for_fada_contract(
                architecture.observation_contract,
                policy_observation_dim=architecture.obs_dim,
            )
            if (observed_obs_dim, observed_action_dim) != (
                expected_raw_obs_dim, architecture.action_dim,
            ):
                raise ValueError(
                    "FADA checkpoint/playback IO mismatch: "
                    f"checkpoint_raw=({expected_raw_obs_dim}, {architecture.action_dim}) "
                    f"environment=({observed_obs_dim}, {observed_action_dim})"
                )
            if legacy_profile is not None:
                from unilab.algos.torch.distill.fada.legacy_deployment import validate_legacy_deployment
                validate_legacy_deployment(legacy_profile, env)
                controller = FADAPlaybackController(loaded.policy, device=device_name,
                                                    profile=legacy_profile, future_transform=future_transform)
                official_playback = controller

        if online is not None:
            from unilab.algos.torch.distill.fada.adaptation import FADALoRAConfig
            from unilab.algos.torch.distill.fada.online_controller import (
                OnlineAdaptationController,
            )

            lora_config = FADALoRAConfig(
                rank=online.lora_rank, alpha=online.lora_alpha, dropout=online.lora_dropout,
            )
            controller = OnlineAdaptationController(
                loaded.policy,
                lora_config,
                window_size=online.window_size,
                warmup_steps=online.warmup_steps,
                gamma=online.gamma,
                sigma=online.sigma,
                update_interval=online.update_interval,
                lr=online.learning_rate,
                max_grad_norm=online.max_grad_norm,
                device=device_name,
                **({"playback": controller} if official_profile is not None else {}),
            )
            objective = "expert_trajectory_difference"
            log(
                f"Online adaptation enabled: objective={objective}, "
                f"prediction_horizon={architecture.prediction_horizon}, "
                f"window_size={online.window_size}, gamma={online.gamma}, sigma={online.sigma}, "
                f"warmup_steps={online.warmup_steps}, update_interval={online.update_interval}, "
                f"learning_rate={online.learning_rate}, "
                f"max_grad_norm={online.max_grad_norm}, lora_rank={lora_config.rank}, "
                f"lora_alpha={lora_config.alpha}, lora_dropout={lora_config.dropout}"
            )

        if command_setup is not None:
            from unilab.algos.torch.sttt.path_following.command_runtime import CommandTrackingController

            path_updater = command_setup.bind(official_playback, env)
            if (command_program is not None and not path_node.get("frozen_oat_baseline", False)
                    and path_updater.published_version < 1):
                raise ValueError("held-out playback requires at least one completed calibration update")
            path_config = command_setup.runtime
            pose_factory = resolved_deps.get("create_pose_runtime")
            controller = CommandTrackingController(
                controller, official_playback, env, path_updater, path_config,
                pose_runtime=pose_factory(env, path_config.pose) if pose_factory is not None else None,
                save_checkpoint_path=command_setup.save_checkpoint_path,
            )
            if command_program is not None:
                controller.freeze_for_evaluation()
            log(f"Planner command tracking: source={path_config.pose.odometry_source}, "
                f"window_steps={path_updater.window_steps}")
        elif planner_setup is not None:
            from unilab.algos.torch.sttt.path_following.planner_runtime import PlannerPathFollowingController

            path_updater = planner_setup.bind(official_playback, env)
            path_config = planner_setup.runtime
            pose_factory = resolved_deps.get("create_pose_runtime")
            controller = PlannerPathFollowingController(
                controller, official_playback, env, path_updater, path_config,
                pose_runtime=(pose_factory(env, path_config.pose) if pose_factory is not None else None),
                save_checkpoint_path=planner_setup.save_checkpoint_path,
            )
            log(f"Planner/WM LoRA enabled: source={path_config.pose.odometry_source}, "
                f"window_steps={path_updater.window_steps}, horizon_windows={path_updater.config.horizon_windows}")
        elif latent_setup is not None:
            from unilab.algos.torch.sttt.path_following.latent_runtime import LatentPathFollowingController

            path_updater = latent_setup.bind(official_playback, env)
            path_config = latent_setup.runtime
            pose_factory = resolved_deps.get("create_pose_runtime")
            controller = LatentPathFollowingController(
                controller, official_playback, env, path_updater, path_config,
                pose_runtime=(pose_factory(env, path_config.pose) if pose_factory is not None else None),
                save_checkpoint_path=latent_setup.save_checkpoint_path,
            )
            log(
                f"Latent WM path following enabled: source={path_config.pose.odometry_source}, "
                f"window_steps={path_updater.window_steps}, horizon_windows={path_updater.config.horizon_windows}"
            )
        elif path_setup is not None:
            from unilab.algos.torch.sttt.path_following.runtime import PathFollowingController

            path_updater, path_config = path_setup
            pose_factory = resolved_deps.get("create_pose_runtime")
            controller = PathFollowingController(
                controller, official_playback, env, path_updater, path_config,
                pose_runtime=(pose_factory(env, path_config.pose) if pose_factory is not None else None),
            )
            log(
                f"Path following enabled: source={path_config.pose.odometry_source}, "
                f"window_steps={path_updater.contract['data']['window_steps']}, "
                f"update_interval_steps={path_config.update_interval_steps}"
            )

        log(f"Policy obs mode: {policy_obs_mode}")
        log(f"Action mode: {playback_cfg.action_mode}")
        session = FADAPlaybackSession(
            env=env,
            wrapped_env=wrapped_env,
            device=device_name,
            action_mode=playback_cfg.action_mode,
            controller=controller,
            num_envs=playback_cfg.num_envs,
            official_adapter=official_adapter,
            command_program=command_program,
            footprint_recorder=footprint_recorder,
        )
        return session, policy_obs_mode, checkpoint_path
    except Exception:
        # Never leak a bound controller's tracker/stream, even when it was created
        # after the env; close order stays controller -> wrapped env -> env.
        close_controller = getattr(controller, "close", None)
        try:
            if callable(close_controller):
                close_controller()
        finally:
            if wrapped_env is not None:
                wrapped_env.close()
            else:
                env.close()
        raise
