"""Dual LoRA on the existing playback/pose/window lifecycle, without A or FiLM."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.sttt.odometry_runtime import create_pose_runtime
from unilab.algos.torch.sttt.path_following.critic_capture import CriticCaptureProgram, ForkLatch
from unilab.algos.torch.sttt.path_following.critic_data import AlignedCriticData, CriticEpisodeWriter, RealCriticSample
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.latent_runtime import _ReceivingPoses, _canonical, _digest
from unilab.algos.torch.sttt.path_following.planner_critic import OnlineCostCritic, PretrainedCostCritic, load_pretrained_critic
from unilab.algos.torch.sttt.path_following.runtime import PathFollowingController, PathFollowingRuntimeConfig
from unilab.algos.torch.sttt.path_following.trajectory import MeasuredTrajectory, ReferenceTrajectory
from unilab.algos.torch.sttt.pose_data import PoseRuntimeConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, load_world_model
from unilab.algos.torch.sttt.world_model.motion import MOTION_FRAME
from unilab.algos.torch.sttt.world_model.planner_online import PlannerLoRAUpdater, PlannerOnlineConfig
from unilab.algos.torch.sttt.world_model.sequence_collection import CausalEgoHistory


@dataclass(frozen=True)
class PlannerRuntimeConfig(PathFollowingRuntimeConfig):
    critic_episode_path: Path | None
    capture_provenance: dict[str, Any] | None
    wm_checkpoint_sha256: str | None
    critic_capture: CriticCaptureProgram | None


def _critic_contract(learning: PlannerOnlineConfig) -> dict[str, Any]:
    return dict(gamma=learning.critic_gamma, position_tolerance_m=learning.position_tolerance_m,
                heading_tolerance_rad=learning.heading_tolerance_rad,
                preview_points=learning.trajectory.preview_points,
                preview_spacing_m=learning.trajectory.preview_spacing_m)


def bound_rollout_factory(loaded: LoadedWorldModel, playback: Any, env: Any):
    """Bind imagination to the same joint mapping and control clock as execution."""
    source = loaded.contract["source"]
    actual = {
        "target_joint_names": list(env.get_actuated_joint_names()),
        "target_default_joint_angles": np.asarray(env.default_angles).reshape(-1).tolist(),
        "target_action_scale": np.broadcast_to(np.asarray(env.cfg.control_config.action_scale), (29,)).tolist(),
    }
    for name, value in actual.items():
        if _canonical(source[name]) != _canonical(value):
            raise ValueError(f"WM deployment differs from collected {name}")
    if float(env.cfg.ctrl_dt) != loaded.contract["data"]["ctrl_dt"]:
        raise ValueError("WM control period differs from deployment")
    return partial(PlannerTrackerRollout, policy=playback.policy, profile=playback.profile,
                   preprocessing=source["preprocessing"], **actual)


def validate_wm_policy(loaded: LoadedWorldModel, digest: str, profile: Any, spec: Any) -> None:
    source, data = loaded.contract["source"], loaded.contract["data"]
    expected_source = {"checkpoint_sha256": digest, "source_profile": _canonical(asdict(profile)),
                       "preprocessing": _canonical(dict(spec.preprocessing)), "delta_frame": MOTION_FRAME,
                       "delta_units": ["m", "m", "rad"], "ego_frame": "previous_measurement_horizontal_heading"}
    for name, expected in expected_source.items():
        if _canonical(source.get(name)) != expected:
            raise ValueError(f"WM artifact is incompatible with actual {name}")
    for name, expected in {"ctrl_dt": profile.ctrl_dt, "history_length": spec.history_length,
                           "prediction_horizon": spec.prediction_horizon, "observation_dim": spec.obs_dim,
                           "action_dim": spec.action_dim}.items():
        if data.get(name) != expected:
            raise ValueError(f"WM artifact is incompatible with actual {name}")
    if data.get("command_dim", 7) != spec.command_dim or data.get("observation_contract", "official_compact_64_v1") != spec.observation_contract:
        raise ValueError("WM observation/command identity differs from the policy")


@dataclass(frozen=True)
class PlannerRuntimeSetup:
    loaded: LoadedWorldModel
    learning: PlannerOnlineConfig
    runtime: PlannerRuntimeConfig
    resume_checkpoint_path: Path | None
    save_checkpoint_path: Path | None
    pretrained_critic: PretrainedCostCritic | None

    def bind(self, playback: Any, env: Any) -> PlannerLoRAUpdater:
        rollout_factory = bound_rollout_factory(self.loaded, playback, env)

        if self.resume_checkpoint_path is None:
            critic = None if self.pretrained_critic is None else OnlineCostCritic(
                self.pretrained_critic, rank=self.learning.lora_rank, alpha=self.learning.lora_alpha,
                lr=self.learning.critic_lr, tau=self.learning.critic_tau, dyna_weight=self.learning.critic_dyna_weight,
                max_grad_norm=self.learning.max_grad_norm, device=next(self.loaded.model.parameters()).device)
            updater = PlannerLoRAUpdater(self.loaded, rollout_factory(self.loaded.model), self.learning, critic=critic)
        else:
            updater = PlannerLoRAUpdater.restore(self.resume_checkpoint_path, rollout_factory,
                device=str(next(self.loaded.model.parameters()).device), expected_contract=self.loaded.contract)
            if updater.config != self.learning:
                raise ValueError("online resume changed the dual LoRA learning configuration")
            if updater.critic is not None:
                if not self.learning.adapt_world_model or not self.learning.adapt_planner or self.learning.action_weight <= 0:
                    raise ValueError("a resumed critic requires Planner, WM and positive action supervision")
                updater.critic.validate_base(self.loaded, **_critic_contract(self.learning))
                if self.pretrained_critic is not None:
                    updater.critic.validate_pretrained(self.pretrained_critic)
            elif self.pretrained_critic is not None:
                raise ValueError("cannot add a critic to a no-critic online checkpoint")
        if self.save_checkpoint_path is not None:
            updater.configure_diagnostics(self.save_checkpoint_path)
        return updater


def prepare_planner_path_following(node: Any, *, cfg: Any, playback_cfg: Any, root_dir: str | Path,
                                   checkpoint_path: str | Path, policy: Any, profile: Any,
                                   spec: Any, device: str) -> PlannerRuntimeSetup:
    values = OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else dict(node)
    required = {"enabled", "mode", "checkpoint_path", "learning_config_path", "learning", "update_interval_steps",
                "max_cached_queries", "max_pending_windows", "max_trace_records", "pose", "resume_checkpoint_path", "save_checkpoint_path"}
    if (not isinstance(values, dict) or not required <= set(values)
            or set(values) - required - {"critic_checkpoint_path", "critic_episode_path", "critic_capture"}
            or values["enabled"] is not True or values["mode"] != "planner_wm_lora"):
        raise ValueError("use path_following=planner_wm_lora; A/FiLM configuration is not accepted")
    if playback_cfg.action_mode != "policy" or int(playback_cfg.num_envs) != 1 or playback_cfg.keyboard:
        raise ValueError("dual LoRA requires one policy environment without keyboard control")
    if OmegaConf.select(cfg, "training.task_name") != "G1WalkFlat" or OmegaConf.select(cfg, "training.sim_backend") != "mujoco":
        raise ValueError("dual LoRA requires task=g1_walk_flat/mujoco")
    for path in ("interactive.keyboard", "env.commands.heading_command", "demo.figure_eight.enabled", "online_adaptation.enabled"):
        if OmegaConf.select(cfg, path, default=False):
            raise ValueError(f"disable {path}; Planner LoRA is the only policy adaptation owner")
    if OmegaConf.select(cfg, "env.commands.resampling_time") != 0:
        raise ValueError("the reference path owns nominal commands; disable command resampling")
    root = Path(root_dir)

    def resolve(value):
        if value is None:
            return None
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else root / path

    model_path, learning_path = resolve(values["checkpoint_path"]), resolve(values["learning_config_path"])
    if model_path is None or learning_path is None:
        raise ValueError("provide the independent WM checkpoint and dual LoRA learning config")
    loaded = load_world_model(model_path, device=device)
    with Path(checkpoint_path).open("rb") as handle:
        digest = _digest(handle)
    validate_wm_policy(loaded, digest, profile, spec)
    source = loaded.contract["source"]
    counts = {name: values[name] for name in
              ("update_interval_steps", "max_cached_queries", "max_pending_windows", "max_trace_records")}
    if any(type(value) is not int or value < 1 for value in counts.values()):
        raise ValueError("runtime capacities and update cadence must be positive integers")
    learning = OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(learning_path), OmegaConf.create(values["learning"])), resolve=True)
    if not isinstance(learning, dict) or set(learning) != {"online"} or not isinstance(learning["online"], dict):
        raise ValueError("dual LoRA learning config requires an online mapping")
    pose = PoseRuntimeConfig(**values["pose"])
    if pose.odometry_source == "cuvslam" and not pose.sensor.capture_initial_frame:
        raise ValueError("cuVSLAM requires initial-frame capture")
    resume, save = resolve(values["resume_checkpoint_path"]), resolve(values["save_checkpoint_path"])
    if save is not None and save.exists() and save != resume:
        raise FileExistsError("select a new online output or explicitly resume that checkpoint")
    learning = PlannerOnlineConfig.from_mapping(learning["online"])
    critic_path = resolve(values.get("critic_checkpoint_path"))
    episode_path = resolve(values.get("critic_episode_path"))
    provenance = wm_digest = pretrained = None
    capture = None
    if values.get("critic_capture") is not None:
        if episode_path is None:
            raise ValueError("critic_capture requires critic_episode_path")
        capture = CriticCaptureProgram.prepare(values["critic_capture"], source_profile=source["source_profile"],
            policy_digest=digest, command_dim=spec.command_dim, nominal_speed=learning.trajectory.speed_m_s)
    if critic_path is not None:
        if not learning.adapt_world_model or not learning.adapt_planner or learning.action_weight <= 0:
            raise ValueError("a critic base requires Planner, WM and positive action supervision")
        pretrained = load_pretrained_critic(critic_path, loaded, **_critic_contract(learning))
    if episode_path is not None:
        if (critic_path is not None or resume is not None or learning.adapt_planner or learning.adapt_world_model
                or pose.odometry_source != "simulation"):
            raise ValueError("offline critic capture requires fresh frozen Planner/WM and simulation ground truth")
        if episode_path.exists() or episode_path == save:
            raise FileExistsError("select a new, separate critic episode output")
        with model_path.open("rb") as handle:
            wm_digest = _digest(handle)
        provenance = dict(task=cfg.training.task_name, sim_backend=cfg.training.sim_backend,
                          training_seed=OmegaConf.select(cfg, "training.seed"), torch_seed=torch.initial_seed(),
                          env=OmegaConf.to_container(cfg.env, resolve=True, enum_to_str=True),
                          trajectory=asdict(learning.trajectory), ctrl_dt=profile.ctrl_dt,
                          behavior="frozen_checkpoint_planner_tracker", action_frame="executed_env_input")
        if capture is not None:
            provenance["capture_program"] = asdict(capture)
            if capture.trigger is None:
                del provenance["capture_program"]["trigger"]  # Preserve legacy split identity.
    runtime = PlannerRuntimeConfig(pose=pose, **counts, critic_episode_path=episode_path,
                                  wm_checkpoint_sha256=wm_digest, capture_provenance=provenance, critic_capture=capture)
    return PlannerRuntimeSetup(loaded, learning, runtime, resume, save, pretrained)


class PlannerPathFollowingController(PathFollowingController):
    """The session still owns every physical step; learning never queries the simulator."""

    def __init__(self, inner: Any, playback: Any, env: Any, updater: PlannerLoRAUpdater,
                 config: PlannerRuntimeConfig, *, pose_runtime: Any = None,
                 save_checkpoint_path: Path | None = None) -> None:
        self.ego_history = CausalEgoHistory(max_records=config.max_cached_queries)
        self.save_checkpoint_path = save_checkpoint_path
        self._critic_data = (AlignedCriticData(config.max_cached_queries, playback.spec.history_length)
                             if updater.critic is not None or config.critic_episode_path is not None else None)
        self._critic_samples: deque[RealCriticSample] = deque(maxlen=config.max_cached_queries)
        self._critic_alignment = None
        self._critic_writer: CriticEpisodeWriter | None = None
        self._capture_count = 0
        self._capture_outcome = "recording_cut"
        self.last_pose_update = None
        parameter = next(updater.model.parameters())
        self.critic_branch_receipt: dict[str, Any] | None = None
        trigger = None if config.critic_capture is None else config.critic_capture.trigger
        self._fork_latch = None if trigger is None else ForkLatch(trigger, updater.ctrl_dt)
        self._capture_bounds = (None if config.critic_capture is None else
                                parameter.new_tensor(config.critic_capture.source_command_bounds.ranges))
        self.reference_geometry = ReferenceTrajectory.generate(updater.config.trajectory,
                                                               device=parameter.device, dtype=parameter.dtype)
        source = pose_runtime if pose_runtime is not None else create_pose_runtime(env, config.pose)
        super().__init__(inner, playback, env, updater, config,
            pose_runtime=_ReceivingPoses(source, self._receive_poses), allow_command_changes=True,
            reference_factory=partial(MeasuredTrajectory, config=updater.config.trajectory,
                reference=self.reference_geometry, device=parameter.device, dtype=parameter.dtype))
        updater.ego_history = self.ego_history
        self._learning_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner-wm-learning")
        self._learning_future: Future | None = None
        self._submitted_timestamp = -1

    def _finish_learning(self, *, wait: bool = False) -> None:
        future = self._learning_future
        if future is None or (not wait and not future.done()):
            return
        self.last_update = future.result()
        self._learning_future = None
        self.updater.publish()
        if self.last_update.planner_loss is not None:
            self._last_decision_update = self._submitted_timestamp
        self.trace.append({"event": "learning_complete", "step": self._steps,
            **self.updater.update_counters(), "wm_loss": self.last_update.wm_loss,
            "planner_loss": self.last_update.planner_loss, "body_loss": self.last_update.body_loss,
            "motion_loss": self.last_update.motion_loss, "elapsed_s": self.last_update.elapsed_s,
            "decision_timestamp_ns": self._submitted_timestamp, "diagnostics": self.last_update.diagnostics})

    def _learning_ready(self) -> bool:
        return self._learning_future is None

    def _run_learning(self, samples, decision):
        self._consume_alignment()
        prepared = self.updater.prepare_update(samples, decision, critic_samples=tuple(self._critic_samples))
        self._critic_samples.clear()
        self._submitted_timestamp = -1 if decision is None else decision.timestamp_ns
        self._learning_future = self._learning_executor.submit(self.updater.update_prepared, prepared)
        return None

    def _select_candidate(self, now_ns: int) -> torch.Tensor:
        if self.collector.window.at_boundary:
            self._finish_learning()
        return self._zero

    def _command_for_step(self, command: Any) -> torch.Tensor:
        measured = self.collector.reference
        if measured is None:
            progress = self.reference_geometry.arc[:, 0]
        elif isinstance(measured, MeasuredTrajectory):
            progress = measured.current_state.progress
        else:
            raise TypeError("Planner commands require a measured trajectory")
        with torch.no_grad():
            _, velocity = self.reference_geometry.local_segment(progress, 1, self.updater.ctrl_dt)
            template = torch.as_tensor(command, device=velocity.device, dtype=velocity.dtype)
            nominal = torch.cat((velocity[:, 0], template[:, 3:]), -1)
            capture = self.config.critic_capture
            if capture is not None:
                latch = self._fork_latch
                if latch is not None:
                    latch.observe(self._steps, self._start, self.poses.clock, self.last_pose_update, measured)
                capture.apply(self._steps, nominal, self._capture_bounds, hit=None if latch is None else latch.hit)
            return nominal

    def _receive_poses(self, update: Any, now_ns: int) -> None:
        self.last_pose_update = update
        if self._critic_data is not None:
            self._critic_alignment = update
        self.ego_history.add(update.received_poses)
        record = self.updater.records.get(self._steps)
        if record is not None:
            ego, valid, age = self.ego_history.at(now_ns)
            record.update(next_ego_motion=ego, next_ego_valid=valid, next_ego_age_s=age)

    def _transform(self, query):
        transformed = super()._transform(query)
        if self._critic_data is not None:
            clock, owned = self._queries[self._steps]
            if self.config.critic_episode_path is not None and self._critic_writer is None:
                path = self.config.critic_episode_path
                if self._capture_count:
                    path = path.with_name(f"{path.stem}.{self._capture_count:04d}{path.suffix}")
                self._critic_writer = CriticEpisodeWriter(path, wm_checkpoint_sha256=self.config.wm_checkpoint_sha256,
                    policy_checkpoint_sha256=self.updater.contract["source"]["checkpoint_sha256"],
                    provenance=self.config.capture_provenance, episode_index=self._capture_count)
                self._capture_count += 1
            with torch.no_grad():
                row = self._critic_data.query(self._steps, clock, owned, self.ego_history.at(clock.timestamp_ns),
                                              self.updater.rollout.source_to_env)
                if row is not None:
                    self._accept_critic_sample(row)
                capture = self.config.critic_capture
                if capture is not None and self._steps == (capture.decision_step if self._fork_latch is None
                                                           else self._fork_latch.hit):
                    origin_id = capture.origin_id(env=self.env, start_ns=self._start.timestamp_ns,
                        now_ns=clock.timestamp_ns, ctrl_dt=self.updater.ctrl_dt, update=self.last_pose_update,
                        measured=self.collector.reference, query=self._critic_data.queries[self._steps][1], step=self._steps)
                    self._critic_writer.set_branch_receipt(origin_id, capture.branch, self._steps)
                    self.critic_branch_receipt = dict(origin_id=origin_id, branch=capture.branch,
                                                      decision_transition_id=self._steps)
        return transformed

    def _accept_critic_sample(self, sample: RealCriticSample) -> None:
        if self._critic_writer is not None:
            self._critic_writer.append(sample)
        if self.updater.critic is not None:
            self._critic_samples.append(sample)

    def _consume_alignment(self) -> None:
        update, self._critic_alignment = self._critic_alignment, None
        if update is not None and self.collector.reference is not None:
            for row in self._critic_data.aligned(update, self.collector.reference, self.updater.records,
                                                 require_truth=self._critic_writer is not None):
                self._accept_critic_sample(row)

    def _record(self, clock) -> None:
        # No learning submission at most ticks: still consume the verified aligned intervals exactly once.
        self._consume_alignment()
        super()._record(clock)

    def on_env_step(self, *, executed_action: Any, next_observation: Any, done: Any = None) -> dict[str, float | int]:
        if self._closed or self._failed or self._terminal or self._before is None:
            raise RuntimeError("no live Planner query to complete")
        try:
            terminal = done is not None and bool(torch.as_tensor(done).any())
            if self._critic_writer is not None:
                state = self.env.state
                if terminal:
                    self._capture_outcome = ("terminated" if np.any(state.terminated) else
                                             "timeout" if np.any(state.truncated) else "done_unknown")
                else:
                    # A terminal step may already expose reset-row payload truth in its info carrier.
                    self._critic_writer.payload(self._steps, state.info)
            if not terminal:
                before, query = self._queries[self._steps]
                compact = self.playback.project_observation(next_observation).detach()
                source_action = self.playback.last_source_action
                action = torch.as_tensor(executed_action, device=query.command.device, dtype=query.command.dtype).detach()
                if source_action is None or action.shape != (1, 29) or compact.shape != (1, self.updater.model.config.obs_dim):
                    raise ValueError("WM records require actual ENV/SOURCE commands and aligned next proprioception")
                if not bool(torch.isfinite(action).all()) or not bool(torch.isfinite(compact).all()):
                    raise ValueError("WM records require finite measured transitions")
                ego, valid, age = self.ego_history.at(before.timestamp_ns)
                self.updater.record_transition(self._steps, {
                    "observation": query.observation_history[0, -1].cpu().numpy().copy(),
                    "next_observation": compact[0].cpu().numpy().copy(), "action": action[0].cpu().numpy().copy(),
                    "source_action": source_action[0].detach().cpu().numpy().copy(),
                    "residual": self._locked[0].cpu().numpy().copy(), "command": query.command[0].cpu().numpy().copy(),
                    "ego_motion": ego, "ego_valid": valid, "ego_age_s": age,
                }, capacity=self.config.max_cached_queries)
            return super().on_env_step(executed_action=executed_action, next_observation=next_observation, done=done)
        except Exception as error:
            if not self._failed:
                self._fail(str(error))
            raise

    def _finish_capture(self, default: str) -> None:
        if self._critic_writer is not None:
            writer, self._critic_writer = self._critic_writer, None
            outcome = self._capture_outcome
            if self._failed:
                update = self.last_pose_update
                outcome = ("localization_failure" if self.collector.halted or update is not None and
                           (update.invalidated or update.status == "lost") else "runtime_error")
            elif (default == outcome == "recording_cut" and self._fork_latch is not None
                  and self._fork_latch.hit is None and self._steps >= self._fork_latch.trigger['last_step'] + 1):
                outcome = "trigger_missed"
            writer.finish(default if outcome == "recording_cut" else outcome)
            self._capture_outcome = "recording_cut"

    def reset(self, done: Any = None) -> None:
        if done is not None and not bool(torch.as_tensor(done).any()):
            return
        self._finish_learning(wait=True)
        self._finish_capture("reset")
        if self._critic_data is not None:
            self._critic_data.reset()
        self._critic_samples.clear()
        self._critic_alignment = None
        self.critic_branch_receipt = None
        if self._fork_latch is not None:
            self._fork_latch.reset()
        self.ego_history.clear()
        self.last_pose_update = None
        self.updater.discard_pending()
        super().reset(done)

    def close(self) -> None:
        if self._closed:
            return
        try:
            try:
                self._finish_learning(wait=True)
            except Exception:
                self._capture_outcome = "runtime_error"
                raise
            finally:
                self._finish_capture("recording_cut")
            if self.save_checkpoint_path is not None and not self._failed:
                self.updater.save(self.save_checkpoint_path)
        finally:
            self._learning_executor.shutdown(wait=True, cancel_futures=True)
            super().close()
