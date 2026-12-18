"""Differentiable Planner–Tracker imagination from observed physical histories."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Iterator

import torch
from torch import nn

from unilab.algos.torch.distill.fada.legacy_deployment import LegacyFADAPlaybackProfile, validate_execution_preprocessing
from unilab.algos.torch.distill.fada.runtime_policy import (
    FADAFutureQuery, OfficialFADAPlaybackProfile, get_fada_runtime_spec, invoke_fada_idm, invoke_fada_planner,
)
from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.intervention import compose_joint_position_residual
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.motion import motion_prefix, window_motion
from unilab.algos.torch.sttt.world_model.reference import with_planner_tangent
from unilab.algos.torch.sttt.world_model.types import LatentState, RolloutStart

if TYPE_CHECKING:
    from .collection import CommandWindow


@dataclass(frozen=True)
class CommandRolloutStart:
    """Physical state and SOURCE policy history; no path, residual or geometry."""

    latent: LatentState
    observation_history: torch.Tensor
    action_history: torch.Tensor
    history_valid_mask: torch.Tensor


@dataclass(frozen=True)
class PlannerRolloutResult:
    """Physical predictions without an external residual actor."""

    actions: torch.Tensor
    source_actions: torch.Tensor
    commands: torch.Tensor
    final_latent: LatentState
    body_delta: torch.Tensor
    terminal_path: PathState | None = None
    terminal_action: torch.Tensor | None = None
    decoded_observations: torch.Tensor | None = None

    @property
    def window_displacement(self) -> torch.Tensor:
        """Window-frame x,y and accumulated yaw, using each interval's starting heading."""
        return motion_prefix(self.body_delta)[:, -1]


@dataclass(frozen=True)
class RolloutResult:
    """Every transition uses ENV actions; Tracker histories use SOURCE actions.

    ``risk`` contains event probabilities (sigmoid of model logits), not logits.
    ``residuals`` has one source-order physical-radian value per held window.
    ``path_delta`` contains tangent displacement, lateral/heading-error increments.
    """

    errors: torch.Tensor
    path_delta: torch.Tensor
    actions: torch.Tensor
    source_actions: torch.Tensor
    residuals: torch.Tensor
    risk: torch.Tensor
    commands: torch.Tensor
    final_latent: LatentState
    target_speed: torch.Tensor
    body_delta: torch.Tensor
    decision_contexts: torch.Tensor


@contextmanager
def _eval_model(model: nn.Module) -> Iterator[None]:
    training = tuple((module, module.training) for module in model.modules())
    try:
        model.eval()
        yield
    finally:
        for module, enabled in training:
            module.training = enabled


@contextmanager
def _frozen_model(model: nn.Module) -> Iterator[None]:
    """Freeze weights, not operations: input derivatives must cross the model."""
    parameters = tuple(model.parameters())
    requires_grad = tuple(parameter.requires_grad for parameter in parameters)
    with _eval_model(model):
        try:
            for parameter in parameters:
                parameter.requires_grad_(False)
            yield
        finally:
            for parameter, enabled in zip(parameters, requires_grad):
                parameter.requires_grad_(enabled)


def _anchored(measured: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """Measured forward value with the tangent of the corresponding prediction."""
    return measured.detach() + (predicted - predicted.detach())


def _motion_jacobian(motion: torch.Tensor, parameters: Sequence[nn.Parameter]) -> tuple[torch.Tensor, torch.Tensor]:
    jacobian = motion.new_empty((motion.numel(), sum(parameter.numel() for parameter in parameters)))
    for row in range(motion.numel()):
        gradients = torch.autograd.grad(motion[row], parameters, retain_graph=row + 1 < motion.numel())
        torch.cat([gradient.reshape(-1) for gradient in gradients], out=jacobian[row])
    return motion.detach(), jacobian


class PlannerTrackerRollout:
    """Use the real source clip and deployment affine map without an environment.

    Velocity commands are held over imagination; the two gait phases advance
    each control tick using the source profile clock. For ``command_fixed`` a
    stationary command retains its already-observed standing phase. There are
    no invented command changes, resets, observations or future SLAM labels.
    """

    def __init__(
        self,
        model: nn.Module,
        policy: nn.Module,
        profile: OfficialFADAPlaybackProfile | LegacyFADAPlaybackProfile,
        preprocessing: Mapping[str, Any],
        *,
        target_joint_names: Sequence[str],
        target_default_joint_angles: Sequence[float] | torch.Tensor,
        target_action_scale: float | Sequence[float] | torch.Tensor,
    ) -> None:
        self.model = model
        self.policy = policy
        self.profile = profile
        self.spec = get_fada_runtime_spec(policy)
        expected = (64, 29, 7) if self.spec.family == "official" else (66, 29, 3)
        if (self.spec.obs_dim, self.spec.action_dim, self.spec.command_dim) != expected or model.config.obs_dim != self.spec.obs_dim:
            raise ValueError("latent rollout model and policy execution dimensions differ")
        if self.spec.family == "legacy" and not isinstance(profile, LegacyFADAPlaybackProfile):
            raise ValueError("legacy rollout requires its embedded execution profile")
        if profile.gait_clock_mode not in {"continuous", "command_fixed"}:
            raise ValueError("latent rollout requires a continuous or command_fixed source clock")
        if any(not math.isfinite(value) or value <= 0 for value in (profile.ctrl_dt, profile.gait_frequency)):
            raise ValueError("latent rollout requires positive finite source timing")
        if not math.isclose(model.config.ctrl_dt, profile.ctrl_dt, rel_tol=0., abs_tol=1e-9):
            raise ValueError("WM integration period and Planner–Tracker clock differ")
        if profile.clip_actions is not None and (not math.isfinite(profile.clip_actions) or profile.clip_actions <= 0):
            raise ValueError("invalid source action clip")
        self.preprocessing = validate_execution_preprocessing(preprocessing)
        if self.spec.preprocessing is not None and self.preprocessing != self.spec.preprocessing:
            raise ValueError("rollout preprocessing differs from the policy checkpoint")
        scales = self.preprocessing["term_scale"]
        self.position_scale = float(scales["dof_pos"])
        self.velocity_scale = float(scales["dof_vel"])
        parameter = next(policy.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        source_from_target = torch.tensor(profile.source_indices(target_joint_names), device=self.device, dtype=torch.long)
        self._source_from_target = source_from_target
        self._target_from_source = torch.argsort(source_from_target)
        default = torch.as_tensor(target_default_joint_angles, device=self.device, dtype=self.dtype)
        scale = torch.as_tensor(target_action_scale, device=self.device, dtype=self.dtype)
        if scale.ndim == 0:
            scale = scale.expand(29)
        if default.shape != (29,) or scale.shape != (29,) or not bool(torch.isfinite(default).all()) or not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError("rollout requires finite target defaults and positive per-joint target scales")
        source_default = torch.tensor(profile.default_joint_pos, device=self.device, dtype=self.dtype).index_select(0, self._target_from_source)
        source_scale = torch.tensor(profile.action_scale, device=self.device, dtype=self.dtype).index_select(0, self._target_from_source)
        if not bool(torch.isfinite(source_default).all()) or not bool(torch.isfinite(source_scale).all()) or bool((source_scale <= 0).any()):
            raise ValueError("rollout requires finite source defaults and positive source scales")
        self._action_gain = (source_scale / scale).detach()
        self._action_bias = ((source_default - default) / scale).detach()
        phase_delta = 2.0 * math.pi * profile.gait_frequency * profile.ctrl_dt
        self._phase_delta = phase_delta
        self._phase_sin, self._phase_cos = math.sin(phase_delta), math.cos(phase_delta)
        # The original Planner/Tracker are never optimization variables. Do not
        # use their no-grad playback entrypoints: A needs the input Jacobians.
        policy.eval()
        policy.requires_grad_(False)

    def source_to_env(self, action: torch.Tensor) -> torch.Tensor:
        """Affine deployment mapping for [...,29] already-clipped SOURCE commands."""
        self._validate_action(action)
        return action.index_select(-1, self._target_from_source) * self._action_gain + self._action_bias

    def env_to_source(self, action: torch.Tensor) -> torch.Tensor:
        """Inverse affine mapping for [...,29] ENV commands, without clipping."""
        self._validate_action(action)
        return ((action - self._action_bias) / self._action_gain).index_select(-1, self._source_from_target)

    def _validate_action(self, action: torch.Tensor) -> None:
        if action.ndim < 1 or action.shape[-1] != 29 or action.dtype != self.dtype or action.device != self.device:
            raise ValueError("action mapping requires [...,29] with the policy dtype and device")

    def _validate_history(
        self, observations: torch.Tensor, actions: torch.Tensor, valid: torch.Tensor,
    ) -> None:
        if observations.ndim != 3 or observations.shape[0] < 1 or observations.shape[1:] != (self.spec.history_length, self.spec.obs_dim):
            raise ValueError("rollout observation history differs from the checkpoint dimensions")
        batch, history = observations.shape[:2]
        if actions.shape != (batch, history, 29) or valid.shape != (batch, history) or valid.dtype != torch.bool or valid.device != self.device:
            raise ValueError("rollout requires aligned SOURCE action history and boolean valid mask")
        for value in (observations, actions):
            if value.dtype != self.dtype or value.device != self.device or not bool(torch.isfinite(value).all()):
                raise ValueError("rollout history must be finite and match the policy dtype and device")
        if not bool(valid[:, -1].all()) or bool((valid[:, :-1] & ~valid[:, 1:]).any()):
            raise ValueError("rollout history must have a nonempty valid suffix")
        if self.spec.family == "official" and (bool((observations[~valid] != 0).any()) or bool((actions[~valid] != 0).any())):
            raise ValueError("official rollout history padding must be zero")

    @torch.no_grad()
    def encode_start(
        self,
        query: FADAFutureQuery,
        *,
        errors: torch.Tensor,
        previous_residual: torch.Tensor,
        ego_motion: torch.Tensor | None = None,
        ego_valid: torch.Tensor | None = None,
        ego_age_s: torch.Tensor | None = None,
        path_state: PathState | None = None,
    ) -> RolloutStart:
        """Own a current query; optional ego fields describe its entire history.

        ``ego_motion`` is [B,H,3]; validity and age are [B,H,1]. Only
        previously available measurements belong here, never future labels.
        Histories already include the current observation and its preceding
        SOURCE command. Padding and the first valid reset action remain zero
        after conversion to ENV semantics (even with nonzero affine bias).
        """
        if query.profile != self.profile or validate_execution_preprocessing(query.preprocessing) != self.preprocessing:
            raise ValueError("rollout query source profile or preprocessing mismatch")
        return self.encode_observed_start(
            query.observation_history, query.action_history, query.history_valid_mask, query.command,
            errors=errors, previous_residual=previous_residual, ego_motion=ego_motion,
            ego_valid=ego_valid, ego_age_s=ego_age_s, path_state=path_state,
        )

    @torch.no_grad()
    def encode_observed_start(
        self, observation_history: torch.Tensor, action_history: torch.Tensor,
        history_valid_mask: torch.Tensor, command: torch.Tensor, *,
        errors: torch.Tensor, previous_residual: torch.Tensor,
        ego_motion: torch.Tensor | None = None, ego_valid: torch.Tensor | None = None,
        ego_age_s: torch.Tensor | None = None, path_state: PathState | None = None,
    ) -> RolloutStart:
        """Encode owned physical histories without querying or advancing Tracker."""
        observations = observation_history.detach().clone()
        source_actions = action_history.detach().clone()
        valid = history_valid_mask.detach().clone()
        self._validate_history(observations, source_actions, valid)
        self._validate_context(observations.shape[0], errors, command, previous_residual)
        batch, history = observations.shape[:2]
        ego_motion = observations.new_zeros(batch, history, 3) if ego_motion is None else ego_motion
        ego_valid = torch.zeros(batch, history, 1, device=self.device, dtype=torch.bool) if ego_valid is None else ego_valid
        ego_age_s = observations.new_zeros(batch, history, 1) if ego_age_s is None else ego_age_s
        with _frozen_model(self.model):
            latent = self._encode_physical_history(
                observations, source_actions, valid, ego_motion, ego_valid, ego_age_s, generator=None)
        if path_state is None:
            config = TrajectoryConfig(speed_m_s=max(float(command[:, :2].norm(dim=-1).mean()), .01))
            reference = ReferenceTrajectory.generate(config, batch_size=batch, device=self.device, dtype=self.dtype)
            heading = -errors[:, 1:2]
            c, s = heading.cos(), heading.sin()
            x, y = reference.xy[..., 0], reference.xy[..., 1]
            xy = torch.stack((c * x - s * y + errors[:, :1] * s,
                              s * x + c * y - errors[:, :1] * c), -1)
            reference = ReferenceTrajectory(xy, reference.speed, config)
            path_state = PathState(reference, errors.new_zeros(batch, 3), errors.new_zeros(batch))
        return RolloutStart(
            latent=latent.detach().clone(), observation_history=observations,
            action_history=source_actions, history_valid_mask=valid,
            errors=errors.detach().clone(), command=command.detach().clone(),
            previous_residual=previous_residual.detach().clone(),
            ego_motion=ego_motion.detach().clone(), ego_valid=ego_valid.detach().clone(),
            ego_age_s=ego_age_s.detach().clone(),
            path_state=path_state.detach(),
        )

    def _encode_physical_history(
        self, observations: torch.Tensor, source_actions: torch.Tensor, valid: torch.Tensor,
        ego_motion: torch.Tensor | None, ego_valid: torch.Tensor | None, ego_age_s: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> LatentState:
        batch, history = observations.shape[:2]
        for name, value, width in (("ego_motion", ego_motion, 3), ("ego_valid", ego_valid, 1), ("ego_age_s", ego_age_s, 1)):
            if value is not None and (value.shape != (batch, history, width) or value.device != self.device):
                raise ValueError(f"{name} must cover the full current [B,H,{width}] history")
        previous_valid = torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1]), dim=1)
        env_actions = self.source_to_env(source_actions).masked_fill(~(valid & previous_valid).unsqueeze(-1), 0.)
        return self.model.encode_history(observations, env_actions, valid, ego_motion=ego_motion,
                                         ego_valid=ego_valid, ego_age_s=ego_age_s, generator=generator)

    def encode_command_start(
        self, observation_history: torch.Tensor, action_history: torch.Tensor,
        history_valid_mask: torch.Tensor, command: torch.Tensor, *,
        ego_motion: torch.Tensor, ego_valid: torch.Tensor, ego_age_s: torch.Tensor,
        generator: torch.Generator, _train_wm: bool = False,
    ) -> CommandRolloutStart:
        """Borrow the histories and retain the posterior graph only for WM fitting."""
        mode = _eval_model(self.model) if _train_wm else _frozen_model(self.model)
        with mode, (nullcontext() if _train_wm else torch.no_grad()):
            return self._encode_command_start(
                observation_history, action_history, history_valid_mask, command,
                ego_motion=ego_motion, ego_valid=ego_valid, ego_age_s=ego_age_s, generator=generator)

    def _encode_command_start(
        self, observation_history: torch.Tensor, action_history: torch.Tensor,
        history_valid_mask: torch.Tensor, command: torch.Tensor, *,
        ego_motion: torch.Tensor, ego_valid: torch.Tensor, ego_age_s: torch.Tensor,
        generator: torch.Generator,
    ) -> CommandRolloutStart:
        obs, source, valid = observation_history.detach(), action_history.detach(), history_valid_mask.detach()
        self._validate_history(obs, source, valid)
        if (command.shape != (obs.shape[0], self.spec.command_dim) or command.device != self.device
                or command.dtype != self.dtype or not bool(torch.isfinite(command).all())):
            raise ValueError("command start requires the full finite deployed command")
        if not isinstance(generator, torch.Generator):
            raise ValueError("command rollout requires a private torch.Generator")
        latent = self._encode_physical_history(obs, source, valid, ego_motion, ego_valid, ego_age_s, generator)
        return CommandRolloutStart(latent, obs, source, valid)

    def _validate_context(
        self, batch: int, errors: torch.Tensor, command: torch.Tensor, residual: torch.Tensor,
    ) -> None:
        for name, value, width in (("errors", errors, 2), ("command", command, self.spec.command_dim), ("previous_residual", residual, 29)):
            if value.shape != (batch, width) or value.dtype != self.dtype or value.device != self.device or not bool(torch.isfinite(value).all()):
                raise ValueError(f"rollout {name} must be finite [B,{width}] with the policy dtype and device")

    def _advance_command(self, command: torch.Tensor) -> torch.Tensor:
        if self.spec.family == "legacy":
            return command
        sine, cosine = command[:, 3:5], command[:, 5:7]
        next_phase = torch.cat((
            sine * self._phase_cos + cosine * self._phase_sin,
            cosine * self._phase_cos - sine * self._phase_sin,
        ), dim=-1)
        if self.profile.gait_clock_mode == "command_fixed":
            active = (command[:, :3] != 0).any(dim=-1, keepdim=True)
            next_phase = torch.where(active, next_phase, command[:, 3:7])
        return torch.cat((command[:, :3], next_phase), dim=-1)

    def with_source_phase(self, previous: torch.Tensor, observation: torch.Tensor,
                          command: torch.Tensor) -> torch.Tensor:
        """Advance the legacy observation clock; official phase lives in the command."""
        if self.spec.family != "legacy":
            return observation
        phase = (previous[:, 64:66] + self._phase_delta).remainder(2. * math.pi)
        if self.profile.gait_clock_mode == "command_fixed":
            phase = torch.where((command != 0).any(-1, keepdim=True), phase, previous[:, 64:66])
        return torch.cat((observation[:, :64], phase), -1)

    def advance_history(
        self, observations: torch.Tensor, source_actions: torch.Tensor, valid: torch.Tensor,
        next_observation: torch.Tensor, source_action: torch.Tensor, command: torch.Tensor,
        *, next_source_phase: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one imagined observation and the preceding clipped SOURCE action."""
        if next_source_phase is None:
            next_observation = self.with_source_phase(observations[:, -1], next_observation, command)
        else:
            # Only the exogenous legacy clock is recorded. Proprioception is always predicted.
            next_observation = torch.cat((next_observation[:, :64], next_source_phase), -1)
        # The existing prefix already has deployment padding: zero for official,
        # repeated reset observations for legacy. Shifting preserves both.
        return (torch.cat((observations[:, 1:], next_observation[:, None]), 1),
                torch.cat((source_actions[:, 1:], source_action[:, None]), 1),
                torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1))

    def planner_references(self, observations: torch.Tensor, source: torch.Tensor, valid: torch.Tensor,
                           commands: torch.Tensor) -> torch.Tensor:
        """Raw deployed Planner future for each recorded query; no Tracker, clip or ENV map."""
        return invoke_fada_planner(self.policy, self.spec, observations, source, commands, history_valid_mask=valid)

    def policy_step(self, observations: torch.Tensor, source_actions: torch.Tensor,
                    valid: torch.Tensor, command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Query the nominal deployed Planner–Tracker without advancing time."""
        return self._policy_step(observations, source_actions, valid, command, residual=None)

    def _policy_step(self, observations: torch.Tensor, source_actions: torch.Tensor,
                     valid: torch.Tensor, command: torch.Tensor, *,
                     residual: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        future = self.planner_references(observations, source_actions, valid, command)
        if residual is not None:
            future = compose_joint_position_residual(
                future, residual, ctrl_dt=self.profile.ctrl_dt, position_scale=self.position_scale,
                velocity_scale=self.velocity_scale, observation_contract=self.spec.observation_contract,
            )
        source = invoke_fada_idm(self.policy.idm, self.spec, observations, source_actions,
                                 command, future, history_valid_mask=valid)[:, 0]
        if self.profile.clip_actions is not None:
            source = source.clamp(-self.profile.clip_actions, self.profile.clip_actions)
        return source, self.source_to_env(source)

    def _imagine_step(
        self, latent: LatentState, observations: torch.Tensor, history_actions: torch.Tensor,
        valid: torch.Tensor, command: torch.Tensor, residual: torch.Tensor | None = None,
        *, generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, LatentState]:
        if residual is None:
            source, action = self.policy_step(observations, history_actions, valid, command)
        else:
            source, action = self._policy_step(observations, history_actions, valid, command, residual=residual)
        motion = self.model.motion(latent, action)
        following, _ = self.model.prior(latent, action, generator=generator)
        return source, action, motion, following

    def run_command_window(
        self, observation_history: torch.Tensor, action_history: torch.Tensor,
        history_valid_mask: torch.Tensor, commands: torch.Tensor, *,
        ego_motion: torch.Tensor, ego_valid: torch.Tensor, ego_age_s: torch.Tensor,
        generator: torch.Generator, source_phases: torch.Tensor | None = None,
        prior_generator: torch.Generator | None = None,
        _train_wm: bool = False,
        capture_decoded: bool = False,
        start: CommandRolloutStart | None = None,
    ) -> PlannerRolloutResult:
        """Replan on each full command, not path feedback or replayed joint actions.

        Supply a fresh, identically seeded device generator for paired predictions. All
        categorical draws, including the initial posterior, come from that stream.
        With a prepared ``start`` from these histories, the generator must already
        be positioned at the first prior draw. The start is never mutated.
        Legacy command_fixed clocks may restart on stop/start: supply the two
        phase channels per decision, never future proprioception. Official clocks are
        already included in the 7D commands.
        The internal WM fit path keeps gradients through posterior/prior and
        imagined feedback while freezing the entire Planner–Tracker. Opt-in
        ``decoded_observations`` are raw post-tick decodes, before any phase override.
        """
        if (commands.ndim != 3 or commands.shape[0] != observation_history.shape[0] or commands.shape[1] < 1
                or commands.shape[2] != self.spec.command_dim or commands.dtype != self.dtype
                or commands.device != self.device or not bool(torch.isfinite(commands).all())):
            raise ValueError("command rollout requires finite full commands [B,H,command_dim] with H >= 1")
        commands = commands.detach()
        if source_phases is not None:
            if (self.spec.family != "legacy" or source_phases.shape != (*commands.shape[:2], 2)
                    or source_phases.dtype != self.dtype or source_phases.device != self.device
                    or not bool(torch.isfinite(source_phases).all())
                    or not torch.equal(source_phases[:, 0], observation_history[:, -1, 64:66])):
                raise ValueError("recorded legacy phases must be finite [B,H,2] aligned to the start observation")
            source_phases = source_phases.detach()
        elif self.spec.family == "legacy" and self.profile.gait_clock_mode == "command_fixed" and commands.shape[1] > 1:
            raise ValueError("legacy command_fixed windows require the recorded source clock at each decision")
        model_mode = _eval_model(self.model) if _train_wm else _frozen_model(self.model)
        policy = self.policy if _train_wm else self.policy.idm
        source_actions, actions, motions = [], [], []
        decoded_observations = [] if capture_decoded else None
        with model_mode, _frozen_model(policy):
            if start is None:
                with nullcontext() if _train_wm else torch.no_grad():
                    start = self._encode_command_start(
                        observation_history, action_history, history_valid_mask, commands[:, 0],
                        ego_motion=ego_motion, ego_valid=ego_valid, ego_age_s=ego_age_s, generator=generator)
            obs, history_actions, valid = start.observation_history, start.action_history, start.history_valid_mask
            latent = start.latent
            if prior_generator is not None:
                generator = prior_generator
            for tick, command in enumerate(commands.unbind(1)):
                source, env, motion, latent = self._imagine_step(
                    latent, obs, history_actions, valid, command, generator=generator)
                source_actions.append(source)
                actions.append(env)
                motions.append(motion)
                has_next_decision = tick + 1 < commands.shape[1]
                if has_next_decision or decoded_observations is not None:
                    decoded = self.model.decode(latent)
                    if decoded_observations is not None:
                        decoded_observations.append(decoded)
                    if has_next_decision:
                        obs, history_actions, valid = self.advance_history(
                            obs, history_actions, valid, decoded, source, command,
                            next_source_phase=None if source_phases is None else source_phases[:, tick + 1])
        return PlannerRolloutResult(
            actions=torch.stack(actions, 1), source_actions=torch.stack(source_actions, 1),
            commands=commands, final_latent=latent, body_delta=torch.stack(motions, 1),
            decoded_observations=None if decoded_observations is None else torch.stack(decoded_observations, 1),
        )

    @torch.enable_grad()
    def linearize_command_window(
        self, observation_history: torch.Tensor, action_history: torch.Tensor,
        history_valid_mask: torch.Tensor, commands: torch.Tensor, *,
        ego_motion: torch.Tensor, ego_valid: torch.Tensor, ego_age_s: torch.Tensor,
        generator: torch.Generator, parameters: Sequence[nn.Parameter],
        source_phases: torch.Tensor | None = None,
        prior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return y[3], J[3,N] at the caller's installed execution-version LoRA.

        One closed-loop forward, three reverse passes in the supplied coordinate order.
        This is the categorical WM's straight-through surrogate Jacobian, not a finite
        difference of its discontinuous sampled output. No parameter .grad is accumulated.
        """
        if observation_history.shape[0] != 1 or not parameters:
            raise ValueError("linearization requires one execution window and ordered Planner parameters")
        predicted = self.run_command_window(
            observation_history, action_history, history_valid_mask, commands,
            ego_motion=ego_motion, ego_valid=ego_valid, ego_age_s=ego_age_s,
            generator=generator, source_phases=source_phases, prior_generator=prior_generator).window_displacement[0]
        return _motion_jacobian(predicted, parameters)

    @torch.enable_grad()
    def linearize_anchored_windows(
        self, windows: Sequence[CommandWindow], *, parameters: Sequence[nn.Parameter], generator: torch.Generator,
        recovery: str = 'none',
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Linearize one contiguous execution; score each original segment in its own heading frame."""
        motion = self.anchored_segment_motion(windows, generator=generator, recovery=recovery)
        return _motion_jacobian(motion, parameters)

    def anchored_segment_motion(self, windows: Sequence[CommandWindow], *, generator: torch.Generator,
                                recovery: str = 'none', train_wm: bool = False) -> torch.Tensor:
        """Continuous anchored forward shared by the deployed Jacobian and WM tangent training."""
        if not windows or any(not w.segments for w in windows):
            raise ValueError("anchored linearization requires measured segments and ordered parameters")
        s = windows[0].start
        if s.observation_history.shape[0] != 1:
            raise ValueError("anchored linearization requires one execution history")

        def rows(name, dtype=None):
            # Read each decision exactly once. The terminal observation/ego row of
            # a window is not a second decision at the following window's first tick.
            parts = [torch.as_tensor(w.sequence[name][:len(w.sequence["commands"])],
                                     device=self.device, dtype=dtype or self.dtype).detach() for w in windows]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        commands, real = rows("commands"), rows("observations")
        actual_env, actual_source = rows("actions"), rows("source_actions")
        ego, ego_valid, age = rows("ego_motion"), rows("ego_valid", torch.bool), rows("ego_age_s")
        encode = self._encode_command_start if train_wm else self.encode_command_start
        anchor = with_planner_tangent if train_wm else _anchored
        start = encode(s.observation_history, s.action_history, s.history_valid_mask,
            commands[:1], ego_motion=s.ego_motion, ego_valid=s.ego_valid, ego_age_s=s.ego_age_s, generator=generator)
        obs, history_actions, valid = start.observation_history, start.action_history, start.history_valid_mask
        latent = measured = start.latent
        # Keep prior draw t paired with the unanchored baseline's draw t. The
        # posterior uses a separate stream at the same initial RNG position.
        posterior_rng = generator.clone_state()
        motions = []
        pitches = []
        with (_eval_model(self.model) if train_wm else _frozen_model(self.model)), _frozen_model(self.policy.idm):
            for t in range(len(commands)):
                command = commands[t:t + 1]
                source, env = self.policy_step(obs, history_actions, valid, command)
                motions.append(self.model.motion(latent, env))
                pitch_tick = recovery == 'speed_pitch' and (t < 7 or t >= 33)
                if t + 1 == len(commands) and not pitch_tick:
                    break
                prior, _ = self.model.prior(latent, env, generator=generator)
                if pitch_tick:
                    decoded = self.model.decode(prior)
                    observed = (real[t + 1:t + 2] if t + 1 < len(commands) else
                                torch.as_tensor(windows[-1].sequence['observations'][-1:],
                                                device=self.device, dtype=self.dtype))
                    gravity = anchor(observed, decoded)
                    gravity = gravity[:, 3:6] if gravity.shape[-1] == 66 else gravity[:, -3:]
                    # Body +x points forward; leaning back gives gravity a negative x projection.
                    pitches.append(torch.atan2(-gravity[:, 0], gravity[:, 1:].norm(dim=1)))
                if t + 1 == len(commands):
                    break
                nxt = slice(t + 1, t + 2)
                with nullcontext() if train_wm else torch.no_grad():
                    measured, _, _ = self.model.posterior(measured, actual_env[t:t + 1], real[nxt],
                        ego_motion=ego[nxt], ego_valid=ego_valid[nxt], ego_age_s=age[nxt], generator=posterior_rng)
                latent = LatentState(anchor(measured.state, prior.state), anchor(measured.belief, prior.belief))
                body = anchor(real[nxt], self.model.decode(prior))
                obs, history_actions, valid = self.advance_history(
                    obs, history_actions, valid, body, anchor(actual_source[t:t + 1], source), command,
                    next_source_phase=real[nxt, 64:66] if self.spec.family == "legacy" else None)
        segments, offset = [], 0
        for w in windows:
            segments.extend((offset + a, offset + b) for a, b in w.segments)
            offset += len(w.sequence["commands"])
        begin, end = torch.tensor(segments, device=self.device, dtype=torch.long).T
        motion = window_motion(torch.stack(motions, 1), begin[None], end[None]).flatten()
        if recovery != 'none':
            if len(motions) != 40 or recovery not in ('speed', 'speed_pitch'):
                raise ValueError('phase-matched recovery requires 40 continuous ticks')
            vx = torch.stack(motions)[:, 0, 0] / self.model.config.ctrl_dt
            extra = [vx[:7].mean(), vx[33:].mean()]
            if pitches:
                beta = torch.cat(pitches)
                extra.extend((beta[:7].mean(), beta[7:].mean()))
            motion = torch.cat((motion, torch.stack(extra)))
        return motion

    def run(
        self,
        start: RolloutStart,
        actor: nn.Module | None,
        *,
        window_steps: int,
        horizon_windows: int,
        update_reference_commands: bool = True,
        stochastic_policy: bool = False,
        adaptation_context: torch.Tensor | None = None,
        velocity_commands: torch.Tensor | None = None,
        terminal_query: bool = False,
    ) -> RolloutResult | PlannerRolloutResult:
        """Replan every tick; an optional actor supplies window-held reference offsets."""
        if terminal_query and actor is not None:
            raise ValueError("terminal Planner queries require nominal control without a residual actor")
        for name, value in (("window_steps", window_steps), ("horizon_windows", horizon_windows)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        observations, history_actions, valid = start.observation_history, start.action_history, start.history_valid_mask
        self._validate_history(observations, history_actions, valid)
        self._validate_context(observations.shape[0], start.errors, start.command, start.previous_residual)
        steps = int(window_steps * horizon_windows)
        if velocity_commands is not None:
            if update_reference_commands or velocity_commands.shape != (observations.shape[0], steps, 3):
                raise ValueError("explicit velocity commands require [batch,steps,3] and no geometric feedback")
            if velocity_commands.device != start.command.device or velocity_commands.dtype != start.command.dtype or not bool(torch.isfinite(velocity_commands).all()):
                raise ValueError("explicit velocity commands must be finite and match the policy")
        latent, errors, command = start.latent, start.errors, start.command
        path = start.path_state
        if path is None:
            raise ValueError("imagined control requires an explicit reference path state")
        errors = path.errors()
        all_errors, deltas, actions, source_actions = [errors], [], [], []
        residuals, risks, commands, target_speeds = [], [], [], []
        body_deltas = []
        held_residual: torch.Tensor | None = None
        previous_residual = start.previous_residual
        decision_contexts = []
        terminal_action = None
        with _frozen_model(self.model):
            for step in range(steps):
                # Step zero already contains the current real observation.
                # At future ticks, decode the just-advanced prior and pair it
                # with the preceding clipped SOURCE command, never ENV action.
                if step:
                    observations, history_actions, valid = self.advance_history(
                        observations, history_actions, valid, self.model.decode(latent), source_actions[-1], command)
                    command = self._advance_command(command)
                    if update_reference_commands:
                        command = path.command(command)
                if velocity_commands is not None:
                    command = torch.cat((velocity_commands[:, step], command[:, 3:]), -1)
                if actor is not None and step % window_steps == 0:
                    preview = path.preview()
                    inputs = (latent.feature(), errors, command, preview, previous_residual)
                    decision_contexts.append(actor.context(*inputs))
                    if adaptation_context is None:
                        policy_inputs = tuple(value.detach() for value in inputs)
                        held_residual = actor.sample(*policy_inputs) if stochastic_policy else actor(*policy_inputs)
                    elif stochastic_policy:
                        held_residual = actor.sample(*inputs, adaptation_context=adaptation_context)
                    else:
                        held_residual = actor(*inputs, adaptation_context=adaptation_context)
                    residuals.append(held_residual)
                    previous_residual = held_residual
                source_action, action, motion, next_latent = self._imagine_step(
                    latent, observations, history_actions, valid, command, held_residual)
                body_deltas.append(motion)
                if actor is not None:
                    risks.append(self.model.risk(latent, action).sigmoid())
                    _, _, target = path.reference.sample(path.progress[:, None])
                    target_speeds.append(target[:, 0])
                    following = path.advance(motion)
                    next_errors = following.errors()
                    forward = errors[:, 1].cos() * motion[:, 0] - errors[:, 1].sin() * motion[:, 1]
                    delta = torch.stack((forward,
                                         next_errors[:, 0] - errors[:, 0],
                                         wrap_to_pi(next_errors[:, 1] - errors[:, 1])), -1)
                    path, errors = following, next_errors
                    all_errors.append(errors)
                    deltas.append(delta)
                latent = next_latent
                actions.append(action)
                source_actions.append(source_action)
                commands.append(command)
            if terminal_query:
                # A read-only terminal query must not change any of the H decisions.
                for motion in body_deltas:
                    path = path.advance(motion)
                observations, history_actions, valid = self.advance_history(
                    observations, history_actions, valid, self.model.decode(latent), source_actions[-1], command)
                _, velocity = path.reference.local_segment(path.progress, 1, self.profile.ctrl_dt)
                terminal_command = torch.cat((velocity[:, 0], self._advance_command(command)[:, 3:]), -1)
                _, terminal_action = self.policy_step(observations, history_actions, valid, terminal_command)
        if actor is None:
            return PlannerRolloutResult(
                actions=torch.stack(actions, 1), source_actions=torch.stack(source_actions, 1),
                commands=torch.stack(commands, 1), final_latent=latent,
                body_delta=torch.stack(body_deltas, 1),
                terminal_path=path if terminal_query else None, terminal_action=terminal_action,
            )
        final_command = self._advance_command(command)
        if update_reference_commands:
            final_command = path.command(final_command)
        decision_contexts.append(actor.context(latent.feature(), errors, final_command,
                                               path.preview(), previous_residual))
        return RolloutResult(
            errors=torch.stack(all_errors, dim=1), path_delta=torch.stack(deltas, dim=1),
            actions=torch.stack(actions, dim=1), source_actions=torch.stack(source_actions, dim=1),
            residuals=torch.stack(residuals, dim=1), risk=torch.stack(risks, dim=1),
            commands=torch.stack(commands, dim=1), final_latent=latent,
            target_speed=torch.stack(target_speeds, dim=1),
            body_delta=torch.stack(body_deltas, dim=1),
            decision_contexts=torch.stack(decision_contexts, dim=1),
        )
