"""Open-loop command, closed-loop Planner–Tracker response at a shared origin."""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext

import torch

from unilab.algos.torch.distill.fada.legacy_deployment import LegacyFADAPlaybackProfile

from ..geometry import wrap_to_pi
from ..path_following.latent_rollout import PlannerTrackerRollout, _frozen_model
from .motion import motion_prefix
from .planner_film import apply_film

_TICKS = 40
_GROUND_TICKS = (10, 20, 40)
_GROUND_TOLERANCE = (.01, .01, .02)


def _legacy_phases(
    profile: LegacyFADAPlaybackProfile, initial: torch.Tensor, commands: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return decision and post-tick phase; a command refresh may separate them."""
    step = math.tau * profile.gait_frequency * profile.ctrl_dt
    if profile.gait_clock_mode == "continuous":
        time = torch.arange(commands.shape[1] + 1, device=initial.device, dtype=initial.dtype)
        phases = (initial[:, None] + time[:, None] * step).remainder_(math.tau)
        phases[:, 0] = initial
        return phases[:, :-1], phases[:, 1:]

    clock = profile.source_profile["environment_config"].get("command_gated_phase_contact", {})
    startup = initial.new_tensor(clock.get("startup_phase", (0., math.pi)))
    stand = initial.new_tensor(clock.get("stand_phase", (math.pi, math.pi)))
    decisions, following = [], []
    phase, previous_active = initial, None
    for active in (commands != 0.).any(-1, keepdim=True).unbind(1):
        if previous_active is not None:
            phase = torch.where(active, torch.where(previous_active, phase, startup), stand)
        decisions.append(phase)
        phase = torch.where(active, (phase + step).remainder(math.tau), stand)
        following.append(phase)
        previous_active = active
    return torch.stack(decisions, 1), torch.stack(following, 1)


def predict_branch(
    rollout: PlannerTrackerRollout,
    batch: Mapping[str, torch.Tensor],
    commands: torch.Tensor,
    weights: torch.Tensor | None,
    layers: torch.Tensor | None,
    *,
    seed: int,
    train_wm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-tick local motion, post-tick legacy body, and applied ENV actions.

    Only prehistory and the branch's exogenous commands enter the rollout. The
    source policy is frozen in both modes; externally supplied FiLM weights
    remain differentiable, including when WM weights are frozen.
    """
    observations = batch["obs"]
    profile = rollout.profile
    if not isinstance(profile, LegacyFADAPlaybackProfile) or commands.shape != (observations.shape[0], _TICKS, 3):
        raise ValueError("paired response requires a legacy rollout and commands [B,40,3]")
    commands = commands.detach()
    decision_phase, post_phase = _legacy_phases(profile, observations[:, -1, 64:66].detach(), commands)
    generator = torch.Generator(device=rollout.device).manual_seed(seed)
    if weights is not None:
        if layers is None:
            raise ValueError("FiLM weights require one layer index per branch row")
        film = apply_film(rollout.policy, commands, weights, layers)
    else:
        film = nullcontext()
    # The non-training command route also serves LoRA callers, so it does not
    # freeze the Planner by default. This branch only optimizes external FiLM.
    policy_mode = nullcontext() if train_wm else _frozen_model(rollout.policy)
    with policy_mode, film:
        result = rollout.run_command_window(
            observations, batch["source"], batch["valid"], commands,
            ego_motion=batch["ego"].detach(), ego_valid=batch["ego_valid"].detach(),
            ego_age_s=batch["ego_age"].detach(), generator=generator,
            source_phases=decision_phase, _train_wm=train_wm, capture_decoded=True,
        )
    decoded = result.decoded_observations
    assert decoded is not None
    body = torch.cat((decoded[..., :64], post_phase), dim=-1)
    return result.body_delta, body, result.actions


def _alt_minus_base(value: torch.Tensor) -> torch.Tensor:
    base, alt = value.unbind(1)
    return alt - base


def paired_response_loss(
    rollout: PlannerTrackerRollout, batch: Mapping[str, torch.Tensor], *, seed: int,
) -> dict[str, torch.Tensor]:
    """Regress the alt-minus-base response, with common WM random draws.

    Ground, body and action are mean squared residuals in tolerance-normalized
    SE(2), WM-weighted physical observation, and WM-normalized ENV action
    units, respectively. Ground is primary; body and action each get weight
    0.1 as auxiliary constraints on the feedback loop.
    """
    command_base, command_alt = batch["commands"].unbind(1)
    motion_base, body_base, action_base = predict_branch(
        rollout, batch, command_base, None, None, seed=seed, train_wm=True,
    )
    motion_alt, body_alt, action_alt = predict_branch(
        rollout, batch, command_alt, batch["weights"].detach(), batch["layer"], seed=seed, train_wm=True,
    )
    pose_base = motion_prefix(motion_base)[:, _GROUND_TICKS, :]
    pose_alt = motion_prefix(motion_alt)[:, _GROUND_TICKS, :]
    target_poses = motion_prefix(batch["delta"].detach())[:, :, _GROUND_TICKS, :]
    pose_error = (pose_alt - pose_base) - _alt_minus_base(target_poses)
    pose_error = torch.cat((pose_error[..., :2], wrap_to_pi(pose_error[..., 2:])), dim=-1)
    ground = (pose_error / pose_error.new_tensor(_GROUND_TOLERANCE)).square().mean()

    target_body = _alt_minus_base(batch["body"][..., :64].detach())
    body_error = (body_alt[..., :64] - body_base[..., :64]) - target_body
    body = (body_error * rollout.model.proprio_loss_weight[:64]).square().mean()

    target_action = _alt_minus_base(batch["actions"].detach())
    action = rollout.model.normalize_action((action_alt - action_base) - target_action).square().mean()
    return {"loss": ground + .1 * (body + action), "ground": ground, "body": body, "action": action}
