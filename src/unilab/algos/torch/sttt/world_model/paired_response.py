"""Open-loop command, closed-loop Planner–Tracker response at a shared origin."""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext

import torch

from unilab.algos.torch.distill.fada.legacy_deployment import LegacyFADAPlaybackProfile

from ..geometry import wrap_to_pi
from ..path_following.latent_rollout import CommandRolloutStart, PlannerTrackerRollout, _frozen_model
from .motion import motion_prefix
from .paired_edits import apply_edits

_TICKS = 40
_GROUND_TICKS = (10, 20, 40)
_GROUND_TOLERANCE = tuple(
    tuple(scale * horizon / _TICKS for scale in (.01, .01, .02)) for horizon in _GROUND_TICKS
)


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
    edits: torch.Tensor | None,
    *,
    seed: int | torch.Generator,
    train_wm: bool,
    start: CommandRolloutStart | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-tick local motion, post-tick legacy body, and applied ENV actions.

    Only prehistory and the branch's exogenous commands enter the rollout. The
    source policy is frozen in both modes; externally supplied edits remain
    differentiable, including when WM weights are frozen. A prepared start
    accepts the private RNG stream positioned after posterior sampling.
    """
    observations = batch["obs"]
    profile = rollout.profile
    if not isinstance(profile, LegacyFADAPlaybackProfile) or commands.shape != (observations.shape[0], _TICKS, 3):
        raise ValueError("paired response requires a legacy rollout and commands [B,40,3]")
    commands = commands.detach()
    decision_phase, post_phase = _legacy_phases(profile, observations[:, -1, 64:66].detach(), commands)
    generator = seed if isinstance(seed, torch.Generator) else torch.Generator(device=rollout.device).manual_seed(seed)
    edit_mode = nullcontext() if edits is None else apply_edits(rollout.policy, commands, edits)
    # The general inference route leaves Planner weights trainable for online adaptation.
    policy_mode = nullcontext() if train_wm else _frozen_model(rollout.policy)
    with policy_mode, edit_mode:
        result = rollout.run_command_window(
            observations, batch["source"], batch["valid"], commands,
            ego_motion=batch["ego"].detach(), ego_valid=batch["ego_valid"].detach(),
            ego_age_s=batch["ego_age"].detach(), generator=generator,
            source_phases=decision_phase, _train_wm=train_wm, capture_decoded=True, start=start,
        )
    decoded = result.decoded_observations
    assert decoded is not None
    body = torch.cat((decoded[..., :64], post_phase), dim=-1)
    return result.body_delta, body, result.actions


def paired_predictions(
    rollout: PlannerTrackerRollout, batch: Mapping[str, torch.Tensor], *,
    seed: int, draws: int, train_wm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean poses [B,2,3,3] at 10/20/40 ticks, bodies and ENV actions [B,2,40,D].

    Filter the shared physical history once. Each arm then starts from the same
    posterior graph, with its own edits and feedback. Cloning the stream for
    the first arm leaves the second to advance it exactly once per draw.
    """
    if draws < 1:
        raise ValueError("paired predictions require at least one draw")
    generator = torch.Generator(device=rollout.device).manual_seed(seed)
    commands = batch["commands"].unbind(1)
    edits = batch["edits"].detach().unbind(1)
    start = rollout.encode_command_start(
        batch["obs"], batch["source"], batch["valid"], commands[0][:, 0],
        ego_motion=batch["ego"].detach(), ego_valid=batch["ego_valid"].detach(),
        ego_age_s=batch["ego_age"].detach(), generator=generator, _train_wm=train_wm,
    )
    for draw in range(draws):
        branches = [
            predict_branch(rollout, batch, command, edit, seed=stream, train_wm=train_wm, start=start)
            for command, edit, stream in zip(commands, edits, (generator.clone_state(), generator), strict=True)
        ]
        # Compose within a draw: averaging local displacements before rotating
        # into the common start frame would change the predicted response.
        motion, body, action = (torch.stack(pair, 1) for pair in zip(*branches, strict=True))
        pose = motion_prefix(motion)[:, :, _GROUND_TICKS, :]
        if draw == 0:
            poses, bodies, actions = pose, body, action
        else:
            poses = poses + pose
            bodies = bodies + body
            actions = actions + action
    if draws == 1:
        return poses, bodies, actions
    return poses / draws, bodies / draws, actions / draws


def _alt_minus_base(value: torch.Tensor) -> torch.Tensor:
    base, alt = value.unbind(1)
    return alt - base


def paired_response_loss(
    rollout: PlannerTrackerRollout, batch: Mapping[str, torch.Tensor], *, seed: int, draws: int = 2,
) -> dict[str, torch.Tensor]:
    """Regress the alt-minus-base response, with common WM random draws.

    Ground, body and action are mean squared residuals in tolerance-normalized
    SE(2), WM-weighted physical observation, and WM-normalized ENV action
    units, respectively. Ground is primary; body and action each get weight
    0.1 as auxiliary constraints on the feedback loop.
    """
    poses, bodies, actions = paired_predictions(rollout, batch, seed=seed, draws=draws, train_wm=True)
    target_poses = motion_prefix(batch["delta"].detach())[:, :, _GROUND_TICKS, :]
    pose_error = _alt_minus_base(poses) - _alt_minus_base(target_poses)
    pose_error = torch.cat((pose_error[..., :2], wrap_to_pi(pose_error[..., 2:])), dim=-1)
    ground = (pose_error / pose_error.new_tensor(_GROUND_TOLERANCE)).square().mean()

    target_body = _alt_minus_base(batch["body"][..., :64].detach())
    body_error = _alt_minus_base(bodies[..., :64]) - target_body
    body = (body_error * rollout.model.proprio_loss_weight[:64]).square().mean()

    target_action = _alt_minus_base(batch["actions"].detach())
    action = rollout.model.normalize_action(_alt_minus_base(actions) - target_action).square().mean()
    return {"loss": ground + .1 * (body + action), "ground": ground, "body": body, "action": action}
