"""Physical identification and local trajectory losses for dual online LoRA."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.latent_rollout import CommandRolloutStart, PlannerTrackerRollout, _frozen_model
from unilab.algos.torch.sttt.world_model.action_supervision import _rolling_history_action_loss
from unilab.algos.torch.sttt.world_model.losses import _categorical_kl, _masked_mean
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel
from unilab.algos.torch.sttt.world_model.motion import motion_prefix, window_motion
from unilab.algos.torch.sttt.world_model.types import LatentState, RolloutStart

if TYPE_CHECKING:
    from unilab.algos.torch.sttt.path_following.collection import CommandWindow
    from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater


def predicted_poses(origin: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
    local = motion_prefix(motion)
    c, s = origin[:, 2:3].cos(), origin[:, 2:3].sin()
    return torch.stack((origin[:, :1] + c * local[..., 0] - s * local[..., 1],
                        origin[:, 1:2] + s * local[..., 0] + c * local[..., 1],
                        origin[:, 2:3] + local[..., 2]), -1)


def _squared_tracking_errors(origin: torch.Tensor, motion: torch.Tensor, reference_poses: torch.Tensor,
                             position_tolerance_m: float, heading_tolerance_rad: float) -> torch.Tensor:
    predicted = predicted_poses(origin.detach(), motion)[:, 1:]
    target = reference_poses[:, 1:].detach()
    position = (predicted[..., :2] - target[..., :2]) / position_tolerance_m
    heading = wrap_to_pi(predicted[..., 2] - target[..., 2]) / heading_tolerance_rad
    return torch.cat((position, heading.unsqueeze(-1)), -1).square()


def planner_trajectory_loss(origin: torch.Tensor, motion: torch.Tensor, reference_poses: torch.Tensor,
                            *, position_tolerance_m: float, heading_tolerance_rad: float) -> torch.Tensor:
    return _squared_tracking_errors(origin, motion, reference_poses, position_tolerance_m, heading_tolerance_rad).mean()


def planner_control_loss(origin: torch.Tensor, motion: torch.Tensor, target: torch.Tensor,
                         terminal_value: torch.Tensor, *, gamma: float, position_tolerance_m: float,
                         heading_tolerance_rad: float) -> torch.Tensor:
    """Discount both the measured-reference tracking stages and the critic's continuation cost."""
    stage = _squared_tracking_errors(origin, motion, target, position_tolerance_m, heading_tolerance_rad).mean(-1)
    horizon = motion.shape[1]
    weights = gamma ** torch.arange(horizon, dtype=motion.dtype, device=motion.device)
    return (stage * weights).mean() + (gamma ** horizon / horizon) * terminal_value.mean()


def planner_parameter_change(parameters: Sequence[torch.Tensor],
                             baseline: Sequence[torch.Tensor]) -> torch.Tensor:
    """Mean squared distance from a fixed adaptation-start parameter anchor."""
    if not parameters or len(parameters) != len(baseline):
        raise ValueError("Planner parameter penalty requires a matching nonempty anchor")
    return sum((parameter - reference).square().sum()
               for parameter, reference in zip(parameters, baseline)) / sum(parameter.numel() for parameter in parameters)


def identification_loss(model: LatentWorldModel, initial: LatentState,
                        batch: Mapping[str, torch.Tensor], *, xy_tolerance_m: float,
                        yaw_tolerance_rad: float, generator: torch.Generator | None = None,
                        supervise_step_motion: bool = False,
                        motion_velocity_tolerance: float = .05, expose_step_residual: bool = False,
                        motion_yaw_rate_tolerance: float = .1, detach_motion_latent: bool = False,
                        expose_prior_logits: bool = False) -> dict[str, torch.Tensor]:
    """Replay actual ENV actions; never train WM against Planner goals or predictions."""
    latent = initial.detach()
    motions, bodies = [], []
    prior_logits = [] if expose_prior_logits else None
    for action in batch["actions"].detach().unbind(1):
        motions.append(model.motion(latent.detach() if detach_motion_latent else latent, action))
        latent, logits = model.prior(latent, action, generator=generator)
        bodies.append(model.decode(latent))
        if prior_logits is not None:
            prior_logits.append(logits)
    prediction = torch.stack(bodies, 1)
    valid = ~batch["terminal"].bool() & ~batch["is_first"][:, 1:].bool()
    body_error = ((prediction - batch["observations"][:, 1:].detach()) * model.get_buffer("proprio_loss_weight")).square().mean(-1)
    body_loss = torch.where(valid, body_error, 0.).sum() / valid.sum().clamp_min(1)
    motion = torch.stack(motions, 1)
    start, end = batch["window_start"].long(), batch["window_end"].long()
    displacement = window_motion(motion, start, end)
    prefix_yaw = torch.cat((motion.new_zeros(motion.shape[0], 1), motion[..., 2].cumsum(1)), 1)
    turn = prefix_yaw.gather(1, end) - prefix_yaw.gather(1, start)
    displacement = torch.cat((displacement[..., :2], turn.unsqueeze(-1)), -1)
    invalid_prefix = torch.cat((start.new_zeros(start.shape[0], 1), (~valid).long().cumsum(1)), 1)
    mask = batch["window_valid"].bool() & (invalid_prefix.gather(1, start) == invalid_prefix.gather(1, end))
    target = torch.where(mask.unsqueeze(-1), batch["window_delta"].detach(), 0.)
    scale = motion.new_tensor((xy_tolerance_m, xy_tolerance_m, yaw_tolerance_rad))
    error = ((displacement - target) / scale).square().mean(-1)
    motion_loss = torch.where(mask, error, 0.).sum() / mask.sum().clamp_min(1)
    result = {"loss": body_loss + motion_loss, "body_loss": body_loss, "motion_loss": motion_loss,
              "body_prediction": prediction, "body_target": batch["observations"][:, 1:].detach(),
              "body_valid": valid, "motion_prediction": displacement, "motion_target": target,
              "motion_valid": mask}
    if prior_logits is not None:
        result["prior_logits"] = torch.stack(prior_logits, 1)
    if supervise_step_motion:
        if not all(math.isfinite(x) and x > 0 for x in (motion_velocity_tolerance, motion_yaw_rate_tolerance)):
            raise ValueError("step motion supervision requires positive finite velocity tolerances")
        step_valid = batch["motion_valid"].bool() & ((~valid).long().cumsum(1) == 0)
        step_scale = motion.new_tensor((motion_velocity_tolerance, motion_velocity_tolerance,
                                        motion_yaw_rate_tolerance)) * model.config.ctrl_dt
        difference = torch.where(step_valid.unsqueeze(-1), motion - batch["path_delta"].detach(), 0.)
        count = step_valid.sum()
        step_loss = (difference / step_scale).square().mean(-1).sum() / count.clamp_min(1)
        result.update(loss=result["loss"] + step_loss, step_motion_loss=step_loss, step_motion_count=count)
        if expose_step_residual:
            result.update(step_residual=difference / step_scale, step_valid=step_valid)
    return result


def paired_first_velocity_residual(
    model: LatentWorldModel, initial: LatentState, action_a: torch.Tensor, action_b: torch.Tensor,
    measured_difference: torch.Tensor, velocity_channels: slice, *, generator: torch.Generator,
) -> torch.Tensor:
    """Offline matched fork, B minus A, after exactly one recorded ENV action."""
    with _frozen_model(model.proprio_decoder):
        z = initial.detach()
        a, _ = model.prior(z, action_a.detach(), generator=generator.clone_state())
        b, _ = model.prior(z, action_b.detach(), generator=generator)
        predicted = model.decode(b)[:, velocity_channels] - model.decode(a)[:, velocity_channels]
    if predicted.shape != measured_difference.shape or predicted.shape[-1] != 29:
        raise ValueError("expected 29 joint-velocity differences per matched start")
    return predicted - measured_difference.detach()


def paired_step_motion_loss(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """For time-aligned branches, replace the two forward losses with their contrast.

    On ticks without a counterpart, keep ordinary factual supervision. Each axis
    retains its original 1/3 weight; x is each tick's body-frame forward increment.
    """
    ra, rb = a["step_residual"], b["step_residual"]
    if ra.shape != rb.shape:
        raise ValueError("paired motion supervision requires aligned ticks")
    both = a["step_valid"] & b["step_valid"]
    dx2 = (rb[..., 0] - ra[..., 0]).square()
    def arm(r, valid):
        x2 = torch.where(both, dx2, r[..., 0].square())
        return (x2 + r[..., 1:].square().sum(-1)).sum() / (3 * valid.sum().clamp_min(1))
    return .5 * (arm(ra, a["step_valid"]) + arm(rb, b["step_valid"]))


def rolling_command_action_loss(rollout: PlannerTrackerRollout, start: CommandRolloutStart,
                               batch: Mapping[str, torch.Tensor],
                               losses: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Both branches use the installed execution Planner and Tracker, never logged ENV actions as targets."""
    reached = (losses["body_valid"][:, :-1] & ~batch["terminal"][:, :-1].bool()
               & ~batch["is_first"][:, 1:-1].bool())
    return _rolling_history_action_loss(
        rollout, losses["body_prediction"], batch,
        start_history=lambda: (start.observation_history, start.action_history, start.history_valid_mask),
        frame_valid=reached, decision_mask=(~reached).long().cumsum(1) == 0)


def action_consistency_loss(rollout: PlannerTrackerRollout, start: RolloutStart,
                            batch: Mapping[str, torch.Tensor],
                            losses: Mapping[str, torch.Tensor], *, recorded_clock: bool = False) -> dict[str, torch.Tensor]:
    """Compare ENV actions with just the newest proprioception exchanged.

    The last predicted observation has no recorded next command. Predictions
    past an episode boundary also lack a corresponding prior from this start.
    """
    prediction = losses["body_prediction"]
    boundary = batch["terminal"][:, :-1].bool() | batch["is_first"][:, 1:-1].bool()
    eligible = losses["body_valid"][:, :-1] & (boundary.long().cumsum(1) == 0)
    row, step = eligible.nonzero(as_tuple=True)
    count = prediction.new_tensor(row.numel(), dtype=torch.long)
    if row.numel() == 0:
        return {"action_loss": prediction[:, :0].sum(), "action_count": count}

    def next_histories(history: torch.Tensor, measured: torch.Tensor) -> torch.Tensor:
        # Sliding windows at t+1, excluding the initial window at t=0.
        ledger = torch.cat((history.detach(), measured.detach()), 1)
        windows = ledger.unfold(1, history.shape[1], 1).movedim(-1, 2)
        return windows[row, step + 1]

    real = next_histories(start.observation_history, batch["observations"][:, 1:-1])
    source_actions = next_histories(start.action_history, batch["source_actions"][:, :-1])
    valid = next_histories(start.history_valid_mask, torch.ones_like(eligible))
    command = batch["commands"].detach()
    next_command = command[row, step + 1]
    predicted_body = prediction[row, step]
    if recorded_clock and rollout.spec.family == "legacy":
        # The execution clock is an external input, including command-fixed restarts.
        predicted_body = torch.cat((predicted_body[:, :64], real[:, -1, 64:66]), dim=-1)
    elif rollout.spec.family == "legacy":
        predicted_body = rollout.with_source_phase(
            batch["observations"].detach()[row, step], predicted_body, command[row, step])
        # Both decisions use the identical external clock, not decoder phase.
        real[:, -1, 64:66] = predicted_body[:, 64:66].detach()
    imagined = torch.cat((real[:, :-1], predicted_body[:, None]), 1)
    with _frozen_model(rollout.policy):
        with torch.no_grad():
            _, target = rollout.policy_step(real, source_actions, valid, next_command)
        _, action = rollout.policy_step(imagined, source_actions, valid, next_command)
    return {"action_loss": (action - target).square().mean(), "action_count": count}


@torch.no_grad()
def _measured_posterior_logits(model: LatentWorldModel, initial: LatentState,
                               window: CommandWindow, batch: Mapping[str, torch.Tensor],
                               valid: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    observations = batch["observations"]
    ego = {
        name: torch.as_tensor(window.sequence[name], device=observations.device,
                              dtype=None if name == "ego_valid" else observations.dtype)[None]
        for name in ("ego_motion", "ego_valid", "ego_age_s")
    }
    latent = initial.detach()
    logits = []
    for t, action in enumerate(batch["actions"].unbind(1)):
        # The origin is already filtered. Action t leads to body and ego frame t+1.
        latent, _, posterior = model.posterior(
            latent, action, observations[:, t + 1], is_first=~valid[:, t], generator=generator,
            **{name: value[:, t + 1] for name, value in ego.items()},
        )
        logits.append(posterior)
    return torch.stack(logits, 1)


def single_track_wm_loss(u: CommandLoRAUpdater, w: CommandWindow, arm: str,
                         seed: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Offline factual H=10 identification with the recorded execution policy already installed.

    Joint lets motion losses train the prior; split/post stop motion gradients at the head's
    latent input only. Post adds offline overshoot at weight 1.0 and 1.0 free
    nat per transition (sum across categorical groups, mean across valid ticks).
    """
    if arm not in ("joint", "split", "post"):
        raise ValueError(f"unknown single-track WM arm: {arm!r}")
    rollout, cfg = u.rollout, u.config
    batch = u._identification_batch(w)
    if arm == "post" and batch["actions"].shape[1] != 10:
        raise ValueError("single-track posterior supervision requires ten executed actions")
    history, ego = u._history(w)
    generator = u._generator(seed)
    start = rollout.encode_command_start(*history, batch["commands"][:, 0], **ego, generator=generator)
    # Reuse the random draws by tick without altering the open-loop draws across arms.
    teacher_generator = generator.clone_state() if arm == "post" else None
    losses = identification_loss(
        rollout.model, start.latent, batch, xy_tolerance_m=cfg.motion_xy_tolerance_m,
        yaw_tolerance_rad=cfg.motion_yaw_tolerance_rad, generator=generator,
        supervise_step_motion=True, detach_motion_latent=arm != "joint",
        expose_prior_logits=arm == "post",
    )
    action = rolling_command_action_loss(rollout, start, batch, losses)["action_loss"]
    # The configured 10-tick window tolerance is H times the step tolerance;
    # apply beta after normalizing, without dividing by H a second time.
    window_weight = 1. if arm == "joint" else .1
    total = (losses["body_loss"] + losses["step_motion_loss"]
             + window_weight * losses["motion_loss"] + cfg.action_weight * action)
    if teacher_generator is not None:
        valid = losses["body_valid"]  # Same end-frame reset and terminal mask as offline overshoot.
        teacher = _measured_posterior_logits(rollout.model, start.latent, w, batch, valid, teacher_generator)
        kl = _categorical_kl(teacher, losses["prior_logits"], rollout.model.config.unimix)
        overshoot = _masked_mean(kl.clamp_min(1.), valid)
        total = total + overshoot
    else:
        overshoot = total.new_zeros(())
    return total, {
        "body_loss": losses["body_loss"], "motion_loss": losses["motion_loss"],
        "step_motion_loss": losses["step_motion_loss"], "action_loss": action, "overshoot_loss": overshoot,
    }
