"""Teacher-filtered reconstruction and real-action, open-prior trajectory losses."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from .model import LatentWorldModel
from .motion import motion_prefix, window_motion
from .reference import categorical_probs
from .types import LatentState

if TYPE_CHECKING:
    from ..path_following.latent_rollout import PlannerTrackerRollout
    from .pretraining_data import PretrainingBatch


PREDICTION_STATISTICS = (
    "window_xy_squared_error_sum", "window_xy_count", "window_yaw_squared_error_sum",
    "window_yaw_error_sum", "motion_yaw_rate_error_sum", "motion_yaw_rate_squared_error_sum", "motion_count",
    "joint_position_squared_error_sum", "joint_velocity_squared_error_sum",
    "gyro_squared_error_sum", "gravity_squared_error_sum", "proprio_count",
    "risk_positive_count", "risk_label_count", "risk_low_count", "risk_missed_count",
)

ACTION_STATISTICS = (
    *(f"{prefix}_{field}" for prefix in ("action", "action_early", "action_late")
      for field in ("squared_error_sum", "count")),
    *("first10_" + key for key in PREDICTION_STATISTICS if not key.startswith("risk_")),
)


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def _categorical_kl(target: torch.Tensor, prediction: torch.Tensor, unimix: float) -> torch.Tensor:
    target_prob = categorical_probs(target, unimix)
    prediction_prob = categorical_probs(prediction, unimix)
    tiny = torch.finfo(target_prob.dtype).tiny
    return (target_prob * (target_prob.clamp_min(tiny).log() - prediction_prob.clamp_min(tiny).log())).sum((-1, -2))


def _motion_error(prediction: torch.Tensor, target: torch.Tensor,
                  tolerance: torch.Tensor) -> torch.Tensor:
    # Continuous increments retain their winding; units are normalized, not wrapped.
    return ((prediction - target.detach()) / tolerance).square().mean(-1)


@torch.no_grad()
def _first10_endpoint(prediction, target, motion_valid, window_target, endpoint):
    """Displacement at exactly +10, not the average over all window endpoints."""
    if prediction.shape[1] < 10:
        zero = prediction.new_zeros(())
        return {"first10_window_xy_count": endpoint.new_zeros((), dtype=torch.long),
                "first10_window_xy_squared_error_sum": zero, "first10_window_yaw_squared_error_sum": zero,
                "first10_window_yaw_error_sum": zero}
    dense = motion_valid[:, :10].all(1)
    valid = dense | endpoint.any(1)
    # Dense yaw preserves winding. If any tick is missing, only an explicit
    # valid [0,10] measured window can supply the displacement label.
    measured = torch.where(dense[:, None], motion_prefix(target[:, :10])[:, -1],
                           torch.where(endpoint[..., None], window_target, 0.).sum(1))
    error = torch.where(valid[:, None], motion_prefix(prediction[:, :10])[:, -1] - measured, 0.)
    return {"first10_window_xy_count": valid.sum(), "first10_window_xy_squared_error_sum": error[:, :2].square().sum(),
            "first10_window_yaw_squared_error_sum": error[:, 2].square().sum(),
            "first10_window_yaw_error_sum": error[:, 2].sum()}


def world_model_loss(
    model: LatentWorldModel, batch: Mapping[str, torch.Tensor], *, free_nats: float = 1.,
    kl_scale: float = 1., reconstruction_scale: float = 1., motion_scale: float = 1.,
    risk_scale: float = 1., overshoot_scale: float = 1., kl_balance: float = .8,
    prior_reconstruction_scale: float = 1., window_scale: float = 1.,
    motion_velocity_tolerance: float = .05, motion_yaw_rate_tolerance: float = .1,
    window_xy_tolerance: float = .01, window_yaw_tolerance: float = .02,
    initial_state: LatentState | None = None,
    initial_previous_action: torch.Tensor | None = None,
    observation_mask: torch.Tensor | None = None,
    transition_mask: torch.Tensor | None = None,
    action_objective: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None,
    action_consistency_scale: float = 0.,
) -> dict[str, torch.Tensor]:
    """Fit logged ENV actions, with step-local motion and composed window targets."""
    weights = (free_nats, kl_scale, reconstruction_scale, motion_scale, risk_scale, overshoot_scale,
               prior_reconstruction_scale, window_scale, action_consistency_scale)
    if action_consistency_scale and action_objective is None:
        raise ValueError("positive action_consistency_scale requires a frozen policy rollout")
    if any(not math.isfinite(value) or value < 0 for value in weights) or not 0 <= kl_balance <= 1:
        raise ValueError("loss weights must be finite nonnegative and kl_balance in [0,1]")
    tolerances = (motion_velocity_tolerance, motion_yaw_rate_tolerance,
                  window_xy_tolerance, window_yaw_tolerance)
    if any(not math.isfinite(value) or value <= 0 for value in tolerances):
        raise ValueError("physical prediction tolerances must be positive and finite")
    observations, actions = batch["observations"], batch["actions"]
    if observations.ndim != 3 or actions.ndim != 3:
        raise ValueError("world-model loss requires batched sequences")
    size, steps = actions.shape[:2]
    if steps < 1 or observations.shape != (size, steps + 1, model.config.obs_dim) or actions.shape[-1] != model.config.action_dim:
        raise ValueError("actions must align with observation-to-next-observation transitions")
    first, terminal = batch["is_first"].bool(), batch["terminal"].bool()
    if first.shape != (size, steps + 1) or terminal.shape != (size, steps):
        raise ValueError("invalid reset/terminal masks")
    observation_mask = torch.ones_like(first) if observation_mask is None else observation_mask
    transition_mask = torch.ones_like(terminal) if transition_mask is None else transition_mask
    for name, value, shape in (
        ("observation_mask", observation_mask, (size, steps + 1)),
        ("transition_mask", transition_mask, (size, steps)),
    ):
        if value.shape != shape or value.dtype != torch.bool or value.device != actions.device:
            raise ValueError(f"{name} must be boolean {shape} on the sequence device")
    transition_valid = transition_mask & ~first[:, 1:] & ~terminal
    observation_valid = observation_mask & torch.cat((torch.ones_like(first[:, :1]), ~terminal | first[:, 1:]), 1)
    posterior_states: list[LatentState] = []
    priors, posteriors, reconstructions = [], [], []
    latent = model.initial(size, device=observations.device, dtype=observations.dtype) if initial_state is None else initial_state.detach()
    if initial_state is not None and initial_previous_action is None:
        raise ValueError("a warmed history requires its actual action preceding the origin")
    previous_action = actions.new_zeros(size, model.config.action_dim) if initial_previous_action is None else initial_previous_action
    if previous_action.shape != (size, model.config.action_dim):
        raise ValueError("origin previous action must be [batch,29]")
    for index in range(steps + 1):
        kwargs = {key: batch[key][:, index] for key in ("ego_motion", "ego_valid", "ego_age_s") if key in batch}
        reset = first[:, index] if index or initial_state is not None else torch.ones_like(first[:, 0])
        if index:
            reset = reset | terminal[:, index - 1]
        observation = torch.where(observation_mask[:, index, None], observations[:, index], 0.)
        latent, prior_logits, posterior_logits = model.posterior(
            latent, previous_action if index == 0 else actions[:, index - 1],
            observation, is_first=reset, **kwargs,
        )
        posterior_states.append(latent)
        priors.append(prior_logits)
        posteriors.append(posterior_logits)
        reconstructions.append(model.decode(latent))
    prior_logits = torch.stack(priors, 1)
    posterior_logits = torch.stack(posteriors, 1)
    reconstruction = _masked_mean(((torch.stack(reconstructions, 1) - observations.detach()) * model.proprio_loss_weight).square().mean(-1), observation_valid)
    dynamics_kl = _categorical_kl(posterior_logits.detach(), prior_logits, model.config.unimix)
    representation_kl = _categorical_kl(posterior_logits, prior_logits.detach(), model.config.unimix)
    kl = _masked_mean(kl_balance * dynamics_kl.clamp_min(free_nats) + (1 - kl_balance) * representation_kl.clamp_min(free_nats), observation_valid)

    latent = posterior_states[0]
    predicted_motion, predicted_risk, predicted_observations, open_logits = [], [], [], []
    for index in range(steps):
        # A reset starts a new independent segment, never a bridge through it.
        if index:
            reset = first[:, index] | terminal[:, index - 1]
            origin = posterior_states[index]
            latent = LatentState(torch.where(reset[:, None, None], origin.state, latent.state), torch.where(reset[:, None], origin.belief, latent.belief))
        motion = model.motion(latent, actions[:, index])
        predicted_motion.append(motion)
        predicted_risk.append(model.risk(latent, actions[:, index]))
        latent, logits = model.prior(latent, actions[:, index])
        open_logits.append(logits)
        predicted_observations.append(model.decode(latent))
    motion_prediction = torch.stack(predicted_motion, 1)
    open_observations = torch.stack(predicted_observations, 1)
    prior_error = (open_observations - observations[:, 1:].detach()) * model.proprio_loss_weight
    prior_reconstruction = _masked_mean(prior_error.square().mean(-1), transition_valid)
    overshoot = _masked_mean(_categorical_kl(posterior_logits[:, 1:].detach(), torch.stack(open_logits, 1), model.config.unimix).clamp_min(free_nats), transition_valid)
    motion_mask = batch["motion_valid"].bool() & transition_valid
    motion_target = torch.where(motion_mask[..., None], batch["path_delta"], 0.)
    duration = (batch["timestamps_ns"][:, 1:] - batch["timestamps_ns"][:, :-1]).to(actions.dtype) * 1e-9
    if bool((motion_mask & (duration <= 0)).any()):
        raise ValueError("valid motion transitions require advancing physical timestamps")
    if bool((motion_mask & ~torch.isclose(duration, duration.new_tensor(model.config.ctrl_dt), rtol=0., atol=1e-8)).any()):
        raise ValueError("motion timestamps differ from the world-model control period")
    duration = torch.where(motion_mask, duration, 1.)
    step_tolerance = duration[..., None] * actions.new_tensor(
        (motion_velocity_tolerance, motion_velocity_tolerance, motion_yaw_rate_tolerance))
    motion_loss = _masked_mean(_motion_error(motion_prediction, motion_target, step_tolerance), motion_mask)

    start, end = batch["window_start"].long(), batch["window_end"].long()
    if start.shape != end.shape or start.ndim != 2 or start.shape[0] != size:
        raise ValueError("window endpoints must be matched [batch,windows] indices")
    label_valid = batch["window_valid"].bool()
    bounds = (start >= 0) & (end > start) & (end <= steps)
    if bool((label_valid & ~bounds).any()):
        raise ValueError("valid window endpoints must lie inside the observation sequence")
    safe_start, safe_end = start.clamp(0, steps), end.clamp(0, steps)
    window_prediction = window_motion(motion_prediction, safe_start, safe_end)
    invalid_prefix = torch.cat((torch.zeros(size, 1, device=actions.device, dtype=torch.long), (~transition_valid).long().cumsum(1)), 1)
    crosses_reset = invalid_prefix.gather(1, safe_end) != invalid_prefix.gather(1, safe_start)
    window_mask = label_valid & bounds & ~crosses_reset
    window_target = torch.where(window_mask[..., None], batch["window_delta"], 0.)
    # Do not let a full predicted revolution disappear at the window boundary.
    predicted_yaw = F.pad(motion_prediction[..., 2].cumsum(1), (1, 0))
    predicted_turn = predicted_yaw.gather(1, safe_end) - predicted_yaw.gather(1, safe_start)
    target_yaw = F.pad(motion_target[..., 2].cumsum(1), (1, 0))
    target_turn = target_yaw.gather(1, safe_end) - target_yaw.gather(1, safe_start)
    missing_motion = F.pad((~motion_mask).long().cumsum(1), (1, 0))
    dense_window = missing_motion.gather(1, safe_end) == missing_motion.gather(1, safe_start)
    # Dense labels identify genuine turns beyond pi. Sparse short-window labels
    # retain their measured principal-angle target, never the prediction's winding.
    target_turn = torch.where(dense_window, target_turn, window_target[..., 2])
    continuous_prediction = torch.cat((window_prediction[..., :2], predicted_turn[..., None]), -1)
    continuous_target = torch.cat((window_target[..., :2], target_turn[..., None]), -1)
    window_tolerance = actions.new_tensor((window_xy_tolerance, window_xy_tolerance, window_yaw_tolerance))
    window_loss = _masked_mean(_motion_error(continuous_prediction, continuous_target, window_tolerance), window_mask)
    window_xy_error = (window_prediction[..., :2] - window_target[..., :2]).square().sum(-1)
    window_xy_sum = torch.where(window_mask, window_xy_error, 0.).sum()
    window_yaw_error = predicted_turn - target_turn
    yaw_rate_error = (motion_prediction[..., 2] - motion_target[..., 2]) / duration
    risk_target = batch["risk"].detach().to(observations)
    risk_mask = batch["risk_valid"].bool() & transition_mask
    risk_logits = torch.stack(predicted_risk, 1)
    risk_positive = risk_target[..., 0] > .5
    risk_low = risk_logits[..., 0] < 0.
    # Terminal transitions remain valid risk labels even without usable next proprio.
    risk_loss = _masked_mean(F.binary_cross_entropy_with_logits(risk_logits, torch.where(risk_mask[..., None], risk_target, 0.), reduction="none"), risk_mask)
    position = slice(3, 32) if model.config.obs_dim == 64 else slice(6, 35)
    velocity = slice(32, 61) if model.config.obs_dim == 64 else slice(35, 64)
    gravity = slice(61, 64) if model.config.obs_dim == 64 else slice(3, 6)
    physical_sums = {}
    for name, index, tolerance in (
        ("joint_position", position, .01), ("joint_velocity", velocity, 1.),
        ("gyro", slice(0, 3), .1), ("gravity", gravity, .05),
    ):
        errors = torch.where(transition_valid, (prior_error.detach()[..., index] * tolerance).square().mean(-1), 0.)
        physical_sums[name + "_squared_error_sum"] = errors.sum()
        if action_objective is not None:
            physical_sums["first10_" + name + "_squared_error_sum"] = errors[:, :10].sum()
    total = reconstruction_scale * reconstruction + kl_scale * kl + prior_reconstruction_scale * prior_reconstruction + overshoot_scale * overshoot + motion_scale * (motion_loss + window_scale * window_loss) + risk_scale * risk_loss
    if action_objective is not None:
        physical_sums.update(action_objective(open_observations))
        total = total + action_consistency_scale * physical_sums["action_loss"]
        first_rate = torch.where(motion_mask[:, :10], yaw_rate_error[:, :10].detach(), 0.)
        physical_sums.update(
            first10_proprio_count=transition_valid[:, :10].sum(), first10_motion_count=motion_mask[:, :10].sum(),
            first10_motion_yaw_rate_error_sum=first_rate.sum(), first10_motion_yaw_rate_squared_error_sum=first_rate.square().sum(),
            **_first10_endpoint(motion_prediction, motion_target, motion_mask, window_target,
                                window_mask & (start == 0) & (end == 10)),
        )
    return {
        "loss": total, "reconstruction_loss": reconstruction, "prior_reconstruction_loss": prior_reconstruction,
        "kl_loss": kl, "dynamics_kl": _masked_mean(dynamics_kl, observation_valid),
        "representation_kl": _masked_mean(representation_kl, observation_valid), "overshoot_loss": overshoot,
        "motion_loss": motion_loss, "window_loss": window_loss, "risk_loss": risk_loss,
        "window_xy_squared_error_sum": window_xy_sum, "window_xy_count": window_mask.sum(),
        "window_yaw_squared_error_sum": torch.where(window_mask, window_yaw_error.square(), 0.).sum(),
        "window_yaw_error_sum": torch.where(window_mask, window_yaw_error, 0.).sum(),
        "motion_yaw_rate_error_sum": torch.where(motion_mask, yaw_rate_error, 0.).sum(),
        "motion_yaw_rate_squared_error_sum": torch.where(motion_mask, yaw_rate_error.square(), 0.).sum(),
        "motion_count": motion_mask.sum(), "proprio_count": transition_valid.sum(), **physical_sums,
        "risk_positive_count": (risk_positive & risk_mask).sum(), "risk_label_count": risk_mask.sum(),
        "risk_low_count": (risk_low & risk_mask).sum(), "risk_missed_count": (risk_low & risk_positive & risk_mask).sum(),
    }


def pretraining_loss(model: LatentWorldModel, batch: PretrainingBatch, *, policy_rollout: PlannerTrackerRollout | None = None,
                     action_consistency_scale: float = 0., **loss_config: float) -> dict[str, torch.Tensor]:
    """Filter the past without gradients, then learn current/future observations."""
    observations = batch.sequence["observations"]
    with torch.no_grad():
        if batch.history_observations.shape[1] and bool(batch.history_valid_mask.any()):
            state = model.encode_history(
                batch.history_observations, batch.history_previous_actions, batch.history_valid_mask,
                ego_motion=batch.history_ego_motion, ego_valid=batch.history_ego_valid,
                ego_age_s=batch.history_ego_age_s,
            )
        else:
            state = model.initial(observations.shape[0], device=observations.device, dtype=observations.dtype)
    action_objective = None
    if policy_rollout is not None:
        from .action_supervision import rolling_action_consistency_loss
        action_objective = partial(rolling_action_consistency_loss, policy_rollout, batch)
    return world_model_loss(
        model, batch.sequence, initial_state=state.detach(), initial_previous_action=batch.previous_action,
        observation_mask=batch.observation_mask, transition_mask=batch.transition_mask,
        action_objective=action_objective, action_consistency_scale=action_consistency_scale,
        **loss_config,
    )
