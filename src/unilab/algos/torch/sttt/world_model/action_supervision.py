"""Offline frozen-policy supervision using recorded decision context."""
from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from torch.utils.checkpoint import checkpoint

from .pretraining_data import PretrainingBatch

if TYPE_CHECKING:
    from ..path_following.latent_rollout import PlannerTrackerRollout


def build_policy_start_history(batch: PretrainingBatch, rollout: PlannerTrackerRollout):
    """Include the measured origin, paired with the SOURCE action preceding each frame."""
    if batch.policy_source_action_history is None:
        raise ValueError("action supervision requires recorded SOURCE history")
    observations = torch.cat((batch.history_observations, batch.sequence["observations"][:, :1]), 1).detach()
    valid = torch.cat((batch.history_valid_mask, batch.observation_mask[:, :1]), 1)
    if rollout.spec.family == "legacy":
        first = valid.long().argmax(1)
        initial = observations[torch.arange(len(valid), device=valid.device), first]
        observations = torch.where(valid[..., None], observations, initial[:, None])
    return observations, batch.policy_source_action_history.detach(), valid


def action_decision_mask(batch: PretrainingBatch) -> torch.Tensor:
    """After t's transition, t+1 must have a measured decision in this episode."""
    reached = (batch.transition_mask[:, :-1] & batch.observation_mask[:, 1:-1]
               & ~batch.sequence["terminal"][:, :-1] & ~batch.sequence["is_first"][:, 1:-1])
    return ((~reached).long().cumsum(1) == 0) & batch.transition_mask[:, 1:] & batch.observation_mask[:, :1]


def rolling_action_consistency_loss(rollout: PlannerTrackerRollout, batch: PretrainingBatch,
                                    prediction: torch.Tensor) -> dict[str, torch.Tensor]:
    """Use all in-history open-prior predictions; compare the next ENV policy actions.

    Early decisions are origin+1 through +5; late decisions are +6 onward.
    Neither branch changes the recorded SOURCE action, clock, or command history.
    """
    from ..path_following.latent_rollout import _frozen_model

    row, step = action_decision_mask(batch).nonzero(as_tuple=True)
    error_sum = prediction[:, :0].sum()
    early_sum = late_sum = error_sum.detach()
    if row.numel():
        observations, source, valid = build_policy_start_history(batch, rollout)
        real = batch.sequence["observations"][:, 1:-1].detach()
        student = prediction[:, :-1]
        if rollout.spec.family == "legacy":
            student = torch.cat((student[..., :64], real[..., 64:66]), -1)

        def windows(prefix, future):
            # First window after the origin. Unfold is a view, not T copies of history.
            ledger = torch.cat((prefix[:, 1:], future), 1)
            return ledger.unfold(1, prefix.shape[1], 1).movedim(-1, 2)

        real, student = windows(observations, real), windows(observations, student)
        source = windows(source, batch.sequence["source_actions"][:, :-1].detach())
        valid = windows(valid, batch.observation_mask[:, 1:-1])
        commands = batch.sequence["commands"][:, 1:].detach()

        def env_action(obs, actions, mask, cmd):
            return rollout.policy_step(obs, actions, mask, cmd)[1]

        with _frozen_model(rollout.policy):
            # Bound both the policy forward and its saved activations by the WM microbatch.
            # Recompute under identical frozen/eval flags even if a caller restores adapters.
            for r, t in zip(row.split(len(prediction)), step.split(len(prediction))):
                args = source[r, t], valid[r, t], commands[r, t]
                with torch.no_grad():
                    target = env_action(real[r, t], *args)
                imagined = student[r, t]
                if torch.is_grad_enabled() and imagined.requires_grad:
                    action = checkpoint(env_action, imagined, *args, use_reentrant=False, preserve_rng_state=False,
                                        context_fn=lambda: (nullcontext(), _frozen_model(rollout.policy)))
                else:
                    action = env_action(imagined, *args)
                mse = (action - target).square().mean(-1)
                error_sum = error_sum + mse.sum()
                early_sum = early_sum + torch.where(t < 5, mse.detach(), 0.).sum()
                late_sum = late_sum + torch.where(t >= 5, mse.detach(), 0.).sum()
    count = row.new_tensor(row.numel())
    early_count = (step < 5).sum()
    return {"action_loss": error_sum / count.clamp_min(1),
            "action_squared_error_sum": error_sum.detach(), "action_count": count,
            "action_early_squared_error_sum": early_sum, "action_early_count": early_count,
            "action_late_squared_error_sum": late_sum, "action_late_count": count - early_count}
