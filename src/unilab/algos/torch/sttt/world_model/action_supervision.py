"""Frozen-policy supervision using recorded decision histories."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from ..path_following.latent_rollout import PlannerTrackerRollout
    from .pretraining_data import PretrainingBatch


@torch.no_grad()
def episode_teacher_actions(rollout, raw, out, chunk_size: int) -> None:
    """Deployment histories for each measured decision. Index zero is never a target."""
    from ..path_following.latent_rollout import _frozen_model

    history = rollout.spec.history_length
    obs, source, cmd = (torch.as_tensor(raw[name], device=rollout.device)
                        for name in ("observations", "source_actions", "commands"))
    lag = torch.arange(1 - history, 1, device=obs.device)
    with _frozen_model(rollout.policy):
        for start in range(1, len(cmd), chunk_size):
            end = min(start + chunk_size, len(cmd))
            idx = torch.arange(start, end, device=obs.device)[:, None] + lag
            valid = idx >= 0
            measured = obs[idx.clamp_min(0)]
            if rollout.spec.family != "legacy":
                measured.masked_fill_(~valid[..., None], 0.)
            previous = source[(idx - 1).clamp_min(0)].masked_fill_(idx[..., None] < 1, 0.)
            target = rollout.policy_step(measured, previous, valid, cmd[start:end])[1]
            out[start:end] = target.cpu().numpy()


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
    mask = ((~reached).long().cumsum(1) == 0) & batch.transition_mask[:, 1:] & batch.observation_mask[:, :1]
    if batch.teacher_valid is not None:
        mask &= batch.teacher_valid[:, None]
    return mask


def rolling_action_consistency_loss(rollout: PlannerTrackerRollout, batch: PretrainingBatch,
                                    prediction: torch.Tensor) -> dict[str, torch.Tensor]:
    """Use all in-history open-prior predictions; compare the next ENV policy actions.

    Early decisions are origin+1 through +5; late decisions are +6 onward.
    Neither branch changes the recorded SOURCE action, clock, or command history.
    """
    return _rolling_history_action_loss(
        rollout, prediction, batch.sequence, start_history=lambda: build_policy_start_history(batch, rollout),
        frame_valid=batch.observation_mask[:, 1:-1], decision_mask=action_decision_mask(batch),
        cached=batch.teacher_env_actions)


def _rolling_history_action_loss(
    rollout: PlannerTrackerRollout, prediction: torch.Tensor, sequence: Mapping[str, torch.Tensor], *,
    start_history: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    frame_valid: torch.Tensor, decision_mask: torch.Tensor, cached: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compare frozen policy decisions with all available predicted body frames substituted."""
    from ..path_following.latent_rollout import _frozen_model

    row, step = decision_mask.nonzero(as_tuple=True)
    error_sum = prediction[:, :0].sum()
    early_sum = late_sum = error_sum.detach()
    if row.numel():
        observations, source, valid = start_history()
        real = sequence["observations"][:, 1:-1].detach()
        student = prediction[:, :-1]
        if rollout.spec.family == "legacy":
            student = torch.cat((student[..., :64], real[..., 64:66]), -1)

        def windows(prefix, future):
            # First window after the origin. Unfold is a view, not T copies of history.
            ledger = torch.cat((prefix[:, 1:], future), 1)
            return ledger.unfold(1, prefix.shape[1], 1).movedim(-1, 2)

        teacher = windows(observations.detach(), real) if cached is None else None
        student = windows(observations.detach(), student)
        source = windows(source.detach(), sequence["source_actions"][:, :-1].detach())
        valid = windows(valid, frame_valid)
        commands = sequence["commands"][:, 1:].detach()

        def env_action(obs, actions, mask, cmd):
            return rollout.policy_step(obs, actions, mask, cmd)[1]

        with _frozen_model(rollout.policy):
            # Keep activations within half the available CUDA headroom. Measure one
            # policy chunk, then checkpoint overflow chunks (backward needs workspace).
            cuda = prediction.is_cuda and torch.is_grad_enabled() and prediction.requires_grad
            initial = torch.cuda.memory_allocated(prediction.device) if cuda else 0
            budget = ((torch.cuda.mem_get_info(prediction.device)[0]
                       + torch.cuda.memory_reserved(prediction.device) - initial) // 2 if cuda else 0)
            chunk_bytes = 0
            for r, t in zip(row.split(len(prediction)), step.split(len(prediction))):
                args = source[r, t], valid[r, t], commands[r, t]
                if cached is None:
                    with torch.no_grad():
                        target = env_action(teacher[r, t], *args)
                else:
                    target = cached[r, t]
                imagined = student[r, t]
                used = torch.cuda.memory_allocated(prediction.device) - initial if cuda else 0
                recompute = cuda and (budget < 256 * 1024**2 or used + chunk_bytes > budget)
                if recompute:
                    action = checkpoint(env_action, imagined, *args, use_reentrant=False, preserve_rng_state=False,
                                        context_fn=lambda: (nullcontext(), _frozen_model(rollout.policy)))
                else:
                    action = env_action(imagined, *args)
                    if cuda and not chunk_bytes:
                        chunk_bytes = max(1, torch.cuda.memory_allocated(prediction.device) - initial - used)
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
