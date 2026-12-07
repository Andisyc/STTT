"""Measured segment errors transported between Planners by one learner-private WM snapshot."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..path_following.planner_samples import PlannerSamples


@dataclass(frozen=True)
class HistoryObjective:
    # Physical rows are sampled-clip-major, then same-turn run, then enabled axis.
    error: torch.Tensor
    jacobian: torch.Tensor
    weights: torch.Tensor
    runs: int
    anchors: tuple[PlannerSamples, ...]
    samples: tuple[dict, ...]

    def sample_diagnostics(self, step):
        """Log physical run totals in m/rad for the applied (possibly rejected) step."""
        effects = self.jacobian @ step
        rows, start = [], 0
        for sample in self.samples:
            fractions = sample['run_fractions']
            stop = start + len(fractions) * sample['axis_count']
            normalized = effects[start:stop].reshape(len(fractions), -1)[:, -2:]
            rows.append(dict(sample, applied_Jd_y_m_yaw_rad=(
                normalized * normalized.new_tensor(fractions)[:, None]).tolist()))
            start = stop
        return rows


def _linearize(clip, rollout, parameters, first_axis):
    # Aggregate before differentiation: later local translations rotate with
    # the earlier predicted yaw. One rollout graph serves all enabled rows.
    motion = clip.aggregate_segments(clip.predict_segments(rollout))
    flat = motion[:, first_axis:].reshape(-1)
    basis = torch.eye(flat.numel(), device=flat.device, dtype=flat.dtype)
    gradients = torch.autograd.grad(flat, parameters, basis, is_grads_batched=True)
    return motion.detach(), torch.cat([g.reshape(len(flat), -1) for g in gradients], dim=1)


@torch.inference_mode(False)
@torch.enable_grad()
def prepare_history(memory, rollout, layout, parameters, theta, cfg, *, selected,
                    member_rollouts=(), member_offset=0) -> HistoryObjective | None:
    """Linearize only the sampled trajectories; retain pure Planner anchors from the entire pool."""
    if not cfg.keep_weight:
        return None
    anchors = tuple(batch for clip in memory.clips if (batch := clip.anchors()) is not None)
    if not selected:
        if not anchors:
            return None
        empty = theta.new_empty(0)
        return HistoryObjective(empty, theta.new_empty((0, theta.numel())), empty, 0, anchors, ())
    tensors = dict(zip(layout.names, parameters, strict=True))
    axis_weights = theta.new_tensor(cfg.axis_weights)
    errors, jacobians, weights, samples = [], [], [], []
    runs = 0
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for i, (_, clip) in enumerate(selected):
                member = (member_offset + i) % len(member_rollouts) if member_rollouts else 0
                model_rollout = member_rollouts[member] if member_rollouts else rollout
                same = torch.equal(clip.theta, theta)
                if not same:
                    layout.copy_to_(tensors, clip.theta)
                    with torch.no_grad():
                        baseline = clip.aggregate_segments(clip.predict_segments(model_rollout))
                layout.copy_to_(tensors, theta)
                # Transported forward displacement has predicted the wrong sign across Planners.
                first_axis = 0 if same else 1
                prediction, jacobian = _linearize(clip, model_rollout, parameters, first_axis)
                measured_error = clip.aggregate_segments(clip.measured) - clip.aggregate_segments(clip.target)
                transport = torch.zeros_like(prediction) if same else prediction - baseline
                fractions = clip.run_fractions[:, None]
                error = (measured_error + transport)[:, first_axis:] / fractions
                errors.append(error.reshape(-1))
                jacobians.append((jacobian.reshape(*error.shape, -1) / fractions[:, :, None]).reshape_as(jacobian))
                samples.append(dict(trajectory_id=(*clip.identity, clip.version), run_fractions=fractions[:, 0].tolist(),
                                    wm_member=member, axis_count=error.shape[1], measured_error_y_m_yaw_rad=measured_error[:, 1:].tolist(),
                                    wm_transport_y_m_yaw_rad=transport[:, 1:].tolist()))
                weights.append(axis_weights[first_axis:].repeat(len(error)) * (cfg.keep_weight / (len(selected) * len(error))))
                runs += len(error)
        finally:
            layout.copy_to_(tensors, theta)
    return HistoryObjective(torch.cat(errors).to(theta), torch.cat(jacobians).to(theta), torch.cat(weights),
                            runs, anchors, tuple(samples))
