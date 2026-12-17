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
    residual_bounds: torch.Tensor | None = None
    directional_yaw_rows: torch.Tensor | None = None

    def sample_diagnostics(self, step):
        """Log physical run totals in m/rad for the applied (possibly rejected) step."""
        if not self.samples:
            return []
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


def prepare_guard(clips, theta, cfg):
    """Use recorded, execution-anchored rows; history has curvature but no forcing term."""
    if not clips:
        return None
    axes = theta.new_tensor(cfg.axis_weights)
    clip_weight = cfg.history_nullspace_weight / len(clips)
    # Raw J is displacement over a segment of f windows. Penalize (Jd/f)^2
    # with duration share f/sum(f), without copying J to divide each row.
    weights = []
    for clip in clips:
        f = clip.fractions.to(theta)
        weights.append((axes * clip_weight / (f[:, None] * f.sum())).flatten())
    rows = torch.cat([clip.guard_jacobian for clip in clips])
    return HistoryObjective(theta.new_zeros(len(rows)), rows, torch.cat(weights), len(rows) // 3, (), ())


def _linearize(clip, rollout, parameters, first_axis):
    # Aggregate before differentiation: later local translations rotate with
    # the earlier predicted yaw. One rollout graph serves all enabled rows.
    motion = clip.aggregate_segments(clip.predict_segments(rollout))
    flat = motion[:, first_axis:].reshape(-1)
    basis = torch.eye(flat.numel(), device=flat.device, dtype=flat.dtype)
    gradients = torch.autograd.grad(flat, parameters, basis, is_grads_batched=True)
    return motion.detach(), torch.cat([g.reshape(len(flat), -1) for g in gradients], dim=1)


def _yaw_bounds(error, measured, target, fractions, tolerance):
    """Bounds in solver units; eligibility and tolerances refer to the whole run."""
    limit = (.1 * target[:, 2].abs()).clamp_min(tolerance)
    bounds = torch.full_like(error, torch.inf)
    bounds[:, -1] = torch.where(measured[:, 2].abs() <= limit,
                                torch.maximum(limit / fractions[:, 0], error[:, -1].abs()), torch.inf)
    return bounds.flatten()


@torch.inference_mode(False)
@torch.enable_grad()
def prepare_history(memory, rollout, layout, parameters, theta, cfg, *, selected,
                    member_rollouts=(), member_offset=0) -> HistoryObjective | None:
    """Linearize only the sampled trajectories; retain pure Planner anchors from the entire pool."""
    anchors_only = getattr(cfg, 'history_objective_mode', 'transport_replay') == 'anchors_only'
    if not cfg.keep_weight and not anchors_only:
        return None
    anchors = (tuple(batch for clip in memory.clips if (batch := clip.anchors()) is not None)
               if cfg.reference_weight else ())
    if anchors_only or not selected:
        if not anchors:
            return None
        empty = theta.new_empty(0)
        return HistoryObjective(empty, theta.new_empty((0, theta.numel())), empty, 0, anchors, ())
    tensors = dict(zip(layout.names, parameters, strict=True))
    axis_weights = theta.new_tensor(cfg.axis_weights)
    errors, jacobians, weights, samples = [], [], [], []
    bounds = []
    directional = getattr(cfg, 'history_directional_yaw', False)
    signed_rows = []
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
                target = clip.aggregate_segments(clip.target)
                measured_error = clip.aggregate_segments(clip.measured) - target
                transport = torch.zeros_like(prediction) if same else prediction - baseline
                fractions = clip.run_fractions[:, None]
                error = (measured_error + transport)[:, first_axis:] / fractions
                weight = axis_weights[first_axis:].expand(len(error), -1).clone()
                normalized_j = jacobian.reshape(*error.shape, -1) / fractions[:, :, None]
                if directional:
                    measured_yaw = measured_error[:, 2]
                    limit = (.1 * target[:, 2].abs()).clamp_min(cfg.tracking_tolerances[2])
                    good = measured_yaw.abs() <= limit
                    error[:, -1] = torch.where(good, transport[:, 2] / fractions[:, 0], 0.)
                    weight[:, -1] *= good
                    signed_rows.append(normalized_j[~good, -1] * measured_yaw[~good, None].sign())
                elif getattr(cfg, 'history_yaw_guard', False):
                    bounds.append(_yaw_bounds(error, measured_error, target, fractions, cfg.tracking_tolerances[2]))
                errors.append(error.reshape(-1))
                jacobians.append(normalized_j.reshape_as(jacobian))
                samples.append(dict(trajectory_id=(*clip.identity, clip.version), run_fractions=fractions[:, 0].tolist(),
                                    wm_member=member, axis_count=error.shape[1], measured_error_y_m_yaw_rad=measured_error[:, 1:].tolist(),
                                    wm_transport_y_m_yaw_rad=transport[:, 1:].tolist()))
                if directional:
                    samples[-1]['yaw_on_target_at_capture'] = good.tolist()
                weights.append(weight.flatten() * (cfg.keep_weight / (len(selected) * len(error))))
                runs += len(error)
        finally:
            layout.copy_to_(tensors, theta)
    return HistoryObjective(torch.cat(errors).to(theta), torch.cat(jacobians).to(theta), torch.cat(weights),
                            runs, anchors, tuple(samples), torch.cat(bounds) if bounds else None,
                            torch.cat(signed_rows) if signed_rows else None)
