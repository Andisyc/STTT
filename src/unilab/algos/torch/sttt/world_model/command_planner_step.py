"""Fit one Planner displacement against the current window and saved measured trajectories."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from unilab.algos.torch.distill.fada.runtime_policy import FADARuntimeSpec, invoke_fada_planner
from ..path_following.planner_samples import PlannerSamples
from .recursive_update import ParameterLayout
from .trajectory_objective import HistoryObjective


class _ReferenceQuery(nn.Module):
    def __init__(self, policy: nn.Module, spec: FADARuntimeSpec):
        super().__init__()
        self.policy, self.spec = policy, spec

    def forward(self, batch: PlannerSamples) -> torch.Tensor:
        return invoke_fada_planner(self.policy, self.spec, batch.observation_history, batch.action_history,
                                   batch.command, history_valid_mask=batch.history_valid_mask)


class FunctionalPlannerReference:
    """Bind the deployed absolute-future query to a learner-private policy (not the live policy)."""
    def __init__(self, policy: nn.Module, spec: FADARuntimeSpec, layout: ParameterLayout):
        self._query = _ReferenceQuery(policy, spec)
        self._names = tuple(f'policy.{name}' for name in layout.names)
        self._shapes = layout.shapes
        self._sizes = tuple(math.prod(shape) for shape in layout.shapes)
        self._like = policy.get_parameter(layout.names[0])

    def __call__(self, theta: torch.Tensor, batch: PlannerSamples) -> torch.Tensor:
        # The pieces are differentiable views, unlike vector_to_parameters / load_state_dict.
        pieces = theta.to(self._like).split(self._sizes)
        params = {name: piece.view(shape) for name, piece, shape in zip(self._names, pieces, self._shapes)}
        return functional_call(self._query, params, (batch,))


@dataclass(frozen=True)
class CandidateStep:
    step: torch.Tensor  # the representable applied displacement, zero on rejection
    accepted: bool
    diagnostics: dict


Reference = Callable[[torch.Tensor, PlannerSamples], torch.Tensor]


def _reference_scale_sq(samples):
    # Absolute RMS for quiet/small references, relative RMS for large ones. No division by a near-zero future.
    return samples.reference.detach().flatten(1).square().mean(1).clamp_min_(1.)


def _reference_error(theta, samples, planner_reference):
    expected = samples.reference.detach()
    future = planner_reference(theta, samples)
    if future.shape != expected.shape:
        raise ValueError('candidate Planner reference differs from executed future shape')
    return (future - expected).flatten(1)


def _relative_mse(theta, samples, planner_reference, scale_sq):
    """Per-frame mean over horizon and features, in the scaled units used by the Planner."""
    return _reference_error(theta, samples, planner_reference).square().mean(1) / scale_sq


def _joint_gn_step(theta, j, e, old, reference, frame_weight, scale_sq, gamma, max_iters):
    """CG on the weighted local normal equations, without storing an old-reference Jacobian."""
    point = theta.detach().requires_grad_()
    # The math attention kernel supports the mixed derivative used for the JVP below.
    with sdpa_kernel(SDPBackend.MATH):
        diff = _reference_error(point, old, reference)
        scale = (frame_weight / (diff.shape[1] * scale_sq)).sqrt()
        residual = (diff * scale[:, None]).reshape(-1)
        cotangent = torch.zeros_like(residual, requires_grad=True)
        transpose, = torch.autograd.grad(residual, point, cotangent, create_graph=True)

        def vjp(vector):
            return torch.autograd.grad(residual, point, vector, retain_graph=True)[0]

        r = -(j.T @ e + vjp(residual.detach()))
        d = torch.zeros_like(theta)
        p, rr = r, r.dot(r)
        tolerance = rr * 1e-10  # relative residual norm 1e-5
        for i in range(max_iters):
            if rr <= tolerance:
                return d, i
            tangent, = torch.autograd.grad(transpose, cotangent, p, retain_graph=True)
            hp = j.T @ (j @ p) + vjp(tangent) + gamma * p
            curvature = p.dot(hp)
            if not bool(torch.isfinite(curvature) & (curvature > 0)):
                return None, i
            alpha = rr / curvature
            d = d + alpha * p
            r = r - alpha * hp
            next_rr = r.dot(r)
            p = r + (next_rr / rr) * p
            rr = next_rr
        return d, max_iters


def _log_member_motion(diagnostics, name, motion):
    # Each row in the log is one physical segment [x, y, yaw], not an average across time.
    std, mean = torch.std_mean(motion.reshape(len(motion), -1, 3), dim=0, correction=0)
    for suffix, value in (('mean', mean), ('std', std)):
        diagnostics[f'{name}_{suffix}'] = value.tolist() if value.isfinite().all() else None


@torch.inference_mode(False)
@torch.enable_grad()
def select_step(theta: torch.Tensor, error: torch.Tensor, jacobian: torch.Tensor, current: PlannerSamples,
                planner_reference: Reference, *, history: HistoryObjective | None = None,
                axis_weights: Sequence[float], cg_iters: int, keep_weight: float, gamma: float,
                current_limit: float, max_backtracks: int, backtrack_factor: float = .5,
                window_count: int = 1,
                candidate_evaluator: Callable[[torch.Tensor], torch.Tensor] | None = None) -> CandidateStep:
    """Fit weighted member tangents and historical costs, then check the representable step.

    A [M,S,N] Jacobian requires paired nonlinear motion deltas: candidate_evaluator(d)
    returns [M,S] in the same member and flattened segment/axis order, relative to
    each member's cached prediction at theta. A legacy [S,N] tangent needs no evaluator.
    """
    if (type(cg_iters) is not int or cg_iters < 1 or type(max_backtracks) is not int or max_backtracks < 0
            or not 0 < gamma < math.inf or not 0 < backtrack_factor < 1
            or any(not 0 <= x < math.inf for x in (keep_weight, current_limit))):
        raise ValueError('invalid candidate optimization or reference bounds')
    theta0 = theta.detach()
    e, j = error.detach().to(theta0), jacobian.detach().to(theta0)
    weights = torch.as_tensor(axis_weights, dtype=theta0.dtype, device=theta0.device).detach()
    if j.ndim == 3 and candidate_evaluator is None:
        raise ValueError('ensemble Jacobian requires a paired candidate_evaluator')
    if j.ndim == 2:
        j = j.unsqueeze(0)
    if (not theta0.is_floating_point() or theta0.ndim != 1 or type(window_count) is not int or window_count < 1
            or e.ndim != 1 or len(e) % 3 or not 3 * window_count <= len(e) <= 6 * window_count
            or j.ndim != 3 or len(j) < 1 or j.shape[1:] != (len(e), len(theta0))
            or weights.shape != (3,) or not bool((weights > 0).all())
            or any(not bool(x.isfinite().all()) for x in (theta0, e, j, weights))):
        raise ValueError('invalid execution vector, segmented error, Jacobian or physical-axis weights')
    weights = weights.repeat(len(e) // 3) / window_count

    initial = float(.5 * (weights * e.square()).sum())
    diagnostics = {'task_before': initial, 'task_after': None, 'backtracks': 0, 'rejection': None}
    if candidate_evaluator is not None:
        diagnostics.update(nl_task_before=initial, nl_task_after=None, ensemble_Jd_mean=None, ensemble_Jd_std=None,
                           ensemble_nl_delta_mean=None, ensemble_nl_delta_std=None)

    def reject(reason):
        diagnostics['rejection'] = reason
        return CandidateStep(torch.zeros_like(theta0), False, diagnostics)

    current_scale = _reference_scale_sq(current)
    # Stack only the current rows with weight W/M. History, reference and ridge occur once.
    scale = (weights / len(j)).sqrt()
    jw = (j * scale[:, None]).flatten(0, 1)
    ew = (scale * e).expand(len(j), -1).reshape(-1)
    history_before = 0.
    if history is not None and history.runs:
        if not (history.error.isfinite().all() and history.jacobian.isfinite().all()):
            return reject('nonfinite_history')
        row_scale = history.weights.sqrt()
        jw = torch.cat((jw, row_scale[:, None] * history.jacobian))
        ew = torch.cat((ew, row_scale * history.error))
        history_before = float(.5 * history.weights.dot(history.error.square()))
        diagnostics.update(history_runs=history.runs, history_cost_before=history_before)

    anchors = history.anchors if history is not None else ()
    diagnostics.update(history_reference_clips=len(anchors),
                       history_reference_frames=sum(len(batch.command) for batch in anchors))
    if anchors:
        # Query all saved decisions in one Planner batch. A clip's total
        # weight does not depend on how many successful decisions it saved.
        old = anchors[0] if len(anchors) == 1 else PlannerSamples.cat(anchors)
        old_scale = _reference_scale_sq(old)
        frame_weight = torch.cat([theta0.new_full((len(batch.command),),
            keep_weight / (len(anchors) * len(batch.command))) for batch in anchors])
        d, iterations = _joint_gn_step(theta0, jw, ew, old, planner_reference, frame_weight, old_scale,
                                       gamma, cg_iters)
        diagnostics.update(solver='joint_gn_cg', cg_iterations=iterations)
    else:
        gram = jw @ jw.T
        gram.diagonal().add_(gamma)
        d = -(jw.T @ torch.linalg.solve(gram, ew))
        diagnostics.update(solver='task_space_dls', cg_iterations=0)
    if d is None or not bool(d.isfinite().all()):
        return reject('invalid_gn_step')

    with torch.no_grad():
        ref_before = 0.
        if anchors:
            baseline = _relative_mse(theta0, old, planner_reference, old_scale)
            ref_before = float(.5 * (baseline * frame_weight).sum())
        joint_before = initial + history_before + ref_before
        diagnostics.update(joint_cost_before=joint_before, old_reference_cost_before=ref_before)
        base_diag = diagnostics.copy()
        for attempt in range(max_backtracks + 1):
            diagnostics = base_diag.copy()
            proposed = theta0 + (d if attempt == 0 else d * backtrack_factor**attempt)
            applied = proposed - theta0
            diagnostics['backtracks'] = attempt
            delta = None
            current_rms = float(_relative_mse(proposed, current, planner_reference, current_scale).max().sqrt())
            diagnostics['current_reference_rms_max'] = current_rms if math.isfinite(current_rms) else None
            if not current_rms <= current_limit:
                reason = 'current_reference_limit'
                continue
            if candidate_evaluator is None:
                delta = j @ applied
            else:
                delta = candidate_evaluator(applied)
                if delta.shape != j.shape[:2]:
                    raise ValueError('paired candidate motion must match [member, flattened segment/axis]')
                delta = delta.to(theta0)
            after = float(.5 * ((e + delta).square() * weights).sum(dim=1).mean())
            diagnostics['task_after'] = after if math.isfinite(after) else None
            if candidate_evaluator is not None:
                diagnostics['nl_task_after'] = diagnostics['task_after']
            if not after < initial:
                reason = 'no_task_decrease'
                continue
            ref_after = history_after = 0.
            if anchors:
                mse = _relative_mse(proposed, old, planner_reference, old_scale)
                old_rms = float(mse.max().sqrt())
                diagnostics['old_reference_rms_max'] = old_rms if math.isfinite(old_rms) else None
                ref_after = float(.5 * (mse * frame_weight).sum())
                diagnostics['old_reference_cost_after'] = ref_after
            if history is not None and history.runs:
                residual = history.error + history.jacobian @ applied
                history_after = float(.5 * history.weights.dot(residual.square()))
                diagnostics['history_cost_after'] = history_after
            joint_after = after + ref_after + history_after
            diagnostics['joint_cost_after'] = joint_after
            if not joint_after < joint_before:
                reason = 'no_joint_decrease'
                continue
            reason = None
            break
        if candidate_evaluator is not None:
            # On rejection log the last attempted candidate, not the returned zero displacement.
            _log_member_motion(diagnostics, 'ensemble_Jd', j @ applied)
            if delta is not None:
                _log_member_motion(diagnostics, 'ensemble_nl_delta', delta)
        return CandidateStep(applied, True, diagnostics) if reason is None else reject(reason)
