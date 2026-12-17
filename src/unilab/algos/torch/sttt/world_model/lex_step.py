"""Reduced-space lexicographic Planner update; historical slots never query a WM."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn.attention import SDPBackend, sdpa_kernel


def _array(x):
    return x.detach().to(device='cpu', dtype=torch.float64).numpy()


def _subspaces(a):
    # Avoid an output-by-output U for the tall reference operator.
    if not a.size:
        return np.empty((0, a.shape[1])), np.eye(a.shape[1])
    _, s, vt = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    rank = np.count_nonzero(s > s[0] * 1e-7)
    return vt[:rank], vt[rank:]


def _minimum(a, b, normals, bounds, start):
    """Constrained least squares in orthonormal coordinates, initialized feasible."""
    if not start.size:
        return start
    free = np.linalg.lstsq(a, -b, rcond=1e-7)[0]
    if not len(bounds) or np.all(normals @ free <= bounds):
        return free
    gram, linear = a.T @ a, a.T @ b
    scale = max(np.linalg.norm(gram, ord=2), np.linalg.norm(linear), 1e-30)
    gram, linear = gram / scale, linear / scale
    result = minimize(lambda x: (.5 * x @ gram @ x + linear @ x, gram @ x + linear),
                      start, jac=True, constraints=[dict(type='ineq', fun=lambda x: bounds - normals @ x,
                                                        jac=lambda x: -normals)], method='SLSQP',
                      options={'ftol': 1e-12, 'maxiter': 100})
    return result.x if result.success and np.all(np.isfinite(result.x)) else start


def _hinge_minimum(a, b, q, offset, normals, bounds):
    """Reduced convex least squares with one-sided residuals; no penalty inside the band."""
    scale = max(np.linalg.norm(a)**2 + np.linalg.norm(q)**2,
                np.linalg.norm(a.T @ b + q.T @ np.maximum(offset, 0)), 1e-30)

    def objective(u):
        residual, violation = a @ u + b, np.maximum(q @ u + offset, 0)
        return (.5 * (residual @ residual + violation @ violation) / scale,
                (a.T @ residual + q.T @ violation) / scale)

    start = np.zeros(a.shape[1])
    if not start.size:
        return start
    constraints = [] if not len(bounds) else [
        dict(type='ineq', fun=lambda u: bounds - normals @ u, jac=lambda u: -normals)]
    result = minimize(objective, start, jac=True, constraints=constraints, method='SLSQP',
                      options={'ftol': 1e-13, 'maxiter': 160})
    return result.x if result.success and np.isfinite(result.x).all() else start


@torch.inference_mode(False)
@torch.enable_grad()
def solve_lex_step(theta, jac, error, tolerances, ref_fn, best, protected, scales, step_limit,
                   slot_limit, forward_check=None, recovery=None):
    """Minimize member/window/axis MSE, then reference MSE, then parameter norm.

    Level one spans all task rows and exchanged nonlinear constraint normals. The
    reference tier is a local Gauss–Newton solve in the task nullspace, enriched
    by one reference-loss gradient. Equal residual *vectors* preserve each fitted
    least-squares optimum without mixing the three objectives. Worst violated
    constraints produce supporting-plane approximations (not global guarantees
    for nonlinear networks); only real Planner forwards decide feasibility.
    """
    theta = theta.detach()
    zero = torch.zeros_like(theta)
    tol, scales = (torch.as_tensor(x, device=theta.device, dtype=theta.dtype).detach()
                   for x in (tolerances, scales))
    jac, error, best = (x.detach().to(theta) for x in (jac, error, best))
    protected = torch.as_tensor(protected, device=theta.device)
    if (theta.ndim != 1 or error.shape != (4, 3) or tol.shape != (3,) or scales.shape != (66,)
            or jac.ndim not in (2, 3) or jac.shape[-2:] != (12, theta.numel()) or not jac.numel()
            or best.ndim < 3 or not best.numel() or best.shape[-1] != 66
            or protected.dtype != torch.bool or protected.shape != best.shape[:1] or protected[0]
            or not 0 <= step_limit < math.inf or not 0 <= slot_limit < math.inf
            or not (tol.isfinite() & (tol > 0)).all() or not (scales.isfinite() & (scales > 0)).all()):
        raise ValueError('invalid lexicographic Planner task, slot layout, scale or bound')
    j = (jac.reshape(-1, 12, len(theta)) / tol.repeat(4)[:, None]).flatten(0, 1)
    e = (error / tol).flatten().repeat(len(j) // 12)
    offset, q = (theta.new_empty(0), theta.new_empty((0, len(theta)))) if recovery is None else recovery

    def task(step):
        cost = (e + j @ step).square().sum()
        if len(offset):
            cost = cost + (offset + q @ step).clamp_min(0).square().sum()
        return float(cost / (len(e) + len(offset)))

    t0 = task(zero)
    diag = dict(accepted=False, rejection=None, active_constraints=[], first_level_resolves=0,
                backtracks=0, task_before=t0, task_after=t0, history_before=None, history_after=None,
                current_reference_rms_max=None, protected_slot_mse_max=None)

    def reject(reason):
        diag['rejection'] = reason
        return zero, diag

    def reference(x):
        out = ref_fn(x)
        if out.shape != best.shape:
            raise ValueError('Planner output and saved slot references must have identical shapes')
        return out

    with torch.no_grad():
        base = reference(theta).detach()
        r0 = (base - best) / scales
        h0 = r0.square().flatten(1).mean(1)
        caps = h0.clamp_min(slot_limit)
        diag['history_before'] = diag['history_after'] = float(h0.mean())
    if not all(x.isfinite().all() for x in (theta, j, e, h0, offset, q)):
        return reject('nonfinite_input')
    ids = protected.nonzero().flatten()
    def metrics(out):
        diff = ((out[0] - base[0]) / scales).flatten(1)
        current = torch.linalg.vector_norm(diff, dim=1) / math.sqrt(diff.shape[1])
        r = (out - best) / scales
        slots = r.flatten(1).square().mean(1)
        return current, slots, r

    # Thin task SVD: never form an N x N right basis for the full Planner.
    _, singular, vt = torch.linalg.svd(torch.cat((j, q)) if len(offset) else j, full_matrices=False)
    basis = vt[singular > singular[0] * 1e-7].contiguous()
    cuts, bounds = [], []

    def enrich(g):
        nonlocal basis
        v = g.detach()
        for _ in range(2):
            v = v - (basis @ v) @ basis
        n = v.norm()
        if n > 1e-6 * g.norm():
            basis = torch.cat((basis, (v / n)[None]))

    def add_cut(loss, x, limit, label):
        if not loss.requires_grad or not torch.isfinite(loss):
            return False
        grad, = torch.autograd.grad(loss, x, retain_graph=True, allow_unused=True)
        if grad is None or not grad.isfinite().all() or not grad.norm() > 0:
            return False
        n = grad.detach() / grad.norm()
        # Keep zero feasible, with a small inward margin for representable FP32 steps.
        rhs = float(n @ (x.detach() - theta)) + (limit * (1 - 1e-5) - float(loss.detach())) / float(grad.norm())
        cuts.append(n)
        bounds.append(max(0., rhs))
        enrich(n)
        if label not in diag['active_constraints']:
            diag['active_constraints'].append(label)
        return True

    def repair(x, frame, slots):
        changed = False
        idx = int(frame.detach().argmax())
        if frame[idx].detach() > step_limit:
            changed |= add_cut(frame[idx], x, step_limit, f'frame:{idx}')
        if len(ids):
            bad = ids[slots.detach()[ids] > caps[ids]]
            for idx in bad.tolist():
                # Differentiate this slot alone, avoiding sqrt'(0) from unrelated slots.
                changed |= add_cut(slots[idx].sqrt(), x, float(caps[idx].sqrt()), f'slot:{idx}')
        return changed

    def feasible(frame, slots):
        return bool(frame.isfinite().all() and slots.isfinite().all() and frame.max() <= step_limit
                    and (slots[ids] <= caps[ids]).all())

    b = _array(e)
    with sdpa_kernel(SDPBackend.MATH):
        for exchange in range(9):
            a = _array(j @ basis.T)
            c = _array(torch.stack(cuts) @ basis.T) if cuts else np.empty((0, len(basis)))
            bound = np.asarray(bounds)
            if len(offset):
                qr = _array(q @ basis.T)
                u = _hinge_minimum(a, b, qr, _array(offset), c, bound)
            else:
                u = _minimum(a, b, c, bound, np.zeros(len(basis)))
            first = basis.new_tensor(u) @ basis
            x = (theta + first).detach().requires_grad_()
            frame, slots, r = metrics(reference(x))
            candidate = first
            if feasible(frame.detach(), slots.detach()):
                first_frame, first_slots = frame.detach(), slots.detach()
                # Use a reference descent direction outside the task row space.
                if r.requires_grad:
                    grad, = torch.autograd.grad(r.square().mean(), x, allow_unused=True)
                    if grad is not None and grad.isfinite().all():
                        enrich(grad)
                if len(basis) > len(u):
                    u = np.pad(u, (0, len(basis) - len(u)))
                    a = _array(j @ basis.T)
                    c = _array(torch.stack(cuts) @ basis.T) if cuts else np.empty((0, len(basis)))
                if len(offset):
                    qr = _array(q @ basis.T)
                    active = (qr @ u + _array(offset)) > 0
                    # Preserve positive residuals; inactive ones may vary anywhere below zero.
                    a = np.vstack((a, qr[active]))
                    c = np.vstack((c, qr[~active]))
                    bound = np.r_[bound, -_array(offset)[~active]]
                _, null = _subspaces(a)
                if len(null):
                    dirs = basis.new_tensor(null) @ basis
                    columns = [torch.autograd.functional.jvp(reference, x.detach(), v)[1] / scales for v in dirs]
                    h = _array(torch.stack(columns, dim=-1).reshape(r.numel(), len(null)))
                    v = _minimum(h, _array(r).reshape(-1), c @ null.T, bound - c @ u, np.zeros(len(null)))
                    u = u + v @ null
                    # Only directions invisible to BOTH fits are eligible for minimum norm.
                    _, ties = _subspaces(h)
                    if len(ties):
                        ties = ties @ null
                        u = u + _minimum(ties.T, u, c @ ties.T, bound - c @ u, np.zeros(len(ties))) @ ties
                    candidate = basis.new_tensor(u) @ basis
                    x = (theta + candidate).detach().requires_grad_()
                    frame, slots, _ = metrics(reference(x))
                    # A nonlinear Planner can invalidate the local reference fit even
                    # when both steps respect the hard bounds. Keep the better tie.
                    if feasible(frame.detach(), slots.detach()) and slots.detach().mean() > first_slots.mean():
                        candidate, frame, slots = first, first_frame, first_slots
            if feasible(frame.detach(), slots.detach()) or exchange == 8:
                break
            if not repair(x, frame, slots):
                break
            diag['first_level_resolves'] += 1

    with torch.no_grad():
        for attempt in range(13):
            diag['backtracks'] = attempt
            trial = theta + candidate * (.5 ** attempt)
            applied = trial - theta
            if not applied.any():
                return reject('no_representable_improvement')
            frame, slots, _ = metrics(reference(trial))
            trial_task = task(applied)
            history = float(slots.mean())
            diag.update(current_reference_rms_max=float(frame.max()),
                        protected_slot_mse_max=float(slots[ids].max()) if len(ids) else 0.,
                        task_after=trial_task, history_after=history)
            if not feasible(frame, slots):
                reason = 'nonlinear_reference_limit'
            elif not (trial_task < t0 or (trial_task == t0 and history < diag['history_before'])):
                reason = 'no_lex_improvement'
            elif forward_check is not None and not forward_check(applied):
                reason = 'forward_check'
            else:
                diag['accepted'] = True
                return applied, diag
        return reject(reason)
