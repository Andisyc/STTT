"""Online v26 bridge: four physical endpoints, immutable measured queries and paired WM checks."""
from __future__ import annotations

import math
from dataclasses import replace

import torch

from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples, window_samples
from .lex_step import solve_lex_step
from .trajectory_memory import current_motion_predictor


def whole_window(window):
    """Score the actual 10-tick endpoints, including changes of command within those ticks."""
    if len(window.sequence['commands']) != 10:
        raise ValueError('lexicographic calibration requires ten physical ticks per window')
    return replace(window, segments=((0, 10),), segment_measured=window.measured_delta[None],
                   segment_targets=window.command_delta[None])


def _slow_forward_check(planner, windows, parameters, seed, slow, diag, measured_x=None):
    """Only observed slow windows gate a candidate. Scores share start, commands and RNG stream."""
    diag.update(lex_wm_dx_before=None, lex_wm_dx_after_last_trial=None, lex_wm_dx_change_last_trial=None,
                lex_forward_checks=0, lex_forward_rejections=0)
    if not bool(slow.any()):
        return None
    predict = current_motion_predictor(windows, seed, None)
    actor = dict(zip(planner.layout.names, parameters, strict=True))
    before = None

    def motion_x():
        return torch.stack([predict(member)[:, 0] for member in planner.member_rollouts])

    @torch.no_grad()
    def check(step):
        nonlocal before
        if before is None:
            before = motion_x()
            diag['lex_wm_dx_before'] = before.tolist() if bool(before.isfinite().all()) else None
            if measured_x is not None and bool(before.isfinite().all()) and bool((before * measured_x < 0).any()):
                diag['lex_guard_paused_sign_mismatch'] = True
        if diag.get('lex_guard_paused_sign_mismatch'):
            return True
        try:
            planner.layout.copy_to_(actor, planner.theta + step)
            after = motion_x()
        finally:
            planner.layout.copy_to_(actor, planner.theta)
        delta = after - before
        finite = bool(delta.isfinite().all())
        ok = finite and bool((delta[:, slow] >= 0).all())
        diag.update(lex_wm_dx_after_last_trial=after.tolist() if finite else None,
                    lex_wm_dx_change_last_trial=delta.tolist() if finite else None)
        diag['lex_forward_checks'] += 1
        diag['lex_forward_rejections'] += int(not ok)
        return ok

    return check


def lex_batch(planner, windows, parameters, seed, errors, jac, diag, *, endpoints=None):
    """S_best always owns a real decision history, never a WM-imagined history."""
    cfg, theta = planner.config, planner.theta
    current = PlannerSamples.cat(window_samples(w) for w in windows)
    measured = torch.cat([torch.as_tensor(w.segment_measured, device=theta.device, dtype=theta.dtype) for w in windows])
    target = torch.cat([torch.as_tensor(w.segment_targets, device=theta.device, dtype=theta.dtype) for w in windows])
    tolerances = theta.new_tensor(cfg.tracking_tolerances)
    feature = (current.command[:, :3] / current.command.new_tensor(cfg.velocity_scales)).flatten()
    with torch.no_grad():
        nominal = planner.reference(planner.nominal_theta, current)
        inputs, best, protected, memory_diag = planner.memory.prepare(
            feature, current, current.reference, nominal, measured, target, tolerances)
    batch = inputs[0] if len(inputs) == 1 else PlannerSamples.cat(inputs)

    def ref_fn(vector):
        output = planner.reference(vector, batch)
        return output.reshape(len(inputs), 40, *output.shape[1:])

    positive = target[:, 0] > 0
    slow = positive & (errors[:, 0] < -tolerances[0])
    recovery = None
    if endpoints is not None:
        # Initial deficit is measured, never reduced by making the candidate's start slower.
        dt = planner.rollout.model.config.ctrl_dt
        vtol = float(tolerances[0]) / (10 * dt)
        vs, cs = [], []
        for w, subset in ((windows[0], slice(0, 7)), (windows[-1], slice(3, 10))):
            s = w.sequence
            if not s['motion_valid'][subset].all():
                diag.update(memory_diag, rejection='missing_recovery_pose_labels', accepted=False)
                return torch.zeros_like(theta)
            vs.append(theta.new_tensor(s['path_delta'][subset, 0]).mean() / dt)
            cs.append(theta.new_tensor(s['commands'][subset, 0]).mean())
        gap0 = (cs[0] - vtol - vs[0]).clamp_min(0)
        # relu(relu(end deficit) - nonnegative target) == relu(end deficit - target).
        biases = [(cs[1] - vtol - vs[1] - .75 * gap0) / vtol]
        directions = [-jac[13] / vtol]
        diag.update(lex_recovery=cfg.lex_recovery, lex_vx_measured_m_s=[float(x) for x in vs],
                    lex_vx_model_m_s=endpoints[:2].tolist(), lex_guard_paused_sign_mismatch=False)
        if cfg.lex_recovery == 'speed_pitch':
            band = math.radians(.75)
            biases.append((endpoints[3] - endpoints[2] - band) / band)
            directions.append((jac[15] - jac[14]) / band)
            diag['lex_backward_pitch_deg'] = endpoints[2:].rad2deg().tolist()
        recovery = torch.stack(biases), torch.stack(directions)
        extra_jac, jac = jac[12:], jac[:12]
    check = _slow_forward_check(planner, windows, parameters, seed, slow, diag,
                                measured[:, 0] if recovery is not None else None)
    step, solver_diag = solve_lex_step(theta, jac, errors, tolerances, ref_fn, best, protected,
                                       theta.new_tensor(cfg.lex_reference_scales), cfg.lex_step_limit,
                                       cfg.lex_slot_limit, check, recovery=recovery)
    if recovery is not None:
        diag.update(lex_recovery_residual_before=recovery[0].clamp_min(0).tolist(),
                    lex_recovery_residual_after=(recovery[0] + recovery[1] @ step).clamp_min(0).tolist(),
                    lex_recovery_predicted_change=(extra_jac @ step).tolist())
    effects = jac @ step
    if effects.ndim == 2:
        effects = effects.mean(0)
    diag.update(memory_diag)
    diag.update(solver_diag)
    diag.update(batch_tangent='continuous', batch_segmented_Jd=effects.tolist(), segmented_Jd=effects[-3:].tolist(),
                lex_measured=measured.tolist(), lex_target=target.tolist(), lex_error=errors.tolist(),
                lex_forward_slow=slow.tolist(), lex_forward_retreat=(positive & (measured[:, 0] < 0)).tolist(),
                lex_linear_dx_change=effects.reshape(4, 3)[:, 0].tolist())
    return step
