"""Budgeted, continuous four-arc calibration. Planner selection uses measured motion only."""
from math import sqrt

import numpy as np
import torch

from .command_evaluation import _load_check
from .planner_samples import PlannerSamples, window_samples
from ..world_model.command_planner_step import _joint_gn_step
from ..world_model.motion import motion_prefix


def _endpoint(rows, key):
    increments = torch.from_numpy(np.stack([getattr(w, key) for w in rows]))
    return motion_prefix(increments)[-1]


def _score(groups):
    y = torch.stack([_endpoint(rows, 'measured_delta') for rows in groups])
    target = torch.stack([_endpoint(rows, 'command_delta') for rows in groups])
    # Segment acceptance uses longitudinal travel in the moving body frame, not x in the entry frame.
    forward = torch.tensor([sum(float(w.measured_delta[0]) for w in rows) for rows in groups])
    tail_speed = torch.tensor([np.mean([float(w.measured_delta[0])/.2 for w in rows[-7:]]) -
                               np.mean([float(w.measured_delta[0])/.2 for w in rows[:7]]) for rows in groups])
    err = y-target
    return {'cost': float(((err/err.new_tensor([.01,.01,.02]))**2).mean()),
            'yaw_abs': err[:, 2].abs(), 'forward': forward, 'tail_speed': tail_speed}


def _direction(u, groups, nominal):
    theta, reference = u.solver.theta, u.solver.reference
    matrices, errors, samples = [], [], []
    for group in groups:
        measured = theta.new_tensor(np.stack([w.measured_delta for w in group]))
        # Chain frame rotations between short windows, without asking the WM to roll blindly for seconds.
        blocks = torch.autograd.functional.jacobian(lambda m: motion_prefix(m)[-1], measured)
        jac = theta.new_zeros((3, theta.numel()))
        for i, window in enumerate(group):
            _, local = u._forecast_at(window, theta, 17+i, jacobian=True)
            jac += blocks[:,i] @ local.to(theta)
            samples.append(window_samples(window).row(i % u.window_steps))
        scale = theta.new_tensor(u.config.tracking_tolerances)
        matrices.append(jac / scale[:,None])
        errors.append((motion_prefix(measured)[-1]-_endpoint(group, 'command_delta').to(theta))/scale)
    batch = PlannerSamples.cat(samples)
    with torch.no_grad():
        batch = batch._replace(reference=reference(nominal, batch).detach())
        old = reference(theta, batch)
    n = len(samples)
    step, _ = _joint_gn_step(theta, torch.cat(matrices)/sqrt(4), torch.cat(errors)/sqrt(4), batch,
        reference, theta.new_full((n,), 1/n), theta.new_ones(n), u.config.step_ridge, u.config.cg_iters)
    if step is None:
        raise RuntimeError('nonpositive search curvature')
    with torch.no_grad():
        for _ in range(24):
            peak = float((reference(theta+step,batch)-old).abs().max())
            if peak <= u.config.reference_limit:
                return step
            step *= min(.9, .99*u.config.reference_limit/peak)
    raise RuntimeError('could not bound the nonlinear reference change')


def calibrate(session, shifted, checkpoint):
    ctl = session.controller
    ctl.freeze_for_evaluation()  # Disable ordinary per-window solver; trial blocks own publication.
    u = ctl.updater
    nominal = u.solver.theta.detach().clone()
    records = []
    ctl.on_window = records.append
    arcs = [(.22,.35),(.34,.8),(.22,-.35),(.34,-.8)]
    if shifted:
        arcs = arcs[2:]+arcs[:2]

    def walk(v, w, windows):
        start = len(records)
        cmd = np.array([[v,0,w]], np.float32)
        for _ in range(windows*u.window_steps):
            session.set_external_command(cmd)
            session.step_once()
            _load_check(session, 3.)
        if len(records)-start != windows:
            raise RuntimeError('missing measured windows')
        return records[start:]

    def fit(rows):
        for row in rows:
            u.layout.copy_to_(u._actor, row.theta_exec)
            u._fit_wm(row, u._identification_batch(row), u.wm_updates)
            u._completed_wm_updates = u.wm_updates
        u.layout.copy_to_(u._actor, u.solver.theta)

    walk(.22,0.,4)
    current = nominal
    trial = current
    baseline = direction = None
    accepted = 0
    history = []
    for b in range(3):
        u.layout.copy_to_(u._live_actor, trial)
        u._snapshot = b, trial
        groups = []
        for v,w in arcs:
            walk(v,0.,2)
            groups.append(walk(v,w,15))
        score = _score(groups)
        ok = baseline is None or (score['cost'] < baseline['cost'] and
            bool((score['forward'] >= baseline['forward']-.01).all()) and
            bool((score['yaw_abs'] <= baseline['yaw_abs']+.02).all()) and
            bool((score['tail_speed'] >= torch.minimum(baseline['tail_speed'], torch.zeros(4))-.05).all()))
        history.append({'block': b, 'accepted':bool(ok), **{k:v.tolist() if torch.is_tensor(v) else v for k,v in score.items()}})
        if ok:
            current, baseline = trial, score
            accepted += int(b>0)
        u.solver.theta = current
        # Replay all actual experience, including rejected policies, under its own executed actor.
        fit(records)
        if b < 2:
            if ok:
                direction = _direction(u,groups,nominal)
                trial = current+direction
            else:
                trial = current+.5*direction
        print(f'block={b} measured_cost={score["cost"]:.3f} accepted={ok}',flush=True)
    if len(records)!=208:
        raise RuntimeError('interaction budget mismatch')
    u.solver.version = accepted
    u._snapshot = (-1,current)
    u.publish()
    u.save(checkpoint)
    return {'blocks':history,'windows':len(records),'interaction_s':41.6,'accepted_updates':accepted,
            'reverse_windows':sum(float(row.measured_delta[0])<0 for row in records)}
