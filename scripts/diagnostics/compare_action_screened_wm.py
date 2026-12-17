"""Same-origin physical comparison of one-axis and action-screened Planner probes."""
from __future__ import annotations

import copy
import json
from dataclasses import fields, replace
from datetime import datetime

import numpy as np
import torch
from omegaconf import OmegaConf

import calibrate_randomized_wm as cal
import compare_paired_step_wm as paired
from unilab.algos.torch.sttt.path_following import command_evaluation as ev
from unilab.algos.torch.sttt.path_following import command_evaluation_probe as probe
from unilab.algos.torch.sttt.path_following import randomized_holdout as hold
from unilab.algos.torch.sttt.path_following.action_probes import select_b_probe
from unilab.algos.torch.sttt.path_following.planner_losses import identification_loss, paired_step_motion_loss, rolling_command_action_loss
from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig, adapter_parameters
from unilab.algos.torch.sttt.world_model.randomized_response import closed_loop_segments
from unilab.training import ensure_registries


def physical_branch(session, theta, commands, seed):
    ctl = session.controller
    u = ctl.updater
    version, original = u.actor_snapshot()
    state = probe._capture(session)
    branch = copy.copy(session)
    branch.command_program = branch.footprint_recorder = None
    rows = []
    try:
        branch.bind_controller(hold._nominal_collector(ctl, (version, theta.clone()), rows))
        u.layout.copy_to_(u._live_actor, theta)
        with probe._same_rng(ctl.playback.policy, {'cpu': torch.Generator().manual_seed(seed).get_state()}, None):
            hold._advance(branch, commands)
    finally:
        u.layout.copy_to_(u._live_actor, original)
        probe._restore(session, state)
    assert len(rows) * 10 == len(commands) and all(torch.equal(w.theta_exec, theta) for w in rows)
    return rows


def comparable(a, b):
    for k in vars(a[0].start):
        v = getattr(a[0].start, k)
        if torch.is_tensor(v):
            assert torch.equal(v, getattr(b[0].start, k)), k
    np.testing.assert_array_equal(a[0].start_pose.navigation_from_pelvis, b[0].start_pose.navigation_from_pelvis)
    for w, z in zip(a, b, strict=True):
        for key in ('commands', 'timestamps_ns'):
            np.testing.assert_array_equal(w.sequence[key], z.sequence[key])
        for row in (w, z):
            assert row.sequence['motion_valid'].all() and not row.sequence['terminal'].any()


def identify(u, policies, rows, seed):
    # Each physical branch has a distinct policy copy for action-loss autograd.
    terms = []
    for r, w in zip(policies, rows, strict=True):
        u.layout.copy_to_(adapter_parameters(r.policy), w.theta_exec)
        batch = u._identification_batch(w)
        args, kw = u._history(w)
        g = u._generator(seed)
        start = r.encode_command_start(*args, command=batch['commands'][:, 0], **kw, generator=g)
        losses = identification_loss(r.model, start.latent, batch, xy_tolerance_m=u.config.motion_xy_tolerance_m,
                                    yaw_tolerance_rad=u.config.motion_yaw_tolerance_rad, generator=g,
                                    supervise_step_motion=True, expose_step_residual=True)
        aux = losses['body_loss'] + losses['motion_loss'] + u.config.action_weight * rolling_command_action_loss(r, start, batch, losses)['action_loss']
        terms.append((aux, losses))
    # Equal mean of two base-vs-candidate pair losses in both arms.
    a, la = terms[0]
    loss = sum(.5 * (a + b) + paired_step_motion_loss(la, lb) for b, lb in terms[1:]) / 2
    u.model_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(u._wm.values(), u.config.max_grad_norm, error_if_nonfinite=True)
    u.model_optimizer.step()
    u.wm_updates += 1


def main():
    torch.set_num_threads(1)
    ensure_registries()
    cfg = OmegaConf.load(paired.ROOT / 'outputs/gerono/11_trajectory_pool/20261206_224617/logs/calibration_config/.hydra/config.yaml')
    node, files = ev._gerono_configuration(cfg, paired.ROOT)
    solver, options = cal.paired_planner(paired.ROOT)
    for f in fields(CommandOnlineConfig):
        if f.name in options:
            OmegaConf.update(node, 'path_following.learning.online.' + f.name, options[f.name], force_add=True)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    folders = json.loads((paired.D / 'offline_w42_matched_closed_loop_backtrack_loo.json').read_text())['folders']
    def pack(i, j):
        return torch.load(paired.D / folders[i] / f'group{j}.pt', weights_only=True)
    direction = pack(0, 0)['direction']
    out = paired.D / ('action_screened58_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    report = dict(seed=0, updates=58, draws=6, origins=[], tests=[], checkpoints=files,
                  sampling={'control': ['base', '+real/2', '-real/2'], 'screened': ['base', '+real/2', '+B_probe']})
    print('OUTPUT', out, flush=True)
    with ev._session(node, files, paired.ROOT, 'cpu', None, 0) as s:
        ctl = s.controller
        u = ctl.updater
        u.solver = solver(u.layout, u.solver.theta, options, u.rollout)
        route = ev._gerono_route(s, cfg)
        arms = {}
        for name in ('control', 'screened'):
            v = paired.learner(files)
            v.model.load_state_dict(u.model.state_dict())
            v.model_optimizer.load_state_dict(copy.deepcopy(u.model_optimizer.state_dict()))
            policies = [copy.copy(v.rollout) for _ in range(3)]
            for r in policies:
                r.policy = copy.deepcopy(r.policy)
            arms[name] = (v, policies)
        def commands(t, n):
            return np.stack([route.command_at_control_step(i) for i in range(t, t + n)])
        def advance(cmds):
            for c in cmds:
                s.set_external_command(c[None]); s.step_once(); ev._load_check(s, 3.)
                if ctl.collector.at_boundary and ctl.backlog:
                    ctl.flush_learning()
        trained = []
        def archive(w):
            return u._pack_pending(w, 0, torch.as_tensor(w.measured_delta - w.command_delta), None)['window']
        for k in range(58):
            version, base = u.actor_snapshot(); base = base.clone()
            cmd = commands(10*k, 10)
            def branch(theta):
                return physical_branch(s, theta, cmd, 1000+k)
            nominal, plus, minus = branch(base), branch(base + .5*direction), branch(base - .5*direction)
            delta, metrics = select_b_probe(arms['screened'][1][0], u.layout, nominal[0], base, .5*direction, seed=10000+k)
            extra = branch(base + delta)
            for rows in (plus, minus, extra):
                comparable(nominal, rows)
            trained.extend((direction.clone(), delta))
            a0 = nominal[0].sequence['actions']
            ref, candidate = (torch.as_tensor(w[0].sequence['actions'] - a0).flatten() for w in (plus, extra))
            metrics.update(window=k, version=version, physical_abs_cos=abs(torch.nn.functional.cosine_similarity(ref, candidate, dim=0).item()),
                           physical_rms_ratio=(candidate.norm()/ref.norm()).item(),
                           measured_x_mm=[1000*float((w[0].measured_delta-nominal[0].measured_delta)[0]) for w in (plus, extra)])
            report['origins'].append(metrics)
            torch.save({key: archive(rows[0]) for key, rows in zip(('base','plus','minus','probe'), (nominal,plus,minus,extra))}, out/f'w{k:02d}.pt')
            for name, (v, rs) in arms.items():
                identify(v, rs, [nominal[0], plus[0], (minus if name=='control' else extra)[0]], v.config.rollout_seed+k)
            advance(cmd)
            new_version, new_theta = u.actor_snapshot()
            if new_version != version:
                direction = (new_theta - base).detach().clone()
            if (k+1)%10==0:
                print('trained', k+1, flush=True)
        assert all(v.wm_updates == 58 for v, _ in arms.values())
        # Fixed legacy holdouts are opened only after the WMs are frozen.
        packs = [pack(i, 1) for i in range(3)]
        anchor = packs[0]['clips'][0][0]['theta_exec']
        tests = [packs[0]['base']-.5*packs[0]['direction']-anchor] + [p['clips'][0][0]['theta_exec']-anchor for p in packs[1:]]
        for idx in range(3):
            t = 580 + 40*idx; seed = 2000 + idx; cmd = commands(t,40)
            _, base = u.actor_snapshot(); base = base.clone()
            a = physical_branch(s,base,cmd,seed)
            wins = tuple(replace(w,segments=((0,10),),segment_measured=w.measured_delta[None],segment_targets=w.command_delta[None]) for w in a)
            for label, d in zip('ABC', tests, strict=True):
                assert max(abs(torch.nn.functional.cosine_similarity(d,x,dim=0).item()) for x in trained) < .99999
                b = physical_branch(s,base+d,cmd,seed); comparable(a,b)
                torch.save({'base':[archive(w) for w in a], 'candidate':[archive(w) for w in b]},out/f'test{t//10}{label}.pt')
                truth = np.stack([z.measured_delta-w.measured_delta for w,z in zip(a,b,strict=True)])
                row = dict(start=t//10, direction=label, actual=truth.tolist())
                for name,(v,_) in arms.items():
                    row[name] = (closed_loop_segments(v,wins,base+d,seed)-closed_loop_segments(v,wins,base,seed)).tolist()
                report['tests'].append(row)
            advance(cmd)
        for name in arms:
            errors=np.array([np.array(t[name])-t['actual'] for t in report['tests']])*[1000,1000,180/np.pi]
            report[name+'_rmse_mm_mm_deg']=np.mean(errors**2,axis=(0,1))**.5
            report[name+'_rmse_mm_mm_deg']=report[name+'_rmse_mm_mm_deg'].tolist()
        (out/'result.json').write_text(json.dumps(report, indent=2,allow_nan=False)+'\n')
        print('RESULT',report['control_rmse_mm_mm_deg'],report['screened_rmse_mm_mm_deg'],flush=True)


if __name__ == '__main__':
    main()
