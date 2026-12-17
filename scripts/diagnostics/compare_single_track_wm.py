"""Single-track WM adaptation on archived physical trajectories; no simulator or Planner update."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import compare_paired_step_wm as replay
from single_track_wm_scoring import score
from unilab.algos.torch.sttt.path_following.planner_losses import single_track_wm_loss

ARCHIVE = replay.D / 'c_fixed_correction_20261211_165222'
POLICIES = replay.D / 'action_screened58_20261211_162146'
FLOORS = np.array([.001, .001, .002])


def read_json(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def summarize(rows):
    truth = np.array([r['true'] for r in rows]); result = {}
    for mode in ('open', 'closed'):
        pred = np.array([r[mode] for r in rows]); result[mode] = []
        for j in range(3):
            valid = abs(truth[:, j]) > FLOORS[j]; a, b = truth[valid, j], pred[valid, j]
            result[mode].append(dict(n=len(a), correct=int((a*b > 0).sum()),
                corr=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None,
                median_gain=float(np.median(b/a)) if len(a) else None,
                rmse=float(np.sqrt(np.mean((pred[:,j]-truth[:,j])**2)))))
    return result


def prepare(arm):
    torch.set_num_threads(1); torch.manual_seed(0)
    protocol = read_json(ARCHIVE/'protocol.json'); prior = read_json(ARCHIVE/'result.json')
    u = replay.learner(protocol['files']); warm = load(Path(prior['baseline']))
    assert u._wm.keys() == warm['wm_adapter'].keys()
    with torch.no_grad():
        for n, p in u._wm.items(): p.copy_(warm['wm_adapter'][n])
    pairs = {}; train = []
    for group in ('train','held'):
        for origin in protocol[group]:
            base, cand = load(ARCHIVE/f'{origin}.pt')
            base = list(map(replay.window, base)); cand = list(map(replay.window, cand))
            pairs[group, str(origin)] = (base, cand)
            if group == 'train': train.extend(base)
    for group in (58,62,66):
        for policy in 'AB':
            pack = load(POLICIES/f'test{group}{policy}.pt')
            pairs['other_policy',f'{group}{policy}'] = tuple(list(map(replay.window,pack[k])) for k in ('base','candidate'))
    steps = []; checks = {}; opt = u.model_optimizer
    for t, idx in enumerate(prior['order'] if arm != 'warm' else []):
        w = train[idx]; u.layout.copy_to_(u._actor, w.theta_exec)
        opt.zero_grad(set_to_none=True)
        loss, parts = single_track_wm_loss(u, w, arm, seed=u.config.rollout_seed+t)
        if t == 0:
            prior_params = tuple(p for n,p in u._wm.items() if n.startswith('prior_net.'))
            for name, term in [('action',parts['action_loss']),('motion',parts['motion_loss']+parts['step_motion_loss'])]:
                grads = torch.autograd.grad(term,prior_params,allow_unused=True,retain_graph=True)
                checks[name+'_prior_grad_norm'] = sum(float(g.detach().norm()**2) for g in grads if g is not None)**.5
            assert checks['action_prior_grad_norm'] > 0
            assert (checks['motion_prior_grad_norm'] > 0) == (arm == 'joint')
            checks['window_tolerances'] = [u.config.motion_xy_tolerance_m,u.config.motion_yaw_tolerance_rad]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(u._wm.values(), u.config.max_grad_norm, error_if_nonfinite=True)
        opt.step(); steps.append(float(loss.detach()))
    print(arm, 'finished',len(steps),'updates',flush=True)
    return u, pairs, train, steps, checks, prior, protocol


def run(arm, destination):
    u, pairs, _, steps, checks, prior, protocol = prepare(arm)
    rows = []; seeds = list(range(replay.SEED,replay.SEED+protocol['replicates']))
    for (group, name), (bs, cs) in pairs.items():
        # The physical state is identical only at the first tick of the first window.
        for i, item in enumerate(score(u, bs[:1], cs[:1], seeds)):
            rows.append(dict(group=group,origin=name,window=i,**item))
    metrics = {g:summarize([r for r in rows if r['group']==g]) for g in ('train','held','other_policy')}
    path = destination/f'{arm}.json'
    path.write_text(json.dumps(dict(arm=arm,train_order=prior['order'][:len(steps)],warm=prior['baseline'],
        seeds=seeds,gradient_checks=checks,signal_floors=FLOORS.tolist(),losses=steps,rows=rows,metrics=metrics),indent=2,allow_nan=False)+'\n')
    return str(path)


if __name__ == '__main__':
    dest = replay.D / datetime.now().strftime('single_track_wm_%Y%m%d_%H%M%S'); dest.mkdir()
    print(dest, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for path in pool.map(run, ('warm','joint','split','post'), [dest]*4): print(path,flush=True)
