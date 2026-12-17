"""Equal-budget factual split WM replay: repeated base vs base + perturbed at the same origins."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import compare_single_track_wm as exp
from compare_velocity_readout_wm import frames, readout, rmse
from single_track_wm_scoring import _check_pair, score


def training_records(excluded, forbidden):
    rng = np.random.default_rng(0)
    origins = rng.permutation([i for i in range(58) if 10*i not in excluded])[:29]
    train = {}
    kinds = ('plus', 'minus', 'probe')
    for j, i in enumerate(origins.tolist()):
        pack = exp.load(exp.POLICIES/f'w{i:02d}.pt')
        kind = kinds[j % len(kinds)]
        base, other = (exp.replay.window(pack[k]) for k in ('base', kind))
        _check_pair([base], [other], legacy=base.sequence['observations'].shape[-1] == 66)
        assert not np.array_equal(base.sequence['actions'], other.sequence['actions'])
        assert all(not torch.equal(w.theta_exec, theta) for w in (base, other) for theta in forbidden)
        train[i] = {'base': base, kind: other}
    # Counterbalance which pass sees the variation, with each site visited twice.
    order = [(int(i), 'base' if p == j % 2 else kinds[j % 3])
             for p in range(2) for j in rng.permutation(len(origins)).tolist() for i in [origins[j]]]
    return train, order


@torch.no_grad()
def evaluate(u, evaluation, seeds):
    rows = []
    model = u.rollout.model.eval()
    head, channels = readout(model)
    for group, origin, a, c in evaluation:
        row, = score(u, [a], [c], seeds)
        ha, va = frames(u, a, seeds, channels)
        hc, vc = frames(u, c, seeds, channels)
        error = (head(hc) - head(ha)).mean(0) - (vc-va)
        rows.append(dict(group=group, origin=origin, **row, velocity_diff_first=rmse(error[0]),
                         velocity_diff_ten=rmse(error), action_error=float(np.sqrt(np.mean(np.square(row['action_delta_rmse']))))))
    return rows


def fit_arm(files, warm, train, order, arm):
    torch.manual_seed(0)
    u = exp.replay.learner(files)
    assert warm.keys() == u._wm.keys()
    with torch.no_grad():
        for n, param in u._wm.items():
            param.copy_(warm[n])
    for t, (i, branch) in enumerate(order):
        w = train[i]['base' if arm == 'base' else branch]
        u.layout.copy_to_(u._actor, w.theta_exec)
        u.model_optimizer.zero_grad(set_to_none=True)
        loss, _ = exp.single_track_wm_loss(u, w, 'split', seed=u.config.rollout_seed+t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(u._wm.values(), u.config.max_grad_norm, error_if_nonfinite=True)
        u.model_optimizer.step()
    return u


def main():
    torch.set_num_threads(1)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    evaluation = []
    for group in ('train', 'held'):
        for origin in proto[group]:
            a, c = (exp.replay.window(ws[0]) for ws in exp.load(exp.ARCHIVE/f'{origin}.pt'))
            evaluation.append((group, origin, a, c))
    train, order = training_records({row[1] for row in evaluation}, [row[3].theta_exec for row in evaluation])
    warm_path = exp.read_json(exp.ARCHIVE/'result.json')['baseline']
    warm = exp.load(Path(warm_path))['wm_adapter']
    seeds = list(range(exp.replay.SEED, exp.replay.SEED+proto['replicates']))
    report = dict(order=order, warm=warm_path, source=str(exp.POLICIES), test_source=str(exp.ARCHIVE),
                  seed=0, seeds=seeds, floors=exp.FLOORS.tolist(), arms={})
    for arm in ('base', 'mix'):
        u = fit_arm(proto['files'], warm, train, order, arm)
        rows = evaluate(u, evaluation, seeds)
        held = [r for r in rows if r['group'] == 'held']
        metrics = exp.summarize(held)
        metrics.update({k:float(np.sqrt(np.mean([r[k]**2 for r in held])))
                        for k in ('velocity_diff_first', 'velocity_diff_ten', 'action_error')})
        report['arms'][arm] = dict(rows=rows, held=metrics)
        print(arm, '850:', next(r for r in rows if r['origin'] == 850), 'held:', metrics, flush=True)
    dest = exp.replay.D/datetime.now().strftime('split_action_coverage_%Y%m%d_%H%M%S')
    dest.mkdir()
    (dest/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
