"""Compare two offline split runs; only the treated prior sees first-tick velocity contrasts."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import compare_single_track_wm as exp
from compare_split_action_coverage import evaluate, training_records
from compare_velocity_readout_wm import readout
from unilab.algos.torch.sttt.path_following.planner_losses import paired_first_velocity_residual


def target(pair, channels):
    a, b = pair
    return torch.as_tensor(b.sequence['observations'][1:2, channels] - a.sequence['observations'][1:2, channels])


def residual(u, pair, channels, seed):
    a, b = pair
    history, ego = u._history(a)
    g = u._generator(seed)
    start = u.rollout.encode_command_start(*history, torch.as_tensor(a.sequence['commands'][:1]), **ego, generator=g)
    aa, ab = (torch.as_tensor(w.sequence['actions'][:1]) for w in (a, b))
    return paired_first_velocity_residual(u.rollout.model, start.latent, aa, ab, target(pair, channels), channels, generator=g)


@torch.no_grad()
def training_rmse(u, pairs, channels, seeds):
    errors = [torch.stack([residual(u, pair, channels, seed) for seed in seeds]).mean(0) for pair in pairs.values()]
    return torch.stack(errors).square().mean().sqrt().item()


def main():
    torch.set_num_threads(1)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    previous = exp.read_json(exp.replay.D/'split_action_coverage_20261211_221619/result.json')
    test = []
    for group in ('train', 'held'):
        for origin in proto[group]:
            a, c = (exp.replay.window(ws[0]) for ws in exp.load(exp.ARCHIVE/f'{origin}.pt'))
            test.append((group, origin, a, c))
    train, order = training_records(set(proto['train'] + proto['held']), [r[3].theta_exec for r in test])
    assert list(map(list, order)) == previous['order']
    pairs = {i: tuple(branches.values()) for i, branches in train.items()}
    warm = exp.load(Path(previous['warm']))['wm_adapter']
    report = dict(train_origins=list(train), order=order, warm=previous['warm'], seeds=previous['seeds'], arms={})
    for arm in ('split', 'split_dv'):
        torch.manual_seed(0)
        u = exp.replay.learner(proto['files'])
        assert warm.keys() == u._wm.keys()
        with torch.no_grad():
            for n, p in u._wm.items():
                p.copy_(warm[n])
        _, channels = readout(u.rollout.model)
        # Give the term unit loss when the predicted difference is zero (training data only).
        weight = 1 / torch.cat([target(pair, channels) for pair in pairs.values()]).square().mean().item()
        prior = [p for n,p in u._wm.items() if n.startswith('prior_net.')]
        motion = [p for n,p in u._wm.items() if n.startswith('motion_head.')]
        assert prior and motion and len(prior)+len(motion)==len(u._wm)
        grad_norm = None
        for t, (i, _) in enumerate(order):
            pair = pairs[i]
            seed = u.config.rollout_seed+t
            u.model_optimizer.zero_grad(set_to_none=True)
            for w in pair:
                u.layout.copy_to_(u._actor, w.theta_exec)
                loss, _ = exp.single_track_wm_loss(u, w, 'split', seed=seed)
                # Backprop before replacing the execution policy. One optimizer step per pair.
                (0.5*loss).backward()
            if arm == 'split_dv':
                extra = weight*residual(u, pair, channels, seed).square().mean()
                if t == 0:
                    grads = torch.autograd.grad(extra, prior+motion, retain_graph=True, allow_unused=True)
                    grad_norm = sum(g.square().sum().item() for g in grads[:len(prior)] if g is not None)**.5
                    assert grad_norm > 0 and all(g is None for g in grads[len(prior):])
                extra.backward()
            for params in (prior, motion):
                torch.nn.utils.clip_grad_norm_(params, u.config.max_grad_norm, error_if_nonfinite=True)
            u.model_optimizer.step()
        u.rollout.model.eval()
        fit_rmse = training_rmse(u, pairs, channels, previous['seeds'])
        rows = evaluate(u, test, previous['seeds'])
        held = [r for r in rows if r['group']=='held']
        metrics = exp.summarize(held)
        metrics['first_velocity_rmse'] = float(np.sqrt(np.mean([r['velocity_diff_first']**2 for r in held])))
        result = dict(weight=weight, training_rmse=fit_rmse, first_extra_prior_grad_norm=grad_norm, rows=rows, held=metrics)
        report['arms'][arm] = result
        origin = next(r for r in rows if r['origin']==850)
        print(arm, 'train_rmse', fit_rmse, 'weight', weight, '850', {k:origin[k] for k in ('true','open','closed','closed_sign_votes','velocity_diff_first','velocity_diff_ten','action_error')}, 'held', metrics['closed'][0], flush=True)
    dest = exp.replay.D/datetime.now().strftime('first_velocity_pair_%Y%m%d_%H%M%S')
    dest.mkdir()
    (dest/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
