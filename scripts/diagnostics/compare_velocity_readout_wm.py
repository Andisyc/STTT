"""Offline common-origin intervention: fit only split WM's final velocity readout."""
import json
from datetime import datetime

import numpy as np
import torch

import compare_single_track_wm as exp
from single_track_wm_scoring import _START_HISTORY, score

RIDGE = 0.01  # for mean per-frame squared vector error, unscaled recorded units
REFERENCE = exp.replay.D / 'single_track_wm_20261211_192343' / 'split.json'


def readout(model):
    heads = model.proprio_decoder.output_heads
    idx = 2 if model.config.obs_dim == 64 else 3
    offset = sum(h.out_features for h in heads[:idx])
    assert heads[idx].out_features == 29
    return heads[idx], slice(offset, offset + 29)


@torch.no_grad()
def frames(u, w, seeds, channels):
    rollout, model = u.rollout, u.rollout.model
    actions = torch.as_tensor(w.sequence['actions'])[None]
    truth = torch.as_tensor(w.sequence['observations'][1:, channels])
    assert len(truth) == actions.shape[1] == 10
    feats = []
    for seed in seeds:
        gen = u._generator(seed)
        z = rollout.encode_command_start(**{k: getattr(w.start, k) for k in _START_HISTORY}, generator=gen).latent
        seq = []
        for a in actions.unbind(1):
            z, _ = model.prior(z, a, generator=gen)
            seq.append(z.feature()[0])
        feats.append(model.proprio_decoder.backbone(torch.stack(seq)))
    return torch.stack(feats), truth


def rmse(t):
    return t.square().mean().sqrt().item()


@torch.no_grad()
def compare(u, pairs, train, seeds, old):
    model = u.rollout.model.eval()
    head, channels = readout(model)
    # Independent fixed RNG streams for the factual fit; no evaluations enter the solve.
    train_data = [frames(u, w, range(8), channels) for w in train]
    x = torch.cat([f.flatten(0, 1) for f, _ in train_data]).double()
    y = torch.cat([v.expand(f.shape[0], -1, -1).flatten(0, 1) for f, v in train_data]).double()
    r = y - (x @ head.weight.double().T + head.bias.double())
    gram = x.T @ x
    gram.diagonal().add_(len(x) * RIDGE)
    correction = torch.linalg.solve(gram, x.T @ r).T.to(head.weight)
    inputs = {(g, n): [frames(u, windows[0], seeds, channels) for windows in pair]
              for (g, n), pair in pairs.items()}
    rows = []
    for name in ('split', 'ridge'):
        if name == 'ridge':
            head.weight.add_(correction)
        for (group, origin), (base, cand) in pairs.items():
            row, = score(u, base[:1], cand[:1], seeds)
            for key in ('true', 'open', 'closed') if name == 'split' else ('true', 'open'):
                np.testing.assert_allclose(row[key], old[group, origin][key], atol=1e-7, rtol=1e-5)
            (fa, va), (fc, vc) = inputs[group, origin]
            # Difference of expected velocities; paired seeds shared between policies.
            diff = (head(fc) - head(fa)).mean(0) - (vc - va)
            rows.append(dict(arm=name, group=group, origin=origin, **row,
                             v_a_rmse=rmse(head(fa).mean(0)-va), v_first=rmse(diff[0]),
                             v_ten=rmse(diff), action_rms=float(np.sqrt(np.mean(np.square(row['action_delta_rmse']))))))
    return rows, correction


def main():
    u, pairs, train, losses, _, prior, protocol = exp.prepare('split')
    ref = exp.read_json(REFERENCE)
    assert len(train) == 24 and len(losses) == 58 and prior['order'] == ref['train_order']
    np.testing.assert_allclose(losses, ref['losses'], rtol=1e-5, atol=1e-7)
    seeds = ref['seeds']
    rows, delta = compare(u, pairs, train, seeds, {(r['group'], r['origin']): r for r in ref['rows']})
    metrics = {}
    for name in ('split', 'ridge'):
        metrics[name] = {}
        for group in ('train','held','other_policy'):
            subset = [r for r in rows if r['arm']==name and r['group']==group]
            metrics[name][group] = {**exp.summarize(subset), **{k:float(np.sqrt(np.mean([r[k]**2 for r in subset])))
                                     for k in ('v_a_rmse','v_first','v_ten','action_rms')}}
    dest = exp.replay.D / datetime.now().strftime('velocity_readout_%Y%m%d_%H%M%S')
    dest.mkdir()
    torch.save(delta.cpu(), dest/'velocity_weight_delta.pt')
    (dest/'result.json').write_text(json.dumps(dict(ridge=RIDGE,train_seeds=list(range(8)),eval_seeds=seeds,
        reference=str(REFERENCE),protocol=protocol, metrics=metrics,rows=rows), indent=2,allow_nan=False)+'\n')
    print(dest, flush=True)
    for name, groups in metrics.items():
        for group, m in groups.items():
            print(name, group, {k:m[k] for k in ('v_first','v_ten','action_rms','closed')})
    for r in rows:
        if r['origin']=='850': print('850', r['arm'], {k:r[k] for k in ('true','open','closed','v_a_rmse','v_first','v_ten','action_rms')})


if __name__ == '__main__':
    main()
