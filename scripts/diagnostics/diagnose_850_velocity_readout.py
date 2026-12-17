"""Separate observed vs action-predicted latent and readout effects on 850 feedback."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from compare_850_velocity_components import SOURCE, paired
from compare_split_action_coverage import fit_arm, training_records
from compare_velocity_readout_wm import exp, frames, readout
from single_track_wm_scoring import _check_pair, _eval_model, _observed_latents, _static_inputs


def records(origin):
    a, c = (exp.replay.window(ws[0]) for ws in exp.load(exp.ARCHIVE/f'{origin}.pt'))
    _check_pair([a], [c], legacy=a.sequence['observations'].shape[-1] == 66)
    return a, c


def fit_probe(u, fit, seeds, head, dq):
    # Learn only the missing linear readout of the matched feature difference.
    # Fit seeds and test origin are disjoint. This is an offline information probe.
    xs, ys = [], []
    for pair in fit:
        (a, va), (c, vc) = [frames(u, w, seeds, dq) for w in pair]
        x = (c-a)[:, :9].flatten(0, 1).double()
        y = (vc-va)[:9].expand(len(seeds), -1, -1).flatten(0, 1).double()
        xs.append(x)
        ys.append(y)
    x, y = torch.cat(xs), torch.cat(ys)
    _, s, v = torch.linalg.svd(x, full_matrices=False)
    ridge = 0.01*s[0].square()
    residual = y - x @ head.weight.double().T
    return (v.T @ ((v @ (x.T@residual)) / (s.square()+ridge)[:, None])).to(head.weight)


@torch.no_grad()
def diagnose(u, pair, fit, seeds, reference):
    m = u.rollout.model
    head, dq = readout(m)
    correction = fit_probe(u, fit, range(8), head, dq)
    truth = torch.as_tensor(pair[1].sequence['observations'][1:10,dq]-pair[0].sequence['observations'][1:10,dq])
    fore = [frames(u, w, seeds, dq)[0][:,:9] for w in pair]
    obs = []
    for w in pair:
        hist, commands, fr, *_ = _static_inputs(u, [w])
        seq = [[z.feature()[0] for z in _observed_latents(u.rollout, hist, commands, fr, u._generator(seed))][1:] for seed in seeds]
        obs.append(m.proprio_decoder.backbone(torch.stack([torch.stack(row) for row in seq])))
    result = {}
    for source, feat in [('recorded_prior', fore), ('observed_posterior', obs)]:
        for probe in (False, True):
            velocities = torch.stack([head(h) + h@correction if probe else head(h) for h in feat])
            err = (velocities[1]-velocities[0]).mean(0)-truth
            rows = [paired(u, pair, seed, 'difference', velocity_target=lambda t,z,b: velocities[:, j,t-1])
                    for j,seed in enumerate(seeds)]
            result[f'{source}_{"probe" if probe else "original"}'] = summarize(rows, err)
    for mode in ('none','live_probe','real_delta'):
        def probe_velocity(t,z,original):
            h = m.proprio_decoder.backbone(torch.cat([latent.feature() for latent in z]))
            return original + h@correction
        rows = [paired(u, pair, seed, 'none' if mode=='none' else 'difference',
                       velocity_target=probe_velocity if mode=='live_probe' else None) for seed in seeds]
        result[mode] = summarize(rows)
    np.testing.assert_allclose(result['none']['mean_mm'], 1000*reference['closed'][0], atol=1e-4)
    return result


def summarize(rows, err=None):
    x = np.array([row['x_mm'] for row in rows])
    action = np.array([row['action_mse'] for row in rows])
    out = dict(mean_mm=float(x.mean()), positive=int((x>0).sum()), x_mm=x.tolist(), action_rmse=float(np.sqrt(action.mean())))
    if err is not None:
        out.update(first_rmse=err[0].square().mean().sqrt().item(), feedback_rmse=err.square().mean().sqrt().item())
    return out


def main():
    torch.set_num_threads(1)
    prev = exp.read_json(SOURCE)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    pair = records(850)
    fit_origins = [i for i in proto['train'] if i != 850]
    fit = [records(i) for i in fit_origins]
    train, order = training_records(set(proto['train']+proto['held']), [pair[1].theta_exec])
    assert list(map(list, order)) == prev['order']
    warm = exp.load(Path(prev['warm']))['wm_adapter']
    arms = {}
    for arm in ('mix','base'):
        u = fit_arm(proto['files'], warm, train, order, arm)
        ref = next(r for r in prev['arms'][arm]['rows'] if r['origin']==850)
        with _eval_model(u.rollout.policy), _eval_model(u.rollout.model):
            arms[arm] = diagnose(u, pair, fit, prev['seeds'], ref)
        print(arm, {k:{n:v for n,v in r.items() if n!='x_mm'} for k,r in arms[arm].items()}, flush=True)
    dest = exp.replay.D / datetime.now().strftime('850_latent_readout_%Y%m%d_%H%M%S')
    dest.mkdir()
    (dest/'result.json').write_text(json.dumps(dict(source=str(SOURCE),fit_origins=fit_origins,test_origin=850,
        eval_seeds=prev['seeds'], measured_mm=float(1000*(pair[1].measured_delta[0]-pair[0].measured_delta[0])), arms=arms),indent=2,allow_nan=False)+'\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
