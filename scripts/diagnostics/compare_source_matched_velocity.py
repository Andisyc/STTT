"""Fit separate pre-decoder velocity contrasts on prior and posterior features; hold out 850."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from compare_850_velocity_components import SOURCE, paired
from compare_split_action_coverage import fit_arm, training_records
from compare_velocity_readout_wm import exp, readout
from diagnose_850_velocity_readout import records, summarize
from single_track_wm_scoring import _eval_model, _observed_latents, _static_inputs


def features(u, w, seeds, source):
    r = u.rollout
    hist, cmds, frames, *_ = _static_inputs(u, [w])
    sequences = []
    for seed in seeds:
        g = u._generator(seed)
        trajectory = _observed_latents(r, hist, cmds, frames, g)
        z = next(trajectory)
        if source == 'posterior':
            seq = [s.feature()[0] for s in trajectory]
        else:
            seq = []
            for a in frames['actions'][:, :9].unbind(1):
                z, _ = r.model.prior(z, a, generator=g)
                seq.append(z.feature()[0])
        sequences.append(torch.stack(seq))
    return torch.stack(sequences)


def samples(u, pair, seeds, source, channels):
    a,b = (features(u,w,seeds,source) for w in pair)
    y = torch.as_tensor(pair[1].sequence['observations'][1:10,channels] - pair[0].sequence['observations'][1:10,channels])
    return torch.stack((a,b)), y


def fit(u, origins, seeds, source, channels):
    xs, ys = [], []
    for pair in origins:
        ab, y = samples(u,pair,seeds,source,channels)
        xs.append((ab[1]-ab[0]).flatten(0,1))
        ys.append(y.expand(len(seeds),-1,-1).flatten(0,1))
    x,y = torch.cat(xs).double(), torch.cat(ys).double()
    gram = x @ x.T
    ridge = .01*torch.linalg.eigvalsh(gram)[-1]
    gram.diagonal().add_(ridge)
    weights = (x.T@torch.linalg.solve(gram,y)).float()
    train_rel = ((x.float()@weights-y.float()).norm()/y.norm()).item()
    return weights, train_rel


def metrics(rows, err, truth):
    out = summarize(rows,err)
    pred = truth + err
    out.update(relative_error=float(err.norm()/truth.norm()), signed_gain=float((pred*truth).sum()/truth.square().sum()))
    return out


@torch.no_grad()
def measure(u, fit_pairs, pair, dq, seeds):
    result = {}
    for source in ('posterior','prior'):
        weight, train_rel = fit(u,fit_pairs,range(8),source,dq)
        zs,truth = samples(u,pair,seeds,source,dq)
        methods = {'original':u.rollout.model.proprio_decoder(zs)[...,dq], 'matched':zs@weight}
        for name, vv in methods.items():
            err = (vv[1]-vv[0]).mean(0)-truth
            rows = [paired(u,pair,s,'difference',velocity_target=lambda t,z,v:vv[:,j,t-1]) for j,s in enumerate(seeds)]
            result[source+'_'+name] = metrics(rows, err, truth)
        result[source+'_matched']['fit_relative_error'] = train_rel
        if source == 'prior':
            def live(t, z, v):
                return torch.cat([s.feature() for s in z])@weight
            result['prior_live'] = summarize([paired(u,pair,s,'difference',velocity_target=live) for s in seeds])
    for name, mode, target in [('baseline','none',None),('measured_difference','difference',None),('zero_difference','difference',lambda t,z,v:torch.zeros_like(v))]:
        result[name] = summarize([paired(u,pair,s,mode,velocity_target=target) for s in seeds])
    return result


def main():
    torch.set_num_threads(1)
    prev=exp.read_json(SOURCE)
    proto=exp.read_json(exp.ARCHIVE/'protocol.json')
    ids=[i for i in proto['train'] if i!=850]
    pair=records(850)
    train,order=training_records(set(proto['train']+proto['held']),[pair[1].theta_exec])
    assert list(map(list,order))==prev['order']
    u=fit_arm(proto['files'],exp.load(Path(prev['warm']))['wm_adapter'],train,order,'mix')
    with _eval_model(u.rollout.model), _eval_model(u.rollout.policy):
        results=measure(u,list(map(records,ids)),pair,readout(u.rollout.model)[1],prev['seeds'])
    ref=next(r for r in prev['arms']['mix']['rows'] if r['origin']==850)
    np.testing.assert_allclose(results['baseline']['mean_mm'],1000*ref['closed'][0],atol=1e-4)
    dest=exp.replay.D/datetime.now().strftime('source_matched_velocity_%Y%m%d_%H%M%S')
    dest.mkdir()
    report=dict(source=str(SOURCE),fit_origins=ids,fit_seeds=list(range(8)),test_origin=850,seeds=prev['seeds'],measured_mm=1000*ref['true'][0],ridge_fraction=.01,results=results)
    (dest/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('result:',dest, 'measured_mm:',report['measured_mm'])
    for name,row in results.items():
        print(name,{k:v for k,v in row.items() if k!='x_mm'})


if __name__=='__main__':
    main()
