"""Factual selection, then frozen 10-tick evaluation of yaw-improving alternatives."""
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import compare_single_track_wm as exp
from compare_850_velocity_components import SOURCE
from compare_split_action_coverage import fit_arm, training_records
from single_track_wm_scoring import _check_pair, score


def key(*items):
    h = hashlib.sha256()
    for x in items:
        if torch.is_tensor(x):
            h.update(x.contiguous().numpy().tobytes())
        else:
            h.update(str(x).encode())
        h.update(b'|')
    return h.hexdigest()


def archives():
    for file in sorted(exp.POLICIES.glob('w*.pt')):
        pack = exp.load(file)
        for name, w in pack.items():
            yield file, name, w
    for file in sorted(exp.POLICIES.glob('test*.pt')):
        for name, ws in exp.load(file).items():
            yield file, name, ws[0]
    for file in sorted(exp.ARCHIVE.glob('[0-9]*.pt')):
        for name, ws in zip(('base','candidate'), exp.load(file), strict=True):
            yield file, name, ws[0]
    for file in sorted(exp.replay.D.glob('speed*/w[0-9]*.pt')):
        for name, ws in exp.load(file).items():
            yield file, name, ws[0]
    for file in sorted(exp.replay.D.glob('20*/group[01].pt')):
        pack = exp.load(file)
        for i, ws in enumerate(pack['clips']):
            yield file, f'clip{i}', ws[0]


def split_records():
    groups = defaultdict(dict)
    for file, name, w in archives():
        s, p, seq = w['start'], w['start_pose'], w['sequence']
        origin = key(*(s[k] for k in sorted(s)), *(p[k] for k in sorted(p)),
                     seq['commands'],seq['timestamps_ns'], seq['observations'][:10,64:66],w['command_delta'])
        policy = key(w['theta_exec'])
        label = f'{file.parent.name}/{file.name}:{name}'
        if policy not in groups[origin]:
            groups[origin][policy] = (exp.replay.window(w), [])
        else:
            prev = groups[origin][policy][0]
            np.testing.assert_allclose(prev.measured_delta, w['measured_delta'].numpy(), atol=1e-6)
        groups[origin][policy][1].append(label)
    return groups


def angle_err(w):
    a = w.measured_delta[2]-w.command_delta[2]
    return abs(np.arctan2(np.sin(a),np.cos(a)))


def main():
    torch.set_num_threads(1)
    prev = exp.read_json(SOURCE)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    train, order = training_records(set(proto['train']+proto['held']), [])
    assert list(map(list,order)) == prev['order']
    seen = {key(train[i][branch].theta_exec) for i,branch in order}
    # The shared warm adapter was already fitted using the full speed-distilled branches.
    warm_source = Path(exp.read_json(Path(prev['warm']).parent/'result.json')['source'])
    for file in warm_source.glob('w*.pt'):
        for ws in exp.load(file).values():
            seen.add(key(ws[0]['theta_exec']))
    groups = split_records()
    rows, pairs, lookup = [], [], {}
    counts = Counter()
    for origin, policies in groups.items():
        bases = [p for p,(_,names) in policies.items() if any(n.endswith(':base') for n in names)]
        if not bases:
            counts['origins_without_recorded_baseline'] += 1
            continue
        for b in bases:
            base, bn = policies[b]
            if abs(base.command_delta[2]) <= .002 or base.command_delta[0] <= 0:
                continue
            batch = []
            for p,(cand,names) in policies.items():
                if p == b:
                    continue
                _check_pair([base],[cand], legacy=base.sequence['observations'].shape[-1]==66)
                dx = float(1000*(cand.measured_delta[0]-base.measured_delta[0]))
                yaw = float(angle_err(base)-angle_err(cand))
                idx = len(rows)
                row = dict(idx=idx,origin=origin,window=base.window_id,baseline=bn, candidate=names, seen_policy=p in seen,
                           gain_rad=yaw, dx_mm=dx)
                rows.append(row)
                lookup[idx] = base,cand
                batch.append(row)
            for x,y in itertools.combinations(batch,2):
                keep,lose = sorted((x,y), key=lambda r:-r['dx_mm'])
                if min(keep['gain_rad'],lose['gain_rad']) > 0:
                    pairs.append(dict(keep=keep['idx'],lose=lose['idx'], gap_mm=keep['dx_mm']-lose['dx_mm'],
                        yaw_clear=min(keep['gain_rad'],lose['gain_rad'])>=.002,
                        speed_clear=keep['dx_mm']>=-1 and lose['dx_mm']<=-5,
                        held=not (keep['seen_policy'] or lose['seen_policy'])))
    eligible=[p for p in pairs if p['yaw_clear'] and p['speed_clear'] and p['held']]
    selected=[r for r in rows if r['gain_rad']>=.002 and not r['seen_policy']]
    # Secondary individual cases do not count as a same-origin ranking.
    if selected:
        u=fit_arm(proto['files'], exp.load(Path(prev['warm']))['wm_adapter'],train,order,'mix')
        for r in selected:
            base,c=lookup[r['idx']]; pred,=score(u,[base],[c],prev['seeds'])
            r['pred_dx_mm']=1000*pred['closed'][0]
            r['pred_dyaw_rad']=pred['closed'][2]
    for p in eligible:
        keep,lose=rows[p['keep']],rows[p['lose']]
        p['rank_correct']=keep['pred_dx_mm']>lose['pred_dx_mm']
        p['both_labels_correct']=keep['pred_dx_mm']>=-1 and lose['pred_dx_mm']<=-5
    dest=exp.replay.D/datetime.now().strftime('turn_speed_tradeoff_%Y%m%d_%H%M%S'); dest.mkdir()
    result=dict(source=str(SOURCE),origins=len(groups),counts=counts, yaw_floor_rad=.002,
                keep_floor_mm=-1,drop_limit_mm=-5,rows=rows,positive_yaw_pairs=pairs,eligible=eligible)
    (dest/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(dest, 'origins',len(groups),'comparisons',len(rows),'held',sum(not r['seen_policy'] for r in rows),
          'yaw_improved_held',len(selected),'eligible',len(eligible),'correct',sum(p['rank_correct'] for p in eligible),flush=True)


if __name__=='__main__':
    main()
