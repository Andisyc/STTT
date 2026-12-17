"""Matched MuJoCo turn forks, selected using only measured outcomes before frozen WM scoring."""
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

import compare_single_track_wm as exp
from compare_850_velocity_components import SOURCE
from compare_action_screened_wm import comparable, physical_branch
from compare_speed_distilled_probes import ev, hold, paired, ensure_registries
from compare_split_action_coverage import fit_arm, training_records
from compare_turn_speed_tradeoff import angle_err, key
from single_track_wm_scoring import score


def main():
    torch.set_num_threads(1)
    ensure_registries()
    cfg = OmegaConf.load(paired.ROOT/'outputs/gerono/11_trajectory_pool/20261206_224617/logs/calibration_config/.hydra/config.yaml')
    node, files = ev._gerono_configuration(cfg, paired.ROOT)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    prev = exp.read_json(SOURCE)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    train, order = training_records(set(proto['train'] + proto['held']), [])
    assert list(map(list, order)) == prev['order']
    warm_p = Path(prev['warm'])
    speed_dir = Path(exp.read_json(warm_p.parent/'result.json')['source'])
    speed = exp.load(speed_dir/'planners.pt')
    seen = {key(train[i][branch].theta_exec) for i,branch in order} | {key(p) for p in speed.values()}
    weights = exp.load(exp.POLICIES/'test66C.pt')
    turn = weights['candidate'][0]['theta_exec'] - weights['base'][0]['theta_exec']
    cfgpath = paired.D/datetime.now().strftime('large_turn_pairs_%Y%m%d_%H%M%S')
    cfgpath.mkdir()
    print('OUTPUT', cfgpath, flush=True)
    results: dict[str, Any] = dict(model=str(SOURCE), warm=str(warm_p), speed_source=str(speed_dir), turn_source=str(exp.POLICIES/'test66C.pt'),
                   seeds=prev['seeds'], tick_horizon=10, payload_kg=3, gait_hz=1.5, seed=0, origins=[], evaluations=[])
    chosen = []
    with ev._session(node, files, paired.ROOT, 'cpu', None, 0) as s:
        ctl=s.controller
        assert ctl is not None
        ctl.freeze_for_evaluation()
        u=ctl.updater
        route=ev._gerono_route(s,cfg)
        def cmds(t,n):
            return np.stack([route.command_at_control_step(k) for k in range(t,t+n)])
        _, base=u.actor_snapshot()
        assert torch.equal(base,speed['base'])
        versions={}
        for v in (0, -1.5, 1.5, -3., 3., -5., 5.):
            for c in (0, .75, -.75, 1.5, -1.5):
                theta=base+abs(v)*(speed['fast' if v>0 else 'slow']-speed['base'])+c*turn
                if key(theta) not in seen and not torch.equal(theta,base):
                    versions[f'v{v:+g}_c{c:+g}']=theta
        torch.save(versions,cfgpath/'candidates.pt')
        t_prev=0
        for t in range(600,1000,20):
            hold._advance(s,cmds(t_prev,t-t_prev)); t_prev=t
            ev._load_check(s,3.)
            cmd=cmds(t,10); seed=2000+t//10
            ref=physical_branch(s,base,cmd,seed)
            nominal=ref[0]
            if abs(nominal.command_delta[2])<=.002 or nominal.command_delta[0]<=0 or angle_err(nominal)<.002:
                continue
            keep,drop={},{}
            row: dict[str, Any] = dict(tick=t,cmd=nominal.command_delta.tolist(),baseline=nominal.measured_delta.tolist(),candidates={})
            results['origins'].append(row)
            for name,theta in versions.items():
                run=physical_branch(s,theta,cmd,seed)
                comparable(ref,run)
                w=run[0]
                dx=float(1000*(w.measured_delta[0]-nominal.measured_delta[0])); gain=float(angle_err(nominal)-angle_err(w))
                row['candidates'][name]=dict(dx_mm=dx,yaw_gain_rad=gain)
                if gain < .002:
                    continue
                if dx>=-1:
                    keep[name]=w
                elif dx<=-5:
                    drop[name]=w
            # First passing pair in prespecified grid, not best under the WM. One pair per origin.
            matches=[(k,d) for k in keep for d in drop if row['candidates'][k]['dx_mm']-row['candidates'][d]['dx_mm']>=5]
            print('origin',t,'tested',len(versions),'keep',len(keep),'drop',len(drop),'pairs',len(matches),flush=True)
            if matches:
                k,d=matches[0]; row['selected']=[k,d]; row['n_pairs']=len(matches)
                chosen.append((row,nominal,keep[k],drop[d]))
                torch.save({name:u._pack_pending(w,0,torch.as_tensor(w.measured_delta-w.command_delta),None)['window'] for name,w in [('base',nominal),(k,keep[k]),(d,drop[d])]},cfgpath/f'w{t}.pt')
            (cfgpath/'screen.json').write_text(json.dumps(results,indent=2)+'\n')
            if len(chosen)==6:
                break
        assert u.wm_updates==0 and ctl.updated_windows==0
    if chosen:
        u=fit_arm(proto['files'],exp.load(warm_p)['wm_adapter'],train,order,'mix')
        for row,base,k,d in chosen:
            rec=dict(tick=row['tick'],selected=row['selected'],arms=[])
            for name,w in zip(row['selected'],(k,d),strict=True):
                rr,=score(u,[base],[w],prev['seeds'])
                rec['arms'].append(dict(**row['candidates'][name],pred_dx_mm=rr['closed'][0]*1000,forecast=rr))
            x,y=[a['pred_dx_mm'] for a in rec['arms']]
            rec.update(rank_correct=x>y,drop_detected=y<=-5,keep_detected=x>=-1,both_correct=x>=-1 and y<=-5)
            results['evaluations'].append(rec)
            print(row['tick'],[(round(a['dx_mm'],2),round(a['pred_dx_mm'],2)) for a in rec['arms']],rec['rank_correct'],rec['both_correct'],flush=True)
    (cfgpath/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print('RESULT',len(chosen),cfgpath,flush=True)


if __name__=='__main__':
    main()
