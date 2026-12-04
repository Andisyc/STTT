"""3 kg, 1.5 Hz. Fit once on a disjoint command schedule, then freeze. Run from repo root."""
import json
import random
import sys
from pathlib import Path
from collections import deque
import numpy as np
import torch
from omegaconf import OmegaConf
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'sttt_direct_mj_gerono_v1'))
import eval_frozen as ev
from unilab.algos.torch.sttt.path_following import command_evaluation as ce
from unilab.algos.torch.sttt.path_following import command_evaluation_probe as cp
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters
H=10; DT=.02; PERIOD=H*DT
ARMS=('oat','ff','sttt')

def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.item())+'\n')

def configure():
    cfg=OmegaConf.load(ev.ROOT/'conf/sttt/calibrate_gerono.yaml')
    cfg.policy_checkpoint='../TTT/model/mixup_0kg/student_iter_0031.pt'; cfg.world_model_checkpoint='outputs/planner_wm_20261127_210733/best.pt'
    cfg.tracker_checkpoint_path=str(ev.BASE/'frozen_tracker.pt'); cfg.deployment_gait_frequency_hz=1.5
    node,files=ce._gerono_configuration(cfg,ev.ROOT)
    return cfg,node,files

def reset(s,actor,seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    s.bind_controller(actor); s.reset()

def calibrate(node,files,*,independent=False):
    # 4 independent 10.4 s segments. Independent axis excitation and varied hold times.
    blocks=[]; completed=[]; transitions=[]
    for i in range(4):
        seed=20261+i; rng=np.random.default_rng(seed)
        with ce._session(node,files,ev.ROOT,'cpu',None,0) as s:
            ctl=s.controller; ctl.freeze_for_evaluation(); actor=ctl.playback; actor.future_transform=lambda q:q.planner_future
            reset(s,actor,seed); bounds=np.asarray(s.env.cfg.commands.vel_limit); assert s.env.cfg.ctrl_dt==DT
            prev=None; cmd=np.array([.26,0.,0.]); due=np.array([3,5,4]); windows=0; ends=0
            for k in range(52):
                for ax,(low,high) in enumerate([(-.18,.55),(-.22,.22),(-1.15,1.15)]):
                    if k>=due[ax]:
                        cmd[ax]=rng.uniform(max(low,bounds[0,ax]),min(high,bounds[1,ax])); due[ax]=k+int(rng.integers(2,7))
                a=cmd.astype(np.float32); start=ce._truth(s.env); end=False
                for _ in range(H):
                    if any(ev.step(s,a,bounds)): end=True; break
                if end:
                    # Drop terminal transition and do not bridge independent episodes.
                    ends+=1; reset(s,actor,seed+4096*ends); prev=None; cmd[:]=[.26,0.,0.]; due[:]=k+np.array([3,5,4]); continue
                y=np.asarray(ce._path_delta(start,ce._truth(s.env)))/PERIOD
                if prev is not None: transitions.append((i,np.r_[prev,a,1.],y.copy()))
                prev=y; windows+=1
            assert not any(ctl.updater.update_counters().values()); completed.append((windows,ends))
    def arrays(data):return np.stack([x for _,x,_ in data]),np.stack([y for _,_,y in data])
    def fit(x,y):
        assert np.linalg.matrix_rank(x)==7
        if independent:
            f=np.zeros((7,3),dtype=x.dtype)
            for axis in range(3):
                cols=[axis,3+axis,6]
                f[cols,axis],_,rank,_=np.linalg.lstsq(x[:,cols],y[:,axis],rcond=None)
                assert rank==3
            return f
        return np.linalg.lstsq(x,y,rcond=None)[0]
    x0,y0=arrays([t for t in transitions if t[0]<3]); x1,y1=arrays([t for t in transitions if t[0]==3]); x,y=arrays(transitions)
    if independent:
        original=json.loads((OUT/'model.json').read_text())
        dense=np.linalg.lstsq(x,y,rcond=None)[0]
        assert len(x)==original['n'] and [list(s) for s in completed]==original['segments']
        np.testing.assert_allclose(dense,np.vstack([np.array(original[k]).T for k in ('A','B','b')]),rtol=1e-5,atol=1e-7)
    f=fit(x,y); val=fit(x0,y0); A=f[:3].T; B=f[3:6].T
    assert np.linalg.matrix_rank(B)==3
    model=dict(A=A.tolist(),B=B.tolist(),b=f[-1].tolist(),segments=completed,n=len(x),rank=int(np.linalg.matrix_rank(x)),design_condition=float(np.linalg.cond(x)),B_condition=float(np.linalg.cond(B)),
               fit_command_ranges=[x[:,3:6].min(0).tolist(),x[:,3:6].max(0).tolist()],holdout_model_mae=np.abs(x1@val-y1).mean(0).tolist(),holdout_persistence_mae=np.abs(x1[:,:3]-y1).mean(0).tolist(),dt=DT,window_ticks=H,correction_filter_tau_s=.10)
    save('independent_model.json' if independent else 'model.json',model); print('FIT',model,flush=True);return model

class Feedforward:
    def __init__(self,model,bounds,start):
        self.A=np.array(model['A']);self.inv=np.linalg.inv(model['B']);self.b=np.array(model['b'])
        self.bounds=np.nextafter(bounds.astype(np.float32),np.zeros(bounds.shape,np.float32))
        self.prev=deque([np.array(start)]*H,maxlen=H);self.correction=np.zeros(3);self.alpha=1-np.exp(-DT/model['correction_filter_tau_s']);self.clips=self.n=0
    def __call__(self,r):
        # Desired mean response for interval to come is the command received NOW (ZOH); no future row access.
        # Target one model period ago approximates the preceding output; no measured feedback during play.
        raw=self.inv@(r-self.A@self.prev[0]-self.b);self.prev.append(r.copy())
        self.correction+=self.alpha*(raw-r-self.correction);u=r+self.correction
        clipped=np.clip(u,*self.bounds);self.n+=1;self.clips+=int(np.any(clipped!=u));return clipped.astype(np.float32)

def evaluate(cfg,node,files,model,*,arms=ARMS,filename='results.json'):
    ck=torch.load(ev.STANDARD,weights_only=True,mmap=True,map_location='cpu'); tracker=torch.load(cfg.tracker_checkpoint_path,weights_only=True,map_location='cpu')['idm']; weights=np.asarray(ck['solver']['weights'])
    runs=[];old={arm:json.loads((ev.OUT/f'eval_long_{arm}.json').read_text()) for arm in ('oat','sttt')}
    for seed in ev.P['reset_seeds']:
        with ce._session(node,files,ev.ROOT,'cpu',None,0) as s:
            ctl=s.controller;u=ctl.updater;actor=ctl.playback; params=adapter_parameters(actor.policy);oat=u.actor_snapshot()[1].clone();assert u.tracker_sha256==ck['tracker_sha256'] and ck['deployment_gait_frequency_hz']==1.5==s.env.cfg.reward_config.gait_frequency
            assert ck['solver']['version']==208 and not s.autoreset_enabled
            ctl.freeze_for_evaluation();actor.future_transform=lambda q:q.planner_future;reset(s,actor,seed);bounds=np.asarray(s.env.cfg.commands.vel_limit)
            for block,cmd in [(ev.P['reset_prelude'],ev.P['reset_prelude']['commands_by_seed'][str(seed)]),(ev.P['common_warmup'],ev.P['common_warmup']['command'])]:
                for _ in range(block['windows']*H): assert not any(ev.step(s,np.array(cmd,np.float32),bounds))
            snap=cp._capture(s);hist=cp._playback_copy(actor);rng=torch.get_rng_state();route=ce._gerono_route(s,cfg)
            initial_physics=ev.digest(s.env.get_physics_state_snapshot())
            schedules={spec['id']:ev.schedule(spec,H) for spec in ev.P['schedules']};schedules['gerono']=np.stack([route.command_at_control_step(i) for i in range(route.total_control_steps)]).astype(np.float32)
            assert len(schedules['gerono'])==2080
            for name,targets in schedules.items():
                for arm in arms:
                    cp._restore(s,snap);torch.set_rng_state(rng);pb=cp._playback_copy(hist);s.bind_controller(pb); theta=ck['solver']['theta'] if arm=='sttt' else oat
                    u.layout.copy_to_(adapter_parameters(pb.policy),theta); ev.tracker_check(pb.policy.idm,tracker)
                    assert ev.digest(s.env.get_physics_state_snapshot())==initial_physics
                    ff=Feedforward(model,bounds,ev.P['common_warmup']['command']);rows=[];terminal=None;ticks=0;tilt=0.
                    for window in targets.reshape(-1,H,3):
                        start=ce._truth(s.env)
                        for r in window:
                            applied=ff(r) if arm in ('ff','independent') else r;ended,trunc=ev.step(s,applied,bounds);ticks+=1
                            quat=s.env.get_base_quat()[0];tilt=max(tilt,float(np.rad2deg(np.arccos(np.clip(1-2*(quat[1]**2+quat[2]**2),-1.,1.)))))
                            if ended or trunc: terminal='terminated' if ended else 'truncated';break
                        if terminal:break
                        target=ev.integrate_command_window(window,np.arange(H+1,dtype=np.int64)*20000000);measured=np.array(ce._path_delta(start,ce._truth(s.env)));e=cp.motion_difference(measured,target)
                        rows.append(dict(error=(e/PERIOD).tolist(),yaw_actual=measured[2]/PERIOD,yaw_target=target[2]/PERIOD,loss=float(.5*np.dot(weights,e**2))))
                    run=dict(arm=arm,seed=seed,schedule=name,completed=terminal is None,terminal=terminal,seconds=ticks*DT,windows=rows,tilt_max_deg=tilt,clip_fraction=ff.clips/ff.n if ff.n else None)
                    if arm in old and name!='gerono':
                        ref=next(k for k in old[arm]['runs'] if k['seed']==seed and k['schedule']==name);assert ref['windows']==len(rows) and bool(ref['terminal'])==bool(terminal)
                        np.testing.assert_allclose(np.mean(np.abs([v['error'] for v in rows]),axis=0),ref['velocity_mae'],atol=1e-6)
                    assert not any(u.update_counters().values());runs.append(run)
                print('SCORED',seed,name,[(v['arm'],v['seconds']) for v in runs[-len(arms):]],flush=True)
    save(filename,runs);return runs

def switches(rows):
    sign=0;events=[]
    for k,r in enumerate(rows):
        t=r['yaw_target'];new=1 if t>=.05 else -1 if t<=-.05 else sign
        if sign and new!=sign:events.append((k,new))
        sign=new
    return events

def report(runs,*,arms=ARMS,filename='summary.json'):
    output={}
    for group in ['unseen','mixed_steps','reverse_transitions','smooth_mixed','gerono']:
        cases={}
        for r in runs:
            if (r['schedule']!='gerono' if group=='unseen' else r['schedule']==group):cases.setdefault((r['seed'],r['schedule']),{})[r['arm']]=r
        result={}
        assert all(set(case)==set(arms) for case in cases.values())
        for arm in arms:
            complete=0;prefix=[]; full=[];lags=[];miss=0;clip=[];tilts=[];exposure=0
            for case in cases.values():
                r=case[arm];n=min(len(other['windows']) for other in case.values());rows=r['windows'][:n];prefix+=rows;complete+=r['completed'];exposure+=r['seconds'];tilts.append(r['tilt_max_deg'])
                if all(v['completed'] for v in case.values()):full+=rows
                if r['clip_fraction'] is not None:clip.append((r['clip_fraction'],r['seconds']))
                evs=switches(rows)
                for pos,(k,sign) in enumerate(evs):
                    end=evs[pos+1][0] if pos+1<len(evs) else n
                    delay=next((j-k for j in range(k,end) if sign*rows[j]['yaw_actual']>=.05),None)
                    if delay is None:miss+=1
                    else:lags.append(delay*PERIOD)
            def score(rows):return dict(n=len(rows),mae=np.mean(np.abs([r['error'] for r in rows]),axis=0).tolist(),loss=float(np.mean([r['loss'] for r in rows]))) if rows else None
            result[arm]=dict(complete=f'{complete}/{len(cases)}',prefix=score(prefix),full=score(full),successful_reversals=len(lags),unmet_reversals=miss,observed_lag_s=np.mean(lags) if lags else None,max_tilt=max(tilts),exposure_s=exposure,clip_fraction=sum(p*t for p,t in clip)/sum(t for p,t in clip) if clip else None)
            if arm in ('ff','sttt'):
                pair=[w for c in cases.values() for w in c[arm]['windows'][:min(len(c[a]['windows']) for a in ('ff','sttt'))]]
                result[arm]['matched_ff_sttt']=score(pair)
        output[group]=result
    save(filename,output);print('SUMMARY',json.dumps({g:output[g] for g in ['unseen','gerono']}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);ev.ensure_registries();cfg,node,files=configure()
    if '--independent' in sys.argv:
        model=calibrate(node,files,independent=True)
        runs=json.loads((OUT/'results.json').read_text())
        runs+=evaluate(cfg,node,files,model,arms=('independent',),filename='independent_runs.json')
        report(runs,arms=(*ARMS,'independent'),filename='four_arm_summary.json')
    else:
        model=json.loads((OUT/'model.json').read_text()) if '--reuse-calibration' in sys.argv else calibrate(node,files)
        report(evaluate(cfg,node,files,model))
