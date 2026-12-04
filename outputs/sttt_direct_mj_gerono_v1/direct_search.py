"""Offline direct policy search. Candidate selection and local response measurements use MuJoCo only."""
import json
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from unilab.training import ensure_registries
from unilab.algos.torch.sttt.path_following import command_evaluation as ce
from unilab.algos.torch.sttt.path_following import command_evaluation_probe as cp
from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
BASE = ROOT/'outputs/oat_mixup_0kg_payload3kg_5s_20261204_102939'
REF = BASE/'sttt_3kg_gerono_1lap_1p5hz_20261204_124149.windows.jsonl'


def directions(u, theta, queries, last, rng):
    # Candidate directions imitate small command changes at the policy output. Commands
    # submitted to the physical plant NEVER change. No physical or WM derivatives here.
    obs, acts, valid, cmd = (torch.cat(t).clone() for t in zip(*queries))
    u.layout.copy_to_(u._actor, theta)
    _, action = u.rollout.policy_step(obs, acts, valid, cmd)
    proposals = []
    for axis in range(3):
        shift = torch.zeros_like(cmd)
        shift[:, axis] = .04
        with torch.no_grad():
            diff = u.rollout.policy_step(obs, acts, valid, cmd+shift)[1] - u.rollout.policy_step(obs, acts, valid, cmd-shift)[1]
        grad = torch.autograd.grad((diff*action).sum(), u._ordered_actor, retain_graph=axis<2)
        proposals.append(torch.cat([g.detach().flatten() for g in grad]))
    if last is not None:
        proposals.append(last)
    proposals.append(torch.randn(theta.shape, generator=rng))
    orth = []
    for v in proposals:
        v = v / v.norm().clamp_min(1e-20)
        for q in orth:
            v = v - (v@q)*q
        if v.norm() > 1e-4:
            orth.append(v/v.norm())
    return torch.stack(orth,1)


def main():
    torch.set_num_threads(1)
    ensure_registries()
    cfg=OmegaConf.load(ROOT/'conf/sttt/calibrate_gerono.yaml')
    cfg.policy_checkpoint='../TTT/model/mixup_0kg/student_iter_0031.pt'
    cfg.world_model_checkpoint='outputs/planner_wm_20261127_210733/best.pt'
    cfg.tracker_checkpoint_path=str(BASE/'frozen_tracker.pt'); cfg.deployment_gait_frequency_hz=1.5
    log=list(map(json.loads,REF.read_text().splitlines()))
    node,files=ce._gerono_configuration(cfg,ROOT)
    with ce._session(node,files,ROOT,'cpu',None,0) as s, (OUT/'search.jsonl').open('x') as f:
        ctl=s.controller; u=ctl.updater; ctl.freeze_for_evaluation(); h=u.window_steps
        route=ce._gerono_route(s,cfg); assert h==10 and route.total_control_steps==len(log)*h
        playback=cp._playback_copy(ctl.playback); params=adapter_parameters(playback.policy); theta=u.actor_snapshot()[1].clone(); initial=theta.clone()
        weights=np.asarray(u.config.axis_weights); rng=torch.Generator().manual_seed(7129); last=None
        assert torch.equal(initial,torch.load(ROOT/'outputs/sttt_wm_contrast/theta0.pt',weights_only=True))
        for wid,ref in enumerate(log):
            assert wid==ref['window_id']; cap=ref['step_norm']; radius=cap*.9999
            commands=np.stack([route.command_at_control_step(wid*h+i) for i in range(h)])
            target=integrate_command_window(commands,np.arange(h+1,dtype='int64')*20000000)
            np.testing.assert_allclose(target,ref['command_delta'],atol=1e-7)
            origin=cp._capture(s); history=cp._playback_copy(playback); policy_rng=cp.capture_rng(playback.policy); queries=[]
            def query(q):
                queries.append(tuple(t.detach().clone() for t in (q.observation_history,q.action_history,q.history_valid_mask,q.command)))
                return q.planner_future
            def walk(pb):
                s.bind_controller(pb); start=ce._truth(s.env)
                for row in commands:
                    s.set_external_command(row[None,:]); s.step_once(); ce._load_check(s,cfg.payload_kg)
                return np.asarray(ce._path_delta(start,ce._truth(s.env)),dtype=float)
            playback.future_transform=query
            old=walk(playback); playback.future_transform=lambda q:q.planner_future
            current=cp._capture(s); cand=[]
            def loss(y): return float(.5*np.dot(weights,cp.motion_difference(y,target)**2))
            def trial(label,step):
                p=theta+step; used=float((p-theta).norm()); assert used <= cap+1e-8
                cp._restore(s,origin); u.layout.copy_to_(params,p)
                with cp._same_rng(playback.policy,policy_rng,None):
                    y=walk(cp._playback_copy(history))
                cand.append((loss(y),p,label,y,used)); return y
            zero=trial('noop',torch.zeros_like(theta)); np.testing.assert_allclose(zero,old,atol=1e-7,rtol=1e-5)
            if wid==0: np.testing.assert_allclose(old,ref['measured_delta'],atol=1e-7,rtol=1e-5)
            Q=directions(u,theta,queries,last,rng); cols=[]
            for i,q in enumerate(Q.T):
                yp=trial(f'+{i}',radius*q); ym=trial(f'-{i}',-radius*q)
                cols.append(cp.motion_difference(yp,ym)/2)
            # A joint physical response estimate in this subspace. Score the proposed
            # combination in MuJoCo as well; an unverified linear estimate never wins.
            C=np.stack(cols,axis=1); Cw=weights[:,None]**.5*C
            z=np.linalg.lstsq(Cw, weights**.5*cp.motion_difference(target,old),rcond=1e-4)[0]; z/=max(1.,np.linalg.norm(z))
            d=radius*(Q@torch.as_tensor(z,dtype=Q.dtype)); trial('combined',d); trial('half',d*.5)
            best,p,label,y,used=min(cand,key=lambda c:c[0]); last=(p-theta).clone() if used else last; theta=p
            # The actual advancing transition is the original unmodified policy's window,
            # exactly as in STTT. The selected update first acts on the NEXT window.
            cp._restore(s,current); s.bind_controller(playback); u.layout.copy_to_(params,theta)
            assert best<=loss(old)+1e-9 and u.wm_updates==0 and ctl.admitted_windows==0
            result=dict(wid=wid,cap=cap,norm=used,selected=label,old=old.tolist(),selected_y=y.tolist(),target=target.tolist(),base_loss=loss(old),selected_loss=best,extra_rollouts=len(cand),candidate_loss={c[2]:c[0] for c in cand})
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
            if wid%32==31: print('WINDOWS',wid+1,flush=True)
        assert u.wm_updates==0 and ctl.updated_windows==0
        tmp=OUT/'direct_theta.tmp'; torch.save(theta.detach().cpu(),tmp); tmp.replace(OUT/'direct_theta.pt'); print('DONE',len(log),float((theta-initial).norm()),flush=True)
if __name__=='__main__': main()
