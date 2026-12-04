from __future__ import annotations
import hashlib, json, time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from omegaconf import OmegaConf
from unilab.training import ensure_registries
from unilab.algos.torch.distill.fada.frozen_tracker import FORMAT, checkpoint_digest
from unilab.algos.torch.sttt.path_following import command_evaluation as ce
from unilab.algos.torch.sttt.path_following import command_evaluation_probe as cp
from unilab.algos.torch.sttt.path_following.latent_rollout import _frozen_model
from unilab.algos.torch.sttt.world_model.motion import motion_prefix

ROOT=Path.cwd(); OUT=ROOT/'outputs/sttt_wm_contrast'; OUT.mkdir(exist_ok=True)
SRC=(ROOT/'../TTT/model/mixup_0kg/student_iter_0031.pt').resolve(strict=True)
WM=(ROOT/'outputs/planner_wm_20261127_210733/best.pt').resolve(strict=True)
LOG=ROOT/'outputs/oat_mixup_0kg_payload3kg_5s_20261204_102939/sttt_3kg_gerono_1lap_1p5hz_20261204_124149.windows.jsonl'
IDS=tuple(range(8,185,16)); logs={r['window_id']:r for r in map(json.loads,LOG.read_text().splitlines())}; H=10

def digest(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def wait_tensor(p):
    deadline=time.monotonic()+900
    while not p.is_file():
        if time.monotonic()>deadline:raise TimeoutError(f'missing atomic direction {p}')
        time.sleep(.5)
    v=torch.load(p,map_location='cpu',weights_only=True);assert v.dtype==torch.float32 and v.ndim==1 and torch.isfinite(v).all();return v

@torch.no_grad()
def replay_wm(u,w,action_pair,seed):
    histories,ego=u._history(w);rng=u._generator(seed)
    start=u.rollout.encode_command_start(*histories,w.start.command,**ego,generator=rng);draws=rng.get_state();out=[]
    with _frozen_model(u.model):
        for sequence in action_pair:
            latent=start.latent;rng.set_state(draws);motions=[]
            for a in torch.as_tensor(sequence,device=u.rollout.device,dtype=u.rollout.dtype)[:,None].unbind():
                motions.append(u.model.motion(latent,a));latent,_=u.model.prior(latent,a,generator=rng)
            out.append(motion_prefix(torch.stack(motions,1))[0,-1].numpy())
    return out

def main():
    torch.set_num_threads(1);ensure_registries();ref=torch.load(SRC,map_location='cpu',weights_only=True);idm=ref['idm_state_dict'];idm_sha=ref['idm_sha256'];del ref
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f'); output=OUT/f'nominal_{stamp}.jsonl';print('output',output,flush=True)
    with TemporaryDirectory(prefix='sttt_nominal_') as td:
        tracker=Path(td)/'source_idm.pt';source_sha=checkpoint_digest(SRC)
        torch.save(dict(format=FORMAT,source_checkpoint_sha256=source_sha,idm=idm),tracker)
        cfg=OmegaConf.load(ROOT/'conf/sttt/calibrate_gerono.yaml');cfg.policy_checkpoint=str(SRC);cfg.world_model_checkpoint=str(WM);cfg.tracker_checkpoint_path=str(tracker);cfg.payload_kg=0.;cfg.deployment_gait_frequency_hz=1.5
        node,files=ce._gerono_configuration(cfg,ROOT);node.env.runtime_payload.enabled=False
        checks={'ticks_checked':0,'minimum_pelvis_z_m':10.,'maximum_tilt_deg':0.}
        def check(s,mass):
            assert mass==0. and ce._payload(s.info)==(False,False,0.)
            assert not np.any(s.env.state.terminated) and not np.any(s.env.state.truncated)
            checks['ticks_checked']+=1; pos=s.env.get_base_pos()[0]; quat=s.env.get_base_quat()[0]
            checks['minimum_pelvis_z_m']=min(checks['minimum_pelvis_z_m'],float(pos[2])); checks['maximum_tilt_deg']=max(checks['maximum_tilt_deg'],float(np.rad2deg(np.arccos(np.clip(1.-2*(quat[1]**2+quat[2]**2),-1.,1.)))))
        with patch.object(ce,'_load_check',check),ce._session(node,files,ROOT,'cpu',None,0) as s:
            ctl=s.controller;u=ctl.updater;assert u.window_steps==H;ctl.freeze_for_evaluation()
            for live in (u.live_policy.idm,u.policy.idm):
                bound=live.state_dict();assert set(bound)==set(idm) and all(torch.equal(bound[k],a) for k,a in idm.items())
            assert float(s.env.cfg.reward_config.gait_frequency)==1.5;route=ce._gerono_route(s,cfg);before=u.actor_snapshot()[1];assert torch.equal(before,u.solver.theta)
            assert all(torch.count_nonzero(p)==0 for n,p in u._actor.items() if n.endswith('_B.weight')) and all(torch.count_nonzero(p)==0 for n,p in u._wm.items() if n.endswith('_B.weight'))
            trajectory_step=0;rows=[]
            manifest={'names':list(u.layout.names),'shapes':[list(x) for x in u.layout.shapes]}; basis={'theta_initial_sha256':digest(before),'manifest_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),'semantics':'source policy (native seeded LoRA A; B=0), fixed at every window'}
            files_identity={'source':str(SRC),'source_sha256':source_sha,'idm_state_dict_checkpoint_hash':idm_sha,'source_idm_num_tensors_equal':len(idm),'wm':str(WM),'wm_sha256':u.wm_sha256}
            print('ready',basis,flush=True)
            with output.open('x') as out:
                original_basis=wait_tensor(OUT/'theta0.pt');assert torch.equal(before,original_basis),'different LoRA initial basis';basis['exact_match_3kg_initial_theta']=True
                for wid in IDS:
                    start=wid*H
                    for t in range(trajectory_step,start):
                        s.set_external_command(route.command_at_control_step(t)[None,:]);s.step_once();check(s,0.)
                    dpath=OUT/f'd{wid}.pt';d=wait_tensor(dpath);t3=wait_tensor(OUT/f'theta{wid}.pt');assert d.shape==before.shape==t3.shape
                    prior_norms=sum(logs[i]['step_norm'] for i in range(wid));diff=(t3-before).norm().item();assert diff <= prior_norms+1e-5,(wid,diff,prior_norms)
                    assert np.isclose(d.norm().item(),logs[wid]['step_norm'],rtol=1e-4,atol=1e-7);after=before+d;torch.testing.assert_close(after-before,d,rtol=0,atol=1.5e-8)
                    origin=cp._capture(s);ph_rng=cp.capture_rng(ctl.policy);commands=np.stack([route.command_at_control_step(i) for i in range(start,start+H)]);real_new=np.empty((H,*s.env.action_space.shape),np.float32)
                    w,old,new=cp._physical_pair(s,commands,before,after,cfg,after_env_actions=real_new)
                    assert w.window_id==wid and w.actor_version==0 and torch.equal(w.theta_exec,before);trajectory_step=start+H;current=cp._capture(s)
                    assert [int(i) for i in w.sequence['timestamps_ns'][[0,-1]]]==[logs[wid]['start_ns'],logs[wid]['end_ns']]
                    seed=logs[wid]['seed'];wmposes,wmacts=zip(*(u._forecast_at(w,theta,seed,jacobian=False) for theta in (before,after)))
                    realacts=(w.sequence['actions'],real_new); real_wm=replay_wm(u,w,realacts,seed);closed=replay_wm(u,w,wmacts,seed)
                    for pred,rx in zip(wmposes,closed):np.testing.assert_allclose(pred.numpy(),rx,atol=1e-7,rtol=1e-5)
                    imag_sim=[]
                    try:
                        for actions,expected,imagined in zip(realacts,(old,new),wmacts):
                            with cp._same_rng(ctl.policy,ph_rng,None):
                                control=cp._replay_env_actions(s,origin,commands,actions,0.);np.testing.assert_allclose(control,expected,atol=1e-7,rtol=1e-5)
                            with cp._same_rng(ctl.policy,ph_rng,None):imag_sim.append(cp._replay_env_actions(s,origin,commands,imagined,0.))
                    finally:cp._restore(s,current)
                    nominal_jpose,jd=u.predict_heldout(w,before,direction=d,seed=seed);torch.testing.assert_close(nominal_jpose,wmposes[0],atol=2e-6,rtol=1e-4)
                    assert u.update_counters()=={'wm_updates':0,'planner_updates':0} and ctl.admitted_windows==ctl.updated_windows==ctl.backlog==0
                    cells={'real':(old,new),'imag_sim':imag_sim,'imag_wm':closed,'real_wm':real_wm}
                    yaw={k:float(np.rad2deg(cp.motion_difference(b,a)[2])) for k,(a,b) in cells.items()};endpoints={k:[float(np.rad2deg(float(x[2]))) for x in pair] for k,pair in cells.items()}
                    row=dict(arm='nominal',window_id=wid,seed=seed,session_seed=0,H=H,ctrl_dt=.02,start_ns=int(w.sequence['timestamps_ns'][0]),end_ns=int(w.sequence['timestamps_ns'][-1]),**yaw,Jd_deg=float(torch.rad2deg(jd[2])),yaw_unit='degrees; signed change new minus old',old_new_yaw_deg=endpoints,d_norm=float(d.norm()),applied_d_norm=float((after-before).norm()),d_sha256=digest(d),d_path=dpath.name,direction_scale=1.,basis=basis,theta3kg_old_minus_nominal_norm=diff,prior_3kg_steps_sum_norm=prior_norms,physical_valid=True,payload_active=False,payload_kg=0.,clock_hz=1.5,figure_eight_source=cfg.figure_eight.source,wm_fit_count=0,planner_fit_count=0,identities=files_identity,cumulative_checks=checks.copy(),real_action_delta_rms=float(np.sqrt(np.mean((real_new-realacts[0])**2))),wm_action_delta_rms=float((wmacts[1]-wmacts[0]).square().mean().sqrt()))
                    rows.append(row);print(json.dumps(row,allow_nan=False),file=out,flush=True);print(wid,yaw,'Jd_deg',row['Jd_deg'],flush=True)
                assert len(rows)==len(IDS)
                print('MAE', {k:np.mean([abs(r[k]-r['real']) for r in rows]) for k in ('imag_sim','imag_wm','real_wm','Jd_deg')},'mean_abs_real',np.mean([abs(r['real']) for r in rows]),checks,flush=True)
if __name__=='__main__':main()
