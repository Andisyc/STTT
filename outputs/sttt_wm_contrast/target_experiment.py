from pathlib import Path
import json, math
import numpy as np
import torch
from omegaconf import OmegaConf
from unilab.training import ensure_registries
from unilab.algos.torch.sttt.path_following.command_evaluation import _gerono_configuration,_session,_gerono_route,_load_check
from unilab.algos.torch.sttt.path_following.command_evaluation_probe import _capture,_restore,_physical_pair,_replay_env_actions,_same_rng,motion_difference,capture_rng
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_state,load_adapter_state

def deg(v): return math.degrees(float(v[2]))
r=Path.cwd(); out=r/'outputs/sttt_wm_contrast'; base=r/'outputs/oat_mixup_0kg_payload3kg_5s_20261204_102939'; orig={j['window_id']:j for j in map(json.loads,(base/'sttt_3kg_gerono_1lap_1p5hz_20261204_124149.windows.jsonl').read_text().splitlines())}
c=OmegaConf.load(r/'conf/sttt/calibrate_gerono.yaml'); c.policy_checkpoint='../TTT/model/mixup_0kg/student_iter_0031.pt'; c.world_model_checkpoint='outputs/planner_wm_20261127_210733/best.pt'; c.tracker_checkpoint_path=str(base/'frozen_tracker.pt'); c.deployment_gait_frequency_hz=1.5
ensure_registries(); node,files=_gerono_configuration(c,r); ids=range(8,185,16)
with _session(node,files,r,c.device,None,c.seed) as sess, (out/'target.jsonl').open('x') as f:
 ctl=sess.controller; u=ctl.updater; raw=adapter_state(u.model); h=u.window_steps; route=_gerono_route(sess,c); assert h==10
 for wid in range(max(ids)+1):
  cmds=np.stack([route.command_at_control_step(i) for i in range(wid*h,(wid+1)*h)])
  if wid not in ids:
   for row in cmds:
    sess.set_external_command(row[None,:3]); sess.step_once(); _load_check(sess,c.payload_kg)
   ctl.flush_learning(); continue
  theta=u.actor_snapshot()[1].clone(); origin=_capture(sess); rng=capture_rng(ctl.playback.policy); act=np.empty((h,*sess.env.action_space.shape),dtype=np.float32)
  window,old,new=_physical_pair(sess,cmds,theta,None,c,after_env_actions=act)
  cur=_capture(sess); post=adapter_state(u.model); newtheta=u.actor_snapshot()[1]; d=newtheta-theta; diag=ctl.last_update.diagnostics
  for k in ('window_id','seed','measured_delta','Jd','step_norm'): np.testing.assert_allclose(diag[k],orig[wid][k],rtol=1e-5,atol=1e-7)
  for prefix,tensor in [('theta',theta),('d',d)]:
   tmp=out/f'{prefix}{wid}.tmp'; torch.save(tensor.detach().cpu(),tmp); tmp.replace(out/f'{prefix}{wid}.pt')
  result={'id':wid,'seed':diag['seed'],'norm':float(d.norm()),'cmd_yaw':deg(window.command_delta),'real':deg(motion_difference(new,old)), 'wm_updates':u.wm_updates}
  for key,weights in [('base',raw),('online',post)]:
   load_adapter_state(u.model,weights); real_wm=u.probe_executed_actions(window,act,diag['seed']); sim=[]; wm=[]
   for par in (theta,newtheta):
    pose,actions=u._forecast_at(window,par,diag['seed'],jacobian=False); wm.append(pose.detach().cpu().numpy());
    with _same_rng(ctl.playback.policy,rng,None): sim.append(_replay_env_actions(sess,origin,cmds,actions,c.payload_kg))
   jd=diag['Jd'] if key=='online' else u.predict_heldout(window,theta,direction=d,seed=diag['seed'])[1]
   result[key]={'real_wm':deg(real_wm['wm_executed_actions_change']),'imag_sim':deg(motion_difference(sim[1],sim[0])),'imag_wm':deg(motion_difference(wm[1],wm[0])),'Jd':deg(jd)}
  _restore(sess,cur); print(json.dumps(result,allow_nan=False),file=f,flush=True); print('WINDOW',wid,result,flush=True)
