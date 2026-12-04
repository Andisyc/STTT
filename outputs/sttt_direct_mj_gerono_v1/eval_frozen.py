"""Run from repo root: OMP_NUM_THREADS=1 uv run --no-sync python outputs/sttt_direct_mj_gerono_v1/eval_frozen.py oat sttt
Then run the same command with `direct` after publication. No calibration or online updates here.
"""
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from unilab.training import ensure_registries
from unilab.algos.torch.distill.fada.frozen_tracker import checkpoint_digest
from unilab.algos.torch.sttt.path_following.command_evaluation import _gerono_configuration, _gerono_route, _session, _snapshot
from unilab.algos.torch.sttt.path_following.command_evaluation_probe import _capture, _restore, _playback_copy, motion_difference
from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.algos.torch.sttt.path_following.evaluation import _payload, _truth
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters
from unilab.algos.torch.sttt.world_model.sequence_collection import _path_delta

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT / 'outputs/oat_mixup_0kg_payload3kg_5s_20261204_102939'
STANDARD = BASE / 'sttt_3kg_gerono_1lap_1p5hz_20261204_124149.pt'
PROTOCOL = OUT / 'eval_protocol.json'
P = json.loads(PROTOCOL.read_text())


def digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def save(name, value):
    path = OUT / name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def schedule(spec, h):
    knots = np.array(spec['knots'])
    n = h * spec['windows_per_knot']
    t = np.arange(len(knots) * n)
    phase, f = t // n, ((t % n) / n)[:, None]
    if spec['interpolation'] == 'cyclic_smoothstep_to_next':
        f = f*f*(3-2*f)
        rows = knots[phase] + f * (knots[(phase+1) % len(knots)] - knots[phase])
    else:
        assert spec['interpolation'] == 'hold'
        rows = knots[phase]
    return rows.astype(np.float32)


def tracker_check(idm, saved):
    now = idm.state_dict()
    assert not idm.training and not any(p.requires_grad for p in idm.parameters())
    assert set(now) == set(saved) and all(torch.equal(t.cpu(), saved[k]) for k,t in now.items())


def step(s, cmd, bounds):
    assert np.all(cmd >= bounds[0]) and np.all(cmd <= bounds[1])
    s.set_external_command(cmd[None, :])
    np.testing.assert_array_equal(s.info['commands'][0, :3], cmd)
    s.step_once()
    active, _, actual = _payload(s.info)
    assert active and np.isclose(actual, P['payload_kg'], rtol=1e-6, atol=0)
    return bool(np.any(s.env.state.terminated)), bool(np.any(s.env.state.truncated))


def evidence(s, actor):
    assert actor._history_valid_mask.all() and actor._pending_reset is None
    return {'physics': digest(s.env.get_physics_state_snapshot()),
            'joints_observation_history': digest(actor._observation_history),
            'source_action_history': digest(actor._action_history), 'last_action': digest(actor.last_source_action),
            'valid_mask': digest(actor._history_valid_mask), 'torch_rng': digest(torch.get_rng_state()),
            'env_action': digest(s.info['current_actions']), 'full_command': digest(s.info['commands']),
            'observation': digest(actor.project_observation(s.obs)),
            'python_numpy_rng': hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()))).hexdigest(),
            'time_ns': _truth(s.env).timestamp_ns, 'step': s.step_count}


def summarize(rows):
    if not rows: return {'windows': 0, 'weighted_window_loss': None, 'velocity_mae': None}
    return {'windows': len(rows), 'weighted_window_loss': float(np.mean([r['weighted_loss'] for r in rows])),
            'velocity_mae': np.mean(np.abs([r['velocity_error'] for r in rows]), axis=0).tolist()}


def evaluate(arm, config, node, files, ck, tracker):
    prefix = 'eval_long'
    specs = P['schedules']
    h, dt = P['window_steps'], P['ctrl_dt']
    weights = np.asarray(ck['solver']['weights'])
    assert ck['solver']['version'] == ck['wm_updates'] == 208 and ck['deployment_gait_frequency_hz'] == P['frequency_hz']
    summary = {'arm': arm, 'protocol_sha256': checkpoint_digest(PROTOCOL), 'origins': {}, 'runs': [],
               'axis_weights': weights.tolist(), 'axes': ['vx_m_s', 'vy_m_s', 'yaw_rad_s'], 'artifacts': files}
    rows = []
    summary['short_protocol_sha256'] = None
    baseline = None if arm == 'oat' else json.loads((OUT/f'{prefix}_oat.json').read_text())
    if baseline:
        assert baseline['protocol_sha256'] == summary['protocol_sha256'] and baseline['artifacts'] == files
        assert baseline['short_protocol_sha256'] == summary['short_protocol_sha256']
    candidate = (None if arm == 'oat' else ck['solver']['theta'] if arm == 'sttt' else
                 torch.load(OUT/'direct_theta.pt', weights_only=True, map_location='cpu'))
    for seed in P['reset_seeds']:
        with _session(node, files, ROOT, 'cpu', None, P['insertion_seed']) as s:
            ctl, policy = s.controller, s.controller.playback.policy
            u, actor = ctl.updater, ctl.playback
            assert policy is u.live_policy and not s.autoreset_enabled and s.command_program is None and s.official_adapter is None
            assert u.tracker_sha256 == ck['tracker_sha256'] and u.wm_sha256 == ck['wm_sha256'] and u.contract == ck['contract']
            assert tuple(ck['solver']['names']) == u.layout.names and tuple(ck['solver']['shapes']) == u.layout.shapes
            assert tuple(ck['planner_targets']) == u.planner_targets and np.array_equal(weights, u.config.axis_weights)
            assert h == u.window_steps and dt == s.env.cfg.ctrl_dt and s.env.cfg.reward_config.gait_frequency == P['frequency_hz']
            params = adapter_parameters(policy)
            oat = u.actor_snapshot()[1]
            assert torch.equal(u.layout.flatten(params), oat) and all(not p.requires_grad for p in policy.parameters())
            assert all(torch.count_nonzero(v) == 0 for k,v in params.items() if '_B.weight' in k)
            theta = oat if candidate is None else candidate
            assert theta.dtype == oat.dtype and theta.shape == oat.shape and theta.ndim == 1 and torch.isfinite(theta).all()
            if arm != 'oat': assert not torch.equal(theta, oat)
            initial_dig, theta_dig = digest(oat), digest(theta)
            if baseline: assert initial_dig == baseline['initial_theta_sha256']
            if summary['origins']: assert summary['initial_theta_sha256'] == initial_dig and summary['theta_sha256'] == theta_dig
            summary.update(initial_theta_sha256=initial_dig, theta_sha256=theta_dig, tracker_sha256=u.tracker_sha256)
            tracker_check(policy.idm, tracker)
            ctl.freeze_for_evaluation()
            assert ctl.frozen and ctl.backlog == 0 and _snapshot(ctl) == (0,0,0,0)
            actor.future_transform = lambda q: q.planner_future
            s.bind_controller(actor)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            s.reset()
            bounds = np.asarray(s.env.cfg.commands.vel_limit)
            reset = digest(s.env.get_physics_state_snapshot())
            for block, cmd in [(P['reset_prelude'], P['reset_prelude']['commands_by_seed'][str(seed)]),
                               (P['common_warmup'], P['common_warmup']['command'])]:
                for _ in range(h * block['windows']):
                    assert not any(step(s, np.array(cmd, np.float32), bounds))
            physical, rng = _capture(s), torch.get_rng_state()
            start_hist = _playback_copy(actor)
            route = _gerono_route(s, config)
            assert route.total_control_steps == 208*h
            cal_rows = np.asarray(route.commands)[:, :3]
            for spec in specs:
                _restore(s, physical); torch.set_rng_state(rng)
                playback = _playback_copy(start_hist)
                s.bind_controller(playback)
                origin = {**evidence(s, playback), 'reset_physics': reset}
                if str(seed) in summary['origins']: assert origin == summary['origins'][str(seed)]
                summary['origins'][str(seed)] = origin
                if baseline: assert origin == baseline['origins'][str(seed)], 'unmatched physical origin, input histories, or RNG'
                u.layout.copy_to_(params, theta)
                assert torch.equal(u.layout.flatten(params), theta)
                cmd = schedule(spec, h)
                # A stronger test than checking just the 208 calibration windows: each scored window must
                # contain a command row absent from the entire Gerono table (including cyclic shifts).
                overlaps = np.isclose(cmd[:,None,:], cal_rows[None,:,:], atol=1e-6, rtol=0).all(-1).any(-1)
                assert not overlaps.reshape(-1,h).all(1).any()
                run = []
                terminal = None
                for i, window in enumerate(cmd.reshape(-1,h,3)):
                    start = _truth(s.env)
                    times = [start.timestamp_ns]
                    for tick,row in enumerate(window):
                        ended, truncated = step(s, row, bounds)
                        if ended or truncated:
                            terminal = {'terminated': ended, 'truncated': truncated, 'window': i, 'tick': tick,
                                        'scored_time_s': (i*h+tick+1)*dt, 'control_step': s.step_count}
                            break
                        times.append(int(s.env.get_sim_time_ns()))
                    if terminal is not None: break
                    assert np.all(np.diff(times) == round(dt*1e9))
                    target = integrate_command_window(window, np.array(times))
                    measured = _path_delta(start, _truth(s.env))
                    error = motion_difference(measured, target)
                    row = {'seed': seed, 'schedule': spec['id'], 'knot': i//spec['windows_per_knot'], 'window': i,
                           'command_first':window[0].tolist(), 'command_last':window[-1].tolist(),
                           'target_delta': target.tolist(), 'measured_delta': measured.tolist(),
                           'velocity_error': (error / (h*dt)).tolist(), 'weighted_loss': float(.5*np.dot(weights,error**2))}
                    run.append(row)
                assert ctl.frozen and ctl.backlog == 0 and _snapshot(ctl) == (0,0,0,0) and not any(u.update_counters().values())
                assert torch.equal(u.layout.flatten(params), theta)
                tracker_check(policy.idm, tracker)
                rows.extend(run)
                report = {'seed':seed, 'schedule':spec['id'], 'schedule_sha256':digest(cmd), **summarize(run),
                          'by_knot':[summarize([r for r in run if r['knot']==j]) for j in range(len(spec['knots']))],
                          'prescribed_windows': len(cmd)//h, 'terminal': terminal}
                summary['runs'].append(report)
                print(prefix,arm,seed,spec['id'],report['weighted_window_loss'],report['velocity_mae'],terminal,flush=True)
    assert len(set(o['physics'] for o in summary['origins'].values())) == len(P['reset_seeds'])
    failures = sum(r['terminal'] is not None for r in summary['runs'])
    summary.update(overall=summarize(rows) if not failures else None,
                   by_seed={seed:(None if any(r['terminal'] for r in summary['runs'] if r['seed']==seed) else
                                  summarize([r for r in rows if r['seed']==seed])) for seed in P['reset_seeds']},
                   by_schedule={s['id']:(None if any(r['terminal'] for r in summary['runs'] if r['schedule']==s['id']) else
                                          summarize([r for r in rows if r['schedule']==s['id']])) for s in specs},
                   terminated_or_truncated=failures, learner_updates=0, tracker_equal_checkpoint=True)
    if baseline:
        for a,b in zip(baseline['runs'],summary['runs'], strict=True):
            assert all(a[k]==b[k] for k in ('seed','schedule','schedule_sha256','prescribed_windows'))
    save(f'{prefix}_{arm}_windows.json',rows); save(f'{prefix}_{arm}.json',summary)
    print(prefix,arm,'OVERALL',summary['overall'],'terminal runs:',failures,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', choices=['oat','sttt','direct']); args=parser.parse_args()
    ensure_registries(); torch.set_num_threads(1)
    config=OmegaConf.load(ROOT/'conf/sttt/calibrate_gerono.yaml')
    config.policy_checkpoint='../TTT/model/mixup_0kg/student_iter_0031.pt'
    config.world_model_checkpoint='outputs/planner_wm_20261127_210733/best.pt'
    config.tracker_checkpoint_path=str(BASE/'frozen_tracker.pt'); config.deployment_gait_frequency_hz=P['frequency_hz']
    assert config.seed == P['insertion_seed'] and config.payload_kg == P['payload_kg'] and config.figure_eight.source == 'mixup_0kg_long'
    node,files=_gerono_configuration(config, ROOT)
    ck=torch.load(STANDARD,weights_only=True,map_location='cpu',mmap=True)
    tracker=torch.load(config.tracker_checkpoint_path,weights_only=True,map_location='cpu')['idm']
    for arm in args.arms: evaluate(arm,config,node,files,ck,tracker)
