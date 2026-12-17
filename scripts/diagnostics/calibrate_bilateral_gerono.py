"""Two continuous Gerono laps with bilateral path-error replay. No baseline retraining."""
import argparse
import copy
import fcntl
import json
import sys
import time
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.sttt.path_following.bilateral_path_solver import BilateralPathSolver
from unilab.algos.torch.sttt.path_following.forward_history_bias import ForwardHistoryBias

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/gerono/reference_native08_20261212_045316'
sys.path.insert(0, str(BASE))
import experiment as baseline  # pinned 270-degree command stream and frozen evaluator


def train(out):
    torch.set_num_threads(1)
    baseline.ensure_registries()
    node, files = baseline.ev._gerono_configuration(baseline.cfg, ROOT)
    _, opts = baseline.paired_planner(ROOT)
    for key in fields(baseline.CommandOnlineConfig):
        if key.name in opts:
            OmegaConf.update(node, 'path_following.learning.online.' + key.name, opts[key.name], force_add=True)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    node.demo.figure_eight.source = 'gerono_reference'
    assert files == json.loads((BASE / 'preflight.json').read_text())['base_files']
    assert not node.path_following.get('resume_checkpoint_path') and not node.demo.figure_eight.enabled
    with ExitStack() as stack:
        with open('/tmp/sttt_session_create.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            s = stack.enter_context(baseline.ev._session(node, files, ROOT, 'cpu', None, 0))
        c = s.controller
        u = c.updater
        assert s.command_program is None and u.config.algorithm == 'anchored' and u.window_steps == 10
        assert u.wm_updates == u.solver.version == 0 and u.wm_ensemble is None and u.wm_pool is None
        assert torch.equal(u.solver.theta, torch.load(BASE / 'v0_planner.pt', weights_only=True))
        state = s.physics_state()[0]
        assert np.array_equal(state, np.load(BASE / 'initial_phys.npy'))
        np.save(out / 'initial_phys.npy', state)
        ego = ForwardHistoryBias(copy.deepcopy(u.model))
        u.solver = BilateralPathSolver(u, opts)
        log = stack.enter_context((out / 'windows.jsonl').open('x'))
        raw = np.empty((2 * len(baseline.cmd) + 1, 3)); raw[0] = 0.
        def on_update(w, result):
            n = c.processed_windows
            assert n == w.window_id + 1 == u.wm_updates
            i = 10 * (n - 1) % len(baseline.cmd)
            np.testing.assert_allclose(w.sequence['commands'][:, :3], baseline.cmd[i:i+10], rtol=0, atol=1e-7)
            if n <= 104:
                assert u.solver.version == 0
            row = dict(result.diagnostics, absolute_forward=ego.observe(u, w))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if n in {100, 208, 416}:
                baseline.save(dict(window=n, version=u.solver.version, planner=u.solver.theta.detach().cpu(),
                                   wm_updates=n, wm=u.model.state_dict()), out / f'W{n}.pt')
            if n % 26 == 0 or n == 100:
                print(f'W{n}: actor v{u.solver.version}, elapsed {time.monotonic()-started:.1f}s', flush=True)
        c.on_update = on_update
        started = time.monotonic()
        for i in range(2 * len(baseline.cmd)):
            s.set_external_command(baseline.cmd[i % len(baseline.cmd)][None]); s.step_once()
            baseline.ev._load_check(s, 3.)
            m = baseline.ev._truth(s.env).navigation_from_pelvis
            raw[i+1] = m[0,3], m[1,3], np.arctan2(m[1,0], m[0,0])
            if c.collector.at_boundary and c.backlog:
                c.flush_learning()
        assert c.processed_windows == u.wm_updates == 416 and u.solver.version > 0
        np.save(out / 'online_poses.npy', raw)


def evaluate(out, mode):
    """Record the frozen episode actually observed, including an incomplete lap."""
    torch.set_num_threads(1)
    baseline.ensure_registries()
    node, files = baseline.ev._gerono_configuration(baseline.cfg, ROOT)
    _, opts = baseline.paired_planner(ROOT)
    for key in fields(baseline.CommandOnlineConfig):
        if key.name in opts:
            OmegaConf.update(node, 'path_following.learning.online.' + key.name, opts[key.name], force_add=True)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    node.demo.figure_eight.source = 'gerono_reference'
    with ExitStack() as stack:
        with open('/tmp/sttt_session_create.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            s = stack.enter_context(baseline.ev._session(node, files, ROOT, 'cpu', None, 0))
        c = s.controller
        u = c.updater
        c.freeze_for_evaluation()
        snap = torch.load(out / f'{mode}.pt', weights_only=True, map_location='cpu')
        u.model.load_state_dict(snap['wm'], strict=True)
        u.layout.copy_to_(u._live_actor, snap['planner'])
        c.playback.future_transform = lambda q: q.planner_future
        s.bind_controller(c.playback)
        assert np.array_equal(s.physics_state()[0], np.load(out / 'initial_phys.npy'))
        p = [(0., 0., 0.)]
        frames, deltas = [], []
        prev = baseline.ev._truth(s.env)
        terminated = truncated = False
        with torch.inference_mode():
            for i, cmd in enumerate(baseline.cmd):
                if i % 4 == 0:
                    frames.append(s.physics_state()[0].copy())
                s.set_external_command(cmd[None])
                s.step_once()
                st = s.env.state
                terminated, truncated = bool(np.any(st.terminated)), bool(np.any(st.truncated))
                if terminated or truncated:
                    break  # do not count the simulator's reset pose as a step
                baseline.ev._load_check(s, 3.)
                cur = baseline.ev._truth(s.env)
                mat = cur.navigation_from_pelvis
                p.append((mat[0, 3], mat[1, 3], np.arctan2(mat[1, 0], mat[0, 0])))
                deltas.append(baseline.ev._path_delta(prev, cur))
                prev = cur
        complete = len(deltas) == len(baseline.cmd)
        if complete:
            frames.append(s.physics_state()[0].copy())
        assert u.wm_updates == c.updated_windows == 0 and torch.equal(u.layout.flatten(u._live_actor), snap['planner'])
    poses = np.array(p)
    ref = np.c_[baseline.ref.real, baseline.ref.imag]
    e2 = ((poses[:, :2] - ref[:len(poses)])**2).sum(1)
    yaw = np.diff(np.unwrap(poses[:, 2]))
    delta = np.asarray(deltas).reshape(-1, 3)
    h = baseline.H
    halves = [(a, a+h) for a in (0, h) if len(delta) >= a+h]
    np.savez(out / f'{mode}.npz', pose=poses, ref=ref, delta=delta, phys=np.asarray(frames))
    data = dict(label=mode, version=snap['version'], completed_lap=complete,
                time_s=len(delta)*baseline.dt, terminated=terminated, truncated=truncated,
                xy_rmse_m=float(e2.mean()**.5) if complete else None,
                observed_xy_rmse_m=float(e2.mean()**.5),
                end_m=float(np.linalg.norm(poses[-1, :2])) if complete else None,
                half_xy_rmse_m=[float(e2[a+1:b+1].mean()**.5) for a,b in halves],
                yaw_deg=[float(np.rad2deg(yaw[a:b].sum())) for a,b in halves],
                forward_m=[float(delta[a:b,0].sum()) for a,b in halves])
    (out / f'{mode}.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('mode', choices=('train', 'W208', 'W416'))
    a = p.parse_args()
    if a.mode == 'train':
        train(a.out.resolve())
    else:
        evaluate(a.out.resolve(), a.mode)
