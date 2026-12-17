"""Offline W42 comparison: identical factual warmup, two measured-branch loss variants."""
from __future__ import annotations

import copy
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from omegaconf import OmegaConf

import calibrate_randomized_wm as cal
from unilab.algos.torch.distill.fada.frozen_tracker import bind_frozen_tracker, checkpoint_digest
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_losses import identification_loss, paired_step_motion_loss, rolling_command_action_loss
from unilab.algos.torch.sttt.path_following.pretraining import load_rollout
from unilab.algos.torch.sttt.world_model.checkpoint import load_world_model
from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater, CommandOnlineConfig, CommandStart, CommandWindow, TimedPelvisPose, adapter_parameters
from unilab.algos.torch.sttt.world_model.randomized_response import closed_loop_segments

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'outputs/gerono/randomized_wm'
SEED = 1008


def window(row):
    def pose(p):
        mat = p['navigation_from_pelvis']
        return TimedPelvisPose(**{**p, 'navigation_from_pelvis': None if mat is None else mat.numpy()})
    return CommandWindow(**{**row, **{k: row[k].numpy() for k in ('command_delta', 'measured_delta', 'segment_measured', 'segment_targets')},
                            'sequence': {k: v.numpy() for k, v in row['sequence'].items()}, 'start': CommandStart(**row['start']),
                            'start_pose': pose(row['start_pose']), 'end_pose': pose(row['end_pose'])})


def learner(checkpoints):
    p = {k: Path(v['path']) for k, v in checkpoints.items()}
    wm = load_world_model(p['wm'], device='cpu'); proto = load_rollout(wm, p['policy']); src = wm.contract['source']
    rollout = PlannerTrackerRollout(wm.model, proto.policy, replace(proto.profile, gait_frequency=1.5), src['preprocessing'],
                                   **{k: src[k] for k in ('target_joint_names', 'target_default_joint_angles', 'target_action_scale')})
    bind_frozen_tracker(rollout.policy.get_submodule('idm'), p['tracker'], src['checkpoint_sha256'])
    _, settings = cal.paired_planner(ROOT)
    cfg = OmegaConf.load(ROOT / cal.SOURCE / 'logs/calibration_config/.hydra/config.yaml')
    node, _ = cal._gerono_configuration(cfg, ROOT)
    defaults = OmegaConf.load(ROOT / node.path_following.learning_config_path)
    raw = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.merge(defaults, node.path_following.learning), resolve=True))['online']
    overrides = cast(dict[str, Any], OmegaConf.to_container(settings, resolve=True))
    keys = {f.name for f in fields(CommandOnlineConfig)}
    raw.update({k: v for k, v in overrides.items() if k in keys})
    raw['wm_ensemble_size'] = 1
    return CommandLoRAUpdater(wm, rollout, CommandOnlineConfig.from_mapping(raw), wm_sha256=checkpoint_digest(p['wm']), tracker_sha256=checkpoint_digest(p['tracker']))


def branch(u, rows):
    windows = [window(r) for r in rows]; frames = [u._identification_batch(w) for w in windows]
    batch = {}
    for k in frames[0]:
        pieces = [b[k] for b in frames]
        if k in ('observations', 'is_first'):
            pieces = [v[:, :-1] for v in pieces[:-1]] + pieces[-1:]
        elif k in ('window_start', 'window_end'):
            pieces = [v + 10*i for i, v in enumerate(pieces)]
        batch[k] = torch.cat(pieces, 1)
    assert batch['actions'].shape[1] == 40 and batch['motion_valid'].all() and not batch['terminal'].any()
    policy_rollout = copy.copy(u.rollout); policy_rollout.policy = copy.deepcopy(u.rollout.policy)
    u.layout.copy_to_(adapter_parameters(policy_rollout.policy), rows[0]['theta_exec'])
    return windows[0].start, batch, policy_rollout


def objective(u, arm):
    start, batch, rollout = arm; gen = u._generator(SEED)
    init = rollout.encode_command_start(**{k: getattr(start, k) for k in ('observation_history', 'action_history', 'history_valid_mask', 'command', 'ego_motion', 'ego_valid', 'ego_age_s')}, generator=gen)
    out = identification_loss(rollout.model, init.latent, batch, xy_tolerance_m=u.config.motion_xy_tolerance_m,
                              yaw_tolerance_rad=u.config.motion_yaw_tolerance_rad, generator=gen, supervise_step_motion=True, expose_step_residual=True)
    action = rolling_command_action_loss(rollout, init, batch, out)['action_loss']
    return out, out['body_loss'] + out['motion_loss'] + u.config.action_weight * action


def main():
    torch.set_num_threads(1); torch.manual_seed(0)
    ref = json.loads((D/'offline_w42_matched_closed_loop_backtrack_loo.json').read_text()); folders = ref['folders']
    def load(i, group): return torch.load(D/folders[i]/f'group{group}.pt', weights_only=True)
    packs = [load(i, 1) for i in range(3)]; clips = [p['clips'][0] for p in packs]; first = clips[0][0]
    for clip in clips:
        assert [r['window_id'] for r in clip] == ref['windows']
        assert all(torch.equal(v, clip[0]['start'][k]) for k, v in first['start'].items())
        torch.testing.assert_close(first['start_pose']['navigation_from_pelvis'], clip[0]['start_pose']['navigation_from_pelvis'], rtol=0, atol=0)
        for row, other in zip(clips[0], clip, strict=True):
            for k in ('commands','timestamps_ns'): assert torch.equal(row['sequence'][k], other['sequence'][k])
            assert torch.equal(clip[0]['theta_exec'], other['theta_exec'])
    u = learner(json.loads((D/folders[0]/'result.json').read_text())['checkpoints']); n = 0
    for clip in load(0, 0)['clips']:
        for row in clip:
            assert row['window_id'] < 42
            u.fit_factual_window(window(row), seed=u.config.rollout_seed + u.wm_updates); n += 1
    assert n == ref['factual_windows']
    arms = [branch(u, clip) for clip in clips]; starts = tuple(map(window, clips[0])); base = first['theta_exec']
    candidates = [packs[0]['base'] - .5*packs[0]['direction'], clips[1][0]['theta_exec'], clips[2][0]['theta_exec']]
    truth = np.asarray(ref['truth_mm']); weights = list(u._wm.values()); saved = [p.detach().clone() for p in weights]
    optimizer = u.model_optimizer; opt0 = copy.deepcopy(optimizer.state_dict())
    @torch.no_grad()
    def predictions():
        old = closed_loop_segments(u, starts, base, SEED)[:, 0]
        return np.stack([((closed_loop_segments(u, starts, theta, SEED)[:, 0]-old)*1000).double().numpy() for theta in candidates])
    pre = predictions(); np.testing.assert_allclose(pre, ref['before_mm'], rtol=0, atol=2e-5)
    results = []
    for held, train in [(0, [1,2]), (1, [2]), (2, [1])]:
        for mode in ('absolute','contrast'):
            with torch.no_grad():
                for p, v in zip(weights, saved, strict=True): p.copy_(v)
            optimizer.load_state_dict(copy.deepcopy(opt0)); optimizer.zero_grad(set_to_none=True)
            a, a_rest = objective(u, arms[0]); losses = []
            for j in train:
                b, b_rest = objective(u, arms[j]); step = (.5*(a['step_motion_loss'] + b['step_motion_loss']) if mode == 'absolute' else paired_step_motion_loss(a,b))
                losses.append(.5*(a_rest + b_rest) + step)
            torch.stack(losses).mean().backward(); torch.nn.utils.clip_grad_norm_(weights, u.config.max_grad_norm, error_if_nonfinite=True); optimizer.step()
            after = predictions(); rm = np.sqrt(np.mean((after-truth)**2,axis=1))
            results.append(dict(held='ABC'[held], training=['ABC'[j] for j in train], mode=mode, heldout_rmse_mm=float(rm[held]), training_rmse_mm=float(np.sqrt(np.mean((after[train]-truth[train])**2))), predicted_mm=after.tolist()))
            print(results[-1]['held'], mode, rm, flush=True)
    path = D/'offline_w42_paired_step_loss_comparison.json'
    path.write_text(json.dumps(dict(windows=ref['windows'], folders=folders, seed=SEED, factual_warmup=n, steps=1, measured_mm=truth.tolist(), initial_mm=pre.tolist(), results=results), indent=2, allow_nan=False)+'\n'); print(path)


if __name__ == '__main__': main()
