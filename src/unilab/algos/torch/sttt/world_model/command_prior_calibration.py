"""Measure a fresh ensemble's prior on recorded nominal trajectories; no physics or optimizer steps."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import torch

from unilab.algos.torch.distill.fada.frozen_tracker import checkpoint_digest

from .action_supervision import build_policy_start_history
from .checkpoint import load_world_model
from .command_wm_ensemble import CommandWMEnsemble, prior_in_band
from .nominal_data import inspect_nominal_capture
from .pretraining_data import PretrainingSequenceSampler


def _identity(wm_path, cfg):
    return dict(format='sttt_nominal_prior_v1', wm_sha256=checkpoint_digest(Path(wm_path)),
                members=cfg.wm_ensemble_size, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                seed=cfg.rollout_seed, xy_tolerance_m=cfg.motion_xy_tolerance_m,
                yaw_tolerance_rad=cfg.motion_yaw_tolerance_rad)


def resolve_prior_scale(wm_path, cfg):
    if cfg.wm_prior_scale is not None:
        return cfg.wm_prior_scale
    path = Path(wm_path).with_suffix('.prior.json')
    if not path.is_file():
        raise FileNotFoundError(f'缺少 0 kg WM 集成标定结果 {path}；请用 scripts/calibrate_sttt_wm_prior.py '
                                '对预训练时的标称记录做一次离线标定，无需启动仿真。')
    report = json.loads(path.read_text())
    if report['identity'] != _identity(wm_path, cfg):
        raise ValueError('nominal prior report differs from the requested checkpoint or ensemble')
    scale = report['prior_scale']
    # Re-evaluate the measured ratios: older reports used a different acceptance rule.
    if not (math.isfinite(scale) and scale > 0 and prior_in_band(report['tolerance_ratio'])):
        raise ValueError(f'nominal prior failed geometric-mean or individual-axis bounds: {path}')
    return scale


@torch.no_grad()
def calibrate_nominal_prior(wm_path, policy_path, captures, cfg, *, windows=8) -> dict[str, Any]:
    from ..path_following.pretraining import load_rollout
    from .nominal_response import FrozenResponseProbe

    if windows < 1 or not captures:
        raise ValueError('supply nominal capture directories and a positive number of windows')
    for directory in captures:
        _, excluded = inspect_nominal_capture(directory)
        if excluded is not None:
            raise ValueError(f'not a nominal capture: {directory}: {excluded}')
    sampler = PretrainingSequenceSampler(captures, rollout_windows=1, include_source_history=True)
    loaded = load_world_model(wm_path, expected_contract=sampler.contract)
    rollout = load_rollout(loaded, policy_path)
    ens = CommandWMEnsemble(loaded.model, members=cfg.wm_ensemble_size, rank=cfg.lora_rank,
                            alpha=cfg.lora_alpha, seed=cfg.rollout_seed)
    identity = _identity(wm_path, cfg)
    probe = FrozenResponseProbe(rollout, cfg, cfg.rollout_seed,
        source_sha256=loaded.contract['source']['checkpoint_sha256'], wm_sha256=identity['wm_sha256'])
    # Deterministic coverage of the archive without loading it into memory. Exclude padded tails.
    indices = torch.linspace(0, sampler.num_starts - 1, min(2 * windows, sampler.num_starts)).long().unique()
    candidates = sampler.sample_indices(indices.tolist())
    valid = candidates.transition_mask.all(1).nonzero().flatten()
    if not len(valid):
        raise ValueError('no complete physical window in the selected nominal capture')
    chosen = valid[torch.linspace(0, len(valid) - 1, min(windows, len(valid))).long()]
    batch = sampler.sample_indices(indices[chosen].tolist())
    observations, actions, mask = build_policy_start_history(batch, rollout)
    args = (observations, actions, mask, batch.sequence['commands'])
    ego = {key: torch.cat((getattr(batch, 'history_' + key), batch.sequence[key][:, :1]), 1)
           for key in ('ego_motion', 'ego_valid', 'ego_age_s')}
    phases = batch.sequence['observations'][:, :-1, 64:66] if rollout.spec.family == 'legacy' else None
    members = [copy.copy(rollout) for _ in ens.models]
    for member, model in zip(members, ens.models, strict=True):
        member.model = model

    def predict(i):
        return members[i].run_command_window(*args, **ego, source_phases=phases,
            generator=torch.Generator(device=rollout.device).manual_seed(cfg.rollout_seed)).window_displacement

    report = ens.calibrate(predict, xy_tolerance_m=cfg.motion_xy_tolerance_m,
                           yaw_tolerance_rad=cfg.motion_yaw_tolerance_rad)
    before = torch.stack([predict(i) for i in range(len(members))])
    direction = probe.direction(cfg.rollout_seed + 1)
    try:
        probe.layout.copy_to_(probe.parameters, probe.before + direction)
        paired = torch.stack([predict(i) for i in range(len(members))]) - before
    finally:
        probe.layout.copy_to_(probe.parameters, probe.before)
    return dict(report, identity=identity, origins=batch.origins,
                direction_norm=float(direction.norm()), response_delta_mean=paired.mean((0, 1)).tolist(),
                response_delta_std=paired.var(0, unbiased=False).mean(0).sqrt().tolist())
