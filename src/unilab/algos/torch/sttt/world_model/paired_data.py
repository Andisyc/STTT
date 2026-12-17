"""0 kg experiment: split whole parent trajectories before sampling their counterfactuals."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from unilab.algos.torch.distill.fada.frozen_tracker import checkpoint_digest as digest

from .motion import window_motion
from .paired_capture import collect_forks
from .pretraining_data import PretrainingBatch


def _read_split(folder, shards, split):
    parts = []
    for name, identity in shards.items():
        if identity['split'] != split:
            continue
        path = folder / name
        if digest(path) != identity['sha256']:
            raise ValueError(f'changed capture file: {path}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        if len(data['origin']) != 18 * identity['tracks']:
            raise ValueError(f'incomplete parent trajectories: {path}')
        parts.append(data)
    rows = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    if not bool(rows['valid'].all()) or not bool(rows['ego_valid'].all()):
        raise ValueError('physical warmup must precede the entire 30-frame input history')
    if any(not bool(v.isfinite().all()) for v in rows.values() if v.is_floating_point()):
        raise ValueError('nonfinite fork data')
    if not bool((rows['origin'].unique(return_counts=True)[1] == 3).all()):
        raise ValueError('each physical start must have exactly three alternatives')
    return rows


def _histories(rows):
    return {hashlib.sha256(row.numpy().tobytes()).digest() for row in rows['obs']}


def prepare_forks(root: Path, policy: Path, wm: Path, output: Path, seed: int, settings):
    """Workers own disjoint whole tracks; verified archives can be reused without physics replay."""
    counts = {'train': settings.train_tracks, 'holdout': settings.holdout_tracks}
    identity = dict(policy_sha256=digest(policy), wm_sha256=digest(wm), seed=seed, tracks=counts,
                    ctrl_dt=.02, gait_hz=1.5, payload_kg=0., horizon=40, history=30)
    if settings.capture_dir is None:
        folder = output / 'forks'
        folder.mkdir()
        shards = {}
        jobs = {}
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=settings.workers, mp_context=context) as pool:
            for split, count in counts.items():
                chunks = min(settings.workers, count)
                for i in range(chunks):
                    tracks = count // chunks + int(i < count % chunks)
                    path = folder / f'{split}_{i:02}.pt'
                    worker_seed = seed + len(shards)
                    shards[path.name] = dict(split=split, tracks=tracks, seed=worker_seed)
                    jobs[pool.submit(collect_forks, root, policy, wm, worker_seed, tracks, path)] = path
            for job in as_completed(jobs):
                job.result()
                path = jobs[job]
                shards[path.name]['sha256'] = digest(path)
                print(f'collected {path.name}: {18 * shards[path.name]["tracks"]} pairs', flush=True)
        (folder / 'manifest.json').write_text(json.dumps(dict(identity=identity, shards=shards), indent=2))
    else:
        folder = (root / settings.capture_dir).resolve(strict=True)
        manifest = json.loads((folder / 'manifest.json').read_text())
        if identity != manifest['identity']:
            raise ValueError('capture setup differs from this experiment')
        shards = manifest['shards']
    train, holdout = (_read_split(folder, shards, name) for name in counts)
    if (_histories(train) & _histories(holdout) or torch.isin(train['origin'], holdout['origin']).any()
            or len(train['origin']) != 18 * counts['train'] or len(holdout['origin']) != 18 * counts['holdout']):
        raise ValueError('training and holdout must be complete with disjoint physical histories')
    report = dict(identity, manifest=str(folder / 'manifest.json'), manifest_sha256=digest(folder / 'manifest.json'))
    for split, rows in (('train', train), ('holdout', holdout)):
        report[split] = {'pairs': len(rows['origin']), 'physical_starts': len(_histories(rows)),
                         'layer1_layer0_command': rows['kind'].bincount(minlength=3).tolist()}
    return train, holdout, report


def take(rows, index):
    return {key: value[index] for key, value in rows.items()}


def factual_batch(rollout, rows, branch: int) -> PretrainingBatch:
    """Map uninterrupted physical forks to the existing WM likelihood and real-action prior loss."""
    actions = rows['actions'][:, branch]
    n, steps = actions.shape[:2]
    obs, delta = rows['obs'], rows['delta'][:, branch]
    previous = rollout.source_to_env(rows['source'])
    start = torch.arange(0, steps, 10, device=actions.device).expand(n, -1)
    end = start + 10
    valid = torch.ones((n, steps), dtype=torch.bool, device=actions.device)
    state_valid = torch.ones((n, steps + 1), dtype=torch.bool, device=actions.device)
    sequence = {
        'observations': torch.cat((obs[:, -1:], rows['body'][:, branch]), 1),
        'commands': rows['commands'][:, branch], 'actions': actions,
        'source_actions': rollout.env_to_source(actions),
        'is_first': torch.zeros_like(state_valid), 'terminal': torch.zeros_like(valid),
        'timestamps_ns': (torch.arange(steps + 1, device=actions.device) * 20_000_000).expand(n, -1),
        'ego_motion': torch.cat((rows['ego'][:, -1:], delta), 1),
        'ego_valid': state_valid[..., None], 'ego_age_s': rows['ego_age'][:, -1:].expand(-1, steps + 1, -1),
        'path_delta': delta, 'motion_valid': valid,
        'window_start': start, 'window_end': end, 'window_delta': window_motion(delta, start, end),
        'window_valid': torch.ones_like(start, dtype=torch.bool),
        'risk': actions.new_zeros(n, steps, 1), 'risk_valid': torch.zeros_like(valid),
    }
    return PretrainingBatch(
        history_observations=obs[:, :-1], history_previous_actions=previous[:, :-1],
        history_valid_mask=rows['valid'][:, :-1], history_ego_motion=rows['ego'][:, :-1],
        history_ego_valid=rows['ego_valid'][:, :-1], history_ego_age_s=rows['ego_age'][:, :-1],
        sequence=sequence, previous_action=previous[:, -1], previous_residual=torch.zeros_like(previous[:, -1]),
        observation_mask=state_valid, transition_mask=valid, origins=tuple((f'{i}:{branch}', 0) for i in rows['origin'].tolist()),
        policy_source_action_history=rows['source'], teacher_env_actions=actions[:, 1:],
    )
