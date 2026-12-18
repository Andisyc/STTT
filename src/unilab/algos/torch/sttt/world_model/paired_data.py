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
from .nominal_data import inspect_nominal_capture
from .paired_capture import collect_forks
from .pretraining_data import PretrainingBatch, PretrainingSequenceSampler


def nominal_sampler(cfg, root: Path, contract: dict):
    """Keep original training episodes, never synthetic labels or the old validation split."""
    directories = [(root / name).resolve(strict=True) for name in cfg.data.train_dirs]
    explicit = bool(directories)
    if not explicit and cfg.paired.nominal_capture_root:
        parent = root / cfg.paired.nominal_capture_root
        directories = sorted(path.parent for path in parent.rglob('metadata.json'))
    candidates = {}
    for directory in directories:
        identity, reason = inspect_nominal_capture(directory)
        episodes = identity.get('episode_ids')
        if (reason or identity.get('split', 'train') != 'train' or 'validation' in directory.parts
                or not isinstance(episodes, list) or not episodes or not all(isinstance(i, str) and i for i in episodes)):
            if explicit:
                raise ValueError(f'not a verified nominal training capture: {directory}: {reason or "split/episode IDs"}')
            continue
        key = tuple(episodes)
        count = json.loads((directory / 'metadata.json').read_text())['transition_count']
        if key not in candidates or count > candidates[key][0]:
            candidates[key] = count, directory
    if not candidates:
        print('No verified archived 0 kg training data; factual supervision uses captured forks only.', flush=True)
        return None, {'captures': 0, 'sequences_per_update': 0}
    paths = sorted(path for _, path in candidates.values())
    sampler = PretrainingSequenceSampler(paths, rollout_windows=cfg.training.rollout_windows,
                                         cache_size=cfg.training.cache_size, include_source_history=True, seed=cfg.seed)
    if sampler.contract != contract:
        raise ValueError('archived nominal data and warm-start source contracts differ')
    count = max(1, round(cfg.training.batch_size * cfg.paired.nominal_ratio))
    return sampler, {'captures': len(paths), 'available_starts': sampler.num_starts, 'sequences_per_update': count,
                     'source_sha256': hashlib.sha256(json.dumps(sampler.state_dict()['index'], sort_keys=True).encode()).hexdigest()}


def _read_split(folder, shards, split):
    parts = []
    for name, identity in shards.items():
        if identity['split'] != split:
            continue
        path = folder / name
        if digest(path) != identity['sha256']:
            raise ValueError(f'changed capture file: {path}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        n = 18 * identity['tracks']
        if (len(data['origin']) != n or data['persistent'].shape != (n,) or data['persistent'].dtype != torch.bool
                or data['edits'].shape[:2] != (n, 2) or data['edits'].ndim != 3 or data['edits'].dtype != torch.float32):
            raise ValueError(f'incomplete paired trajectories: {path}')
        parts.append(data)
    if not parts:
        raise ValueError(f'missing paired split: {split}')
    rows = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    if not bool(rows['valid'].all()) or not bool(rows['ego_valid'].all()):
        raise ValueError('physical warmup must precede the entire 30-frame input history')
    if any(not bool(v.isfinite().all()) for v in rows.values() if v.is_floating_point()):
        raise ValueError('nonfinite fork data')
    ids, counts = rows['origin'].unique(return_counts=True)
    if not bool((counts == 3).all()):
        raise ValueError('each physical start must have exactly three alternatives')
    index = rows['origin'].argsort().view(len(ids), 3)
    for key in ('kind', 'persistent'):
        triplets = rows[key][index]
        if not bool((triplets == triplets[:, :1]).all()):
            raise ValueError(f'inconsistent {key} for the same physical start')
    persistent = rows['persistent']
    if (int(persistent.sum()) * 2 != len(persistent)
            or not torch.equal(rows['edits'][:, 0].ne(0).any(-1), persistent)):
        raise ValueError('expected equal original and persistently edited parent trajectories')
    changed = rows['edits'][:, 1].ne(rows['edits'][:, 0]).any(-1)
    if not torch.equal(changed, rows['kind'] != 2):
        raise ValueError('command controls must preserve the active edit; parameter edits must change it')
    return rows


def _histories(rows):
    return {hashlib.sha256(row.numpy().tobytes()).digest() for row in rows['obs']}


def prepare_forks(root: Path, policy: Path, wm: Path, output: Path, seed: int, settings):
    """Workers own disjoint whole tracks; verified archives can be reused without physics replay."""
    counts = {'train': settings.train_tracks, 'validation': settings.validation_tracks, 'holdout': settings.holdout_tracks}
    if any(n < 4 or n % 2 for n in counts.values()):
        raise ValueError('paired splits require even track counts >= 4 to cover both persistent interfaces')
    identity = dict(schema=2, lora_rank=2, policy_sha256=digest(policy), wm_sha256=digest(wm), seed=seed, tracks=counts,
                    ctrl_dt=.02, gait_hz=1.5, payload_kg=0., horizon=40, history=30)
    if settings.capture_dir is None:
        folder = output / 'forks'
        folder.mkdir()
        shards = {}
        jobs = {}
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=settings.workers, mp_context=context) as pool:
            for split, count in counts.items():
                pairs = count // 2
                chunks = min(settings.workers, pairs)
                for i in range(chunks):
                    tracks = 2 * (pairs // chunks + int(i < pairs % chunks))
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
    splits = {}
    histories, origins = set(), set()
    report = dict(identity, manifest=str(folder / 'manifest.json'), manifest_sha256=digest(folder / 'manifest.json'))
    for split, count in counts.items():
        rows = _read_split(folder, shards, split)
        recorded, ids = _histories(rows), set(rows['origin'].tolist())
        if (len(rows['origin']) != 18 * count or not histories.isdisjoint(recorded)
                or not origins.isdisjoint(ids)):
            raise ValueError('paired splits must be complete with disjoint physical histories')
        histories.update(recorded)
        origins.update(ids)
        splits[split] = rows
        report[split] = {'pairs': len(rows['origin']), 'physical_starts': len(recorded),
                         'persistent_pairs': int(rows['persistent'].sum()),
                         'layer1_layer0_command_lora': rows['kind'].bincount(minlength=4).tolist()}
    return splits['train'], splits['validation'], splits['holdout'], report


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
        teacher_valid=~rows['persistent'] if branch == 0 else ~rows['persistent'] & (rows['kind'] == 2),
    )
