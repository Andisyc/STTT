"""Offline only. Generate finite evaluator configs, or inspect already captured forks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from launch_planner_critics import ROOT, capture_inputs
from unilab.algos.torch.distill.contracts.workflow import file_sha256
from unilab.algos.torch.sttt.path_following.critic_capture_batches import make_capture_batches
from unilab.algos.torch.sttt.path_following.critic_capture_coverage import inspect_fork, summarize_capture_coverage
from unilab.algos.torch.sttt.path_following.critic_data import episode_family_id, load_critic_episode
from unilab.algos.torch.sttt.path_following.critic_pretraining import (
    RankingConfig, ReturnTask, _share_fork_latents, build_critic_samples, qualified_fork_pairs,
)
from unilab.algos.torch.sttt.path_following.critic_replenishment import choose_cases
from unilab.algos.torch.sttt.world_model.checkpoint import load_world_model


def _source(path):
    return json.loads(Path(path).with_name('source.json').read_text())


def analyze(files, split, cfg, wm, digest, *, plan, identities):
    samples, records, candidates = [], [], []
    task, ranking = ReturnTask(**cfg.task), RankingConfig(**cfg.ranking)
    for path in map(Path, files):
        group = None
        if 'supplement_v1' in path.relative_to(split).parts[:-1]:
            group = path.relative_to(split / 'supplement_v1').parts[0]
            if plan:
                continue  # a plan may only be fitted on the original training captures
        ep = load_critic_episode(path)
        family = episode_family_id(ep)
        origin = ep.provenance['critic_branch']['origin_id']
        seen, splits = identities
        if ep.episode_id in seen:
            raise ValueError(f'duplicate episode: {path}')
        seen.add(ep.episode_id)
        for key in (('family', family), ('origin', origin)):
            if splits.setdefault(key, split) != split:
                raise ValueError(f'train/validation leakage: {key}')
        data = build_critic_samples(ep, wm, wm_checkpoint_sha256=digest, task=task, ranking=ranking,
                                    batch_size=cfg.training.batch_size)
        record, options = inspect_fork(ep, data, task, ranking, candidates=plan)
        record.update(family=family, group=group, seed=ep.provenance['training_seed'])
        samples.append(data)
        records.append(record)
        candidates.append(options)
    _share_fork_latents(samples)
    return samples, records, candidates


def write_batches(directory, batches, criteria, original):
    directory.mkdir(parents=True, exist_ok=False)
    for key, config in batches.items():
        OmegaConf.save(OmegaConf.create(config), directory / (key.replace('/', '_') + '.yaml'))
    (directory / 'coverage_plan.json').write_text(json.dumps(
        dict(criteria=criteria, original_training=original,
             seeds={k: v['seeds'] for k, v in batches.items()}), indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('plan', 'report'), nargs='?', default='plan')
    parser.add_argument('--split-root', type=Path, default=ROOT / 'outputs/critic_capture')
    parser.add_argument('--plan-dir', type=Path, default=ROOT / 'outputs/critic_capture_plan')
    args = parser.parse_args()
    root, directory = args.split_root.resolve(), args.plan_dir.resolve()
    if args.operation == 'plan' and directory.exists():
        parser.error(f'plan directory already exists: {directory}')
    checkpoint, train, val = capture_inputs(root / 'train', root / 'validation', None)
    torch.set_num_threads(1)
    cfg = OmegaConf.load(ROOT / 'conf/sttt/planner_critic_pretraining.yaml')
    wm = load_world_model(checkpoint, device='cpu')
    digest = file_sha256(checkpoint)
    ids = (set(), {})
    if args.operation == 'plan':
        if any((root / split / 'supplement_v1').exists() for split in ('train', 'validation')):
            parser.error('supplement_v1 already exists; use report, not another plan')
        samples, records, options = analyze(train, root / 'train', cfg, wm, digest, plan=True, identities=ids)
        pairs, _ = qualified_fork_pairs(samples)
        # Count the actual shared predecision prefix once, even if only reduce_turn settled.
        candidates = []
        for i, _, j, _, _ in pairs:
            settled = any(records[k]['result']['outcome'] == 'settled' for k in (i, j))
            candidates.extend(dict(o, settled=settled and o['case']['decision_step'] == records[i]['decision_step'])
                              for o in options[i])
        cases, criteria = choose_cases(candidates, RankingConfig(**cfg.ranking))
        # Validation metadata reserves seeds only; no validation outcome is used to select a case.
        used = {_source(path)['seed'] for path in (*train, *val)}
        base = json.loads((Path(train[0]).parents[1] / 'summary.json').read_text())['evaluation_config']
        batches = make_capture_batches(base, cases, used, root, wm.model.config.ctrl_dt, cfg.task.return_horizon_steps)
        write_batches(directory, batches, criteria, summarize_capture_coverage(samples, records, criteria))
        print(f'{directory}: 8 configs, 16 origins, 32 trajectories planned. Nothing launched.')
        return

    frozen = json.loads((directory / 'coverage_plan.json').read_text())
    report = {}
    for split, files in [('train', train), ('validation', val)]:
        samples, records, _ = analyze(files, root / split, cfg, wm, digest, plan=False, identities=ids)
        sections = {}
        for name in ('old', 'new', 'combined'):
            indices = [i for i, r in enumerate(records) if name == 'combined' or (r['group'] is None) == (name == 'old')]
            sections[name] = summarize_capture_coverage([samples[i] for i in indices],
                                                        [records[i] for i in indices], frozen['criteria'])
        new = sections['new']['forks']
        planned = {(k.split('/')[1], s) for k, seeds in frozen['seeds'].items() if k.startswith(split + '/') for s in seeds}
        observed = [(r['intended_group'], r['continue_turn']['seed']) for r in new]
        sections['batch_complete'] = len(observed) == len(planned) and set(observed) == planned
        groups = {group: sum(r['measured_group'] == group for r in new) for group, _ in sorted(planned)}
        sections['measured_group_counts'] = groups
        sections['achieved_scenarios'] = sections['batch_complete'] and all(count >= 2 for count in groups.values())
        combined = sections['combined']
        sections['coverage_met'] = (sections['achieved_scenarios'] and
            (combined['settled_reset_families'] >= 3 and len(combined['settled_sides']) == 2 if split == 'train' else
             combined['settled_reset_families'] >= 1 and min(combined['lower_cost_families'].values()) >= 2))
        report[split] = sections
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(s['coverage_met'] for s in report.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
