"""Offline only. Generate finite evaluator configs, or inspect already captured forks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from launch_planner_critics import ROOT, capture_inputs
from unilab.algos.torch.distill.contracts.workflow import file_sha256
from unilab.algos.torch.sttt.path_following.critic_capture_batches import (
    SUPPLEMENT_DIR, make_capture_batches, measured_fork_batch,
)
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
        parts = path.relative_to(split).parts
        if parts[0] in ('supplement_v1', SUPPLEMENT_DIR):
            group = parts[1]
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


def upgrade_plan(root: Path, previous: Path, directory: Path, dt: float) -> None:
    """Keep all eight preregistered cases and seeds. Only change the trigger and output location."""
    frozen = json.loads((previous / 'coverage_plan.json').read_text())
    batches = {}
    for split in ('train', 'validation'):
        if next((root / split / 'supplement_v1').rglob('episode.pt'), None) is not None:
            raise ValueError('v1 already contains published captures; refusing to repeat those seeds')
        for side in ('left', 'right'):
            for speed in ('slow', 'fast'):
                scenario = f'{side}_{speed}'
                key = f'{split}/{scenario}'
                old = OmegaConf.to_container(OmegaConf.load(previous / f'{split}_{scenario}.yaml'), resolve=True)
                if old['seeds'] != frozen['seeds'][key] or old['critic_capture'].get('trigger') is not None:
                    raise ValueError(f'{key} is not the original fixed-tick batch')
                batches[key] = measured_fork_batch(old, scenario, frozen['criteria'], dt, root / split / SUPPLEMENT_DIR / scenario)
    write_batches(directory, batches, frozen['criteria'], frozen['original_training'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('plan', 'upgrade', 'report'), nargs='?', default='plan')
    parser.add_argument('--split-root', type=Path, default=ROOT / 'outputs/critic_capture')
    parser.add_argument('--plan-dir', type=Path, default=ROOT / 'outputs/critic_capture_plan_v2')
    parser.add_argument('--previous-plan', type=Path, default=ROOT / 'outputs/critic_capture_plan')
    args = parser.parse_args()
    root, directory = args.split_root.resolve(), args.plan_dir.resolve()
    if args.operation != 'report' and directory.exists():
        parser.error(f'plan directory already exists: {directory}')
    if args.operation != 'report' and any((root / s / SUPPLEMENT_DIR).exists() for s in ('train', 'validation')):
        parser.error(f'{SUPPLEMENT_DIR} already exists; refusing to overwrite previous captures')
    if args.operation == 'upgrade':
        # Read only the recorded control period. No rollout, seed search, WM load or validation labels.
        source = next((root / 'train').rglob('episode.pt'), None)
        if source is None:
            parser.error('original training archives are missing')
        upgrade_plan(root, args.previous_plan, directory, _source(source)['ctrl_dt'])
        print(f'{directory}: upgraded 8 configs with original cases and seeds. Nothing launched.')
        return
    checkpoint, train, val = capture_inputs(root / 'train', root / 'validation', None)
    torch.set_num_threads(1)
    cfg = OmegaConf.load(ROOT / 'conf/sttt/planner_critic_pretraining.yaml')
    wm = load_world_model(checkpoint, device='cpu')
    digest = file_sha256(checkpoint)
    ids = (set(), {})
    if args.operation == 'plan':
        if any((root / split / 'supplement_v1').exists() for split in ('train', 'validation')):
            parser.error('v1 capture already attempted; use upgrade to keep its planned cases and seeds')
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
        batches = make_capture_batches(base, cases, used, root, wm.model.config.ctrl_dt, cfg.task.return_horizon_steps,
                                       criteria=criteria)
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
        accounted, missed = set(), []
        for key in frozen['seeds']:
            planned_split, group = key.split('/')
            if planned_split != split:
                continue
            batch_summary = root / split / SUPPLEMENT_DIR / group / 'summary.json'
            if batch_summary.is_file():
                result = json.loads(batch_summary.read_text())
                if result['complete']:
                    for row in result['runs']:
                        accounted.add((group, row['seed']))
                    missed.extend((group, seed) for seed in sorted({r['seed'] for r in result['runs']
                                                                   if r['stop_reason'] == 'trigger_missed'}))
        sections['missed_triggers'] = missed
        sections['schedule_accounted_for'] = accounted == planned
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
