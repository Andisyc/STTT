"""Matched 40-tick WM continuation on nominal and persistently edited Planner trajectories."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

from ..path_following.pretraining import build_policy_rollout
from .checkpoint import load_world_model, save_training_checkpoint
from .learner import WorldModelLearner
from .losses import pretraining_loss
from .paired_data import factual_batch, nominal_sampler, prepare_forks, take
from .paired_edits import apply_edits
from .paired_evaluation import evaluate_forks
from .paired_planner_evaluation import evaluate_planner
from .paired_response import paired_response_loss, predict_branch
from .training import _restore_rng, _rng_state


def _rollout(loaded, policy):
    return build_policy_rollout(loaded.model, loaded.contract, policy, device=next(loaded.model.parameters()).device,
                                deployment_gait_frequency_hz=1.5)


def _publish(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


@torch.no_grad()
def _check_capture(rollout, train, seed):
    """Replay the first action from each available edit and origin type before fitting."""
    groups = 4 * train['persistent'].long() + train['kind']
    batch = take(train, torch.cat([torch.where(groups == kind)[0][:3] for kind in groups.unique()]))
    state = batch['obs'], batch['source'], batch['valid']
    first_actions = []
    for branch in (0, 1):
        command = batch['commands'][:, branch, :1]
        with apply_edits(rollout.policy, command, batch['edits'][:, branch]):
            first_actions.append(rollout.policy_step(*state, command[:, 0])[1])
    first = torch.stack(first_actions, 1)
    torch.testing.assert_close(first, batch['actions'][:, :, 0], rtol=2e-4, atol=2e-5)
    sample = take(batch, slice(0, 3))
    observed = {name: sample[name] for name in ('obs', 'source', 'valid', 'ego', 'ego_valid', 'ego_age')}
    commands = sample['commands'][:, 0]
    a = predict_branch(rollout, observed, commands, None, seed=seed, train_wm=False)
    b = predict_branch(rollout, sample, commands, torch.zeros_like(sample['edits'][:, 0]), seed=seed, train_wm=False)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    phase_error = a[1][..., 64:66] - sample['body'][:, 0, :, 64:66]
    phase_error = torch.atan2(phase_error.sin(), phase_error.cos()).abs().max()
    if phase_error > 1e-4:
        raise ValueError(f'deployment phase differs from captured clock by {float(phase_error)} rad')
    return dict(phase_error_rad=float(phase_error), first_action_error=float((first - batch['actions'][:, :, 0]).abs().max()),
                zero_edit_equal=True)


def _batches(count, size, steps, rng):
    # Shuffle without replacement within each pass. Start a fresh pass at the stage boundary.
    if count < size:
        raise ValueError('a full batch must fit within the split')
    while steps:
        for index in torch.randperm(count, generator=rng).split(size):
            if len(index) < size:
                break
            yield index
            steps -= 1
            if not steps:
                return


def _update(learner, batch, *, joint, response_scale, seed, draws, nominal=None):
    rollout = learner.policy_rollout
    size = len(batch['origin'])
    details = {}

    def losses():
        # Keep only one auxiliary graph alive. The teacher is applicable solely to decisions
        # made by the original policy. All trajectories still supply physical WM targets.
        if nominal is not None:
            regular = pretraining_loss(learner.model, nominal, policy_rollout=rollout, **learner.loss_config)['loss']
            details['nominal_factual'] = regular.detach()
            yield regular * (len(nominal.origins) / size)
        if not joint:
            return
        alt = factual_batch(rollout, batch, 1)
        factual = pretraining_loss(learner.model, alt, **{**learner.loss_config, 'action_consistency_scale': 0.})['loss']
        details['edited_factual'] = factual.detach()
        yield factual
        if response_scale:
            for offset in range(0, size, learner.microbatch_size):
                part = take(batch, slice(offset, offset + learner.microbatch_size))
                fraction = len(part['origin']) / size
                response = paired_response_loss(rollout, part, seed=seed + offset, draws=draws)
                for key, value in response.items():
                    name = f'response_{key}'
                    details[name] = details.get(name, 0.) + fraction * value.detach()
                yield response_scale * fraction * response['loss']

    metrics = learner.update(factual_batch(rollout, batch, 0), auxiliary_losses=losses())
    return {**{k: float(v) for k, v in details.items()},
            **{k: metrics[k] for k in ('loss', 'motion_loss', 'window_loss', 'action_loss', 'gradient_norm', 'motion_gradient_norm')}}


def train_arms(cfg, policy, initial, train, validation, output, capture, nominal):
    settings = cast(dict[str, Any], OmegaConf.to_container(cfg.training, resolve=True))
    steps, size = settings['max_updates'], settings['batch_size']
    warm = cfg.paired.factual_updates
    device = torch.device(cfg.device)
    loaded = load_world_model(initial, device=device)
    rollout = _rollout(loaded, policy)
    learner = WorldModelLearner(loaded.model, settings, settings['loss'], policy_rollout=rollout)
    train = {key: value.to(device) for key, value in train.items()}
    rng = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    print(f'training WM on {rollout.device}, {steps} updates per arm, {warm} shared', flush=True)

    def stage(name, length, scale, started, *, joint):
        for indices in _batches(len(train['origin']), size, length, rng):
            regular = None
            if nominal is not None:
                count = capture['nominal']['sequences_per_update']
                starts = torch.randint(nominal.num_starts, (count,), generator=rng)
                regular = nominal.sample_indices(starts.tolist(), device=device)
            metrics = _update(learner, take(train, indices.to(device)), joint=joint, response_scale=scale,
                              seed=cfg.seed + 10000 + size * learner.updates, draws=cfg.paired.training_draws, nominal=regular)
            record = dict(step=learner.updates, seconds=monotonic() - started, **metrics)
            if learner.updates in (1, warm, warm + 1, steps) or learner.updates % 30 == 0:
                print(f'{name} {learner.updates}/{steps} {record["seconds"]:.1f}s loss={record["loss"]:.4f}', flush=True)
            yield json.dumps(record, allow_nan=False) + '\n'

    # Snapshot the shared warm-up once, including both the global RNG and the data index stream.
    started = monotonic()
    warm_log = list(stage('shared', warm, 0., started, joint=False))
    warm_seconds = monotonic() - started
    weights, optimizer = deepcopy((loaded.model.state_dict(), learner.state_dict()))
    draws, sampler = _rng_state(device), rng.get_state()
    paths = {}
    for name, scale in (('factual40', 0.), ('paired40', cfg.paired.response_scale)):
        if paths:
            loaded.model.load_state_dict(weights)
            learner.load_state_dict(optimizer)
            _restore_rng(draws, device)
            rng.set_state(sampler)
            torch.testing.assert_close(loaded.model.state_dict(), weights, atol=0, rtol=0)
        directory = output / name
        directory.mkdir()
        run_id = f'{output.name}/{name}'
        best: dict[str, float] | None = None
        metadata = dict(run_id=run_id, source=str(initial), capture=capture, response_scale=scale, factual_updates=warm,
                        seed=cfg.seed, device=str(device), batch_size=size, rollout_windows=4,
                        training_draws=cfg.paired.training_draws, deployment_gait_frequency_hz=1.5,
                        selection_metric='mean_film_lora_by_start_relative_sse_40')
        with (directory / 'train.jsonl').open('x', buffering=1) as log, (directory / 'validation.jsonl').open('x', buffering=1) as curve:
            log.writelines(warm_log)
            for record in stage(name, steps - warm, scale, monotonic() - warm_seconds, joint=True):
                log.write(record)
                step = learner.updates
                if step % settings['validation_every'] == 0 or step == steps:
                    scores = evaluate_forks(rollout, validation, draws=cfg.paired.evaluation_draws,
                                            seed=cfg.seed + 1_000_000, batch_size=size)
                    score = scores['selection_score']
                    improved = best is None or score < best['best_metric']
                    if improved:
                        best = dict(best_step=step, best_metric=score)
                        paths[name] = save_training_checkpoint(
                            directory / 'best.pt', loaded.model, loaded.contract, run_id=run_id,
                            training_state=dict(**metadata, **best, optimizer_steps=step, validation=scores))
                    curve.write(json.dumps(dict(step=step, improved=improved, **scores), allow_nan=False) + '\n')
                    print(f'{name} validation step={step} score={score:.5g} best={best}', flush=True)
                if step % settings['checkpoint_every'] == 0 or step == steps:
                    save_training_checkpoint(directory / 'last.pt', loaded.model, loaded.contract, run_id=run_id,
                                             training_state=dict(**metadata, optimizer_steps=step, best=best,
                                                                 learner=learner.state_dict()))
    return paths


def run_experiment(cfg: DictConfig, *, root: Path):
    """Collect on CPU, fit matched arms, then compare the selected models and the original."""
    p = cfg.paired
    device = torch.device(cfg.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise RuntimeError(f'configured WM training device {device} is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = p.tf32
        torch.backends.cudnn.allow_tf32 = p.tf32
    elif device.type != 'cpu':
        raise ValueError('paired continuation supports CPU or CUDA training')
    if (cfg.training.rollout_windows != 4 or cfg.training.resume_checkpoint is not None
            or not 0 < p.factual_updates < min(cfg.training.max_updates, cfg.training.validation_every)
            or p.response_scale <= 0 or not 0 < p.nominal_ratio <= 1 or cfg.data.validation_dirs
            or min(p.workers, p.training_draws, p.evaluation_draws, cfg.training.batch_size, cfg.training.checkpoint_every) < 1
            or cfg.training.loss.risk_scale != 0 or not 0 < p.reference_limit_rad <= .08):
        raise ValueError('expected a 40-tick continuation with nonempty stages and dedicated paired validation')
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    policy = (root / cfg.policy_checkpoint).resolve(strict=True)
    initial = (root / cfg.training.initial_checkpoint).resolve(strict=True)
    source = load_world_model(initial)
    data = source.contract['data']
    if (data['ctrl_dt'], data['window_steps'], data['history_length'], data['observation_dim']) != (.02, 10, 30, 66):
        raise ValueError('paired continuation needs the 50 Hz legacy source contract')
    original = _rollout(source, policy)
    started = monotonic()
    output = root / (cfg.output_dir or datetime.now().strftime('outputs/paired_wm_%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    print(f'output: {output}', flush=True)
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    nominal, nominal_info = nominal_sampler(cfg, root, source.contract)
    print('nominal', json.dumps(nominal_info), flush=True)
    train, validation, holdout, capture = prepare_forks(root, policy, initial, output, cfg.seed, p)
    capture['nominal'] = nominal_info
    report: dict = dict(capture=capture, checks=_check_capture(original, train, cfg.seed))
    _publish(output / 'report.json', report)
    print(json.dumps(report), flush=True)
    paths = train_arms(cfg, policy, initial, train, validation, output, capture, nominal)
    report['checks']['identical_warmup'] = True
    rollouts = {'original': original}
    (output / 'original').mkdir()
    report['selection'] = {}
    for name, path in paths.items():
        selected = load_world_model(path, expected_contract=source.contract)
        rollouts[name] = _rollout(selected, policy)
        report['selection'][name] = dict(path=str(path), step=selected.training_state['best_step'],
                                          score=selected.training_state['best_metric'])
    report['prediction'] = {}
    for name, rollout in rollouts.items():
        rollout.model.eval().requires_grad_(False)
        scores = evaluate_forks(rollout, holdout, draws=p.evaluation_draws, seed=cfg.seed + 2_000_000,
                                path=output / name / 'holdout.pt', batch_size=cfg.training.batch_size)
        report['prediction'][name] = scores
        print(name, 'holdout', scores['selection_score'], flush=True)
        _publish(output / 'report.json', report)
    report['planner'] = evaluate_planner(rollouts, root, policy, initial, output, seed=cfg.seed + 200000,
                                          draws=p.evaluation_draws, limit=p.reference_limit_rad, rounds=3)
    report['seconds'] = monotonic() - started
    _publish(output / 'report.json', report)
    print(f'planner {report["planner"]["status"]} in {report["seconds"]:.1f}s: {output / "report.json"}', flush=True)
    return report
