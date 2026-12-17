"""Matched 40-tick WM continuation on real nominal and edited Planner trajectories."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import monotonic

import torch
from omegaconf import DictConfig, OmegaConf

from ..path_following.pretraining import build_policy_rollout
from .checkpoint import load_world_model, save_training_checkpoint
from .learner import WorldModelLearner
from .losses import pretraining_loss
from .paired_data import factual_batch, prepare_forks, take
from .paired_evaluation import evaluate_forks, evaluate_planner
from .paired_response import paired_response_loss, predict_branch
from .planner_film import apply_film
from .training import _restore_rng, _rng_state


def _rollout(loaded, policy):
    return build_policy_rollout(loaded.model, loaded.contract, policy, device=next(loaded.model.parameters()).device,
                                deployment_gait_frequency_hz=1.5)


def _publish(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


@torch.no_grad()
def _check_capture(rollout, train, seed):
    """Catch clock, joint-order, intervention and random-stream discrepancies before fitting."""
    batch = take(train, torch.arange(0, len(train['origin']), max(1, len(train['origin']) // 24)))
    cmd = batch['commands'][:, :, 0]
    state = batch['obs'], batch['source'], batch['valid']
    original = rollout.policy_step(*state, cmd[:, 0])[1]
    with apply_film(rollout.policy, cmd[:, 1:2], batch['weights'], batch['layer']):
        changed = rollout.policy_step(*state, cmd[:, 1])[1]
    first = torch.stack((original, changed), 1)
    torch.testing.assert_close(first, batch['actions'][:, :, 0], rtol=2e-4, atol=2e-5)
    sample = take(batch, slice(0, 3))
    observed = {name: sample[name] for name in ('obs', 'source', 'valid', 'ego', 'ego_valid', 'ego_age')}
    commands = sample['commands'][:, 0]
    a = predict_branch(rollout, observed, commands, None, None, seed=seed, train_wm=False)
    b = predict_branch(rollout, sample, commands, torch.zeros_like(sample['weights']), sample['layer'],
                       seed=seed, train_wm=False)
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


def _update(learner, batch, *, joint, response_scale, seed):
    rollout = learner.policy_rollout
    auxiliary = None
    details = {}
    if joint:
        # Both arms see the edited walk's logged actions, poses and observations. Applying the
        # *unmodified* teacher to an edited walk would train the wrong action, so reserve that
        # consistency term for nominal walks. The intervention is replayed inside the paired loss.
        alt = factual_batch(rollout, batch, 1)
        auxiliary = pretraining_loss(learner.model, alt, **{**learner.loss_config, 'action_consistency_scale': 0.})['loss']
        details['edited_factual'] = float(auxiliary.detach())
        if response_scale:
            response = paired_response_loss(rollout, batch, seed=seed)
            auxiliary = auxiliary + response_scale * response['loss']
            details.update({f'response_{k}': float(v.detach()) for k, v in response.items()})
    metrics = learner.update(factual_batch(rollout, batch, 0), auxiliary_loss=auxiliary)
    return {**details, **{k: metrics[k] for k in ('loss', 'motion_loss', 'window_loss', 'action_loss',
                                                 'gradient_norm', 'motion_gradient_norm')}}


def train_arms(cfg, policy, initial, train, output, capture):
    settings = OmegaConf.to_container(cfg.training, resolve=True)
    if not isinstance(settings, dict):
        raise ValueError('expected a training configuration mapping')
    steps, size = settings['max_updates'], settings['batch_size']
    warm = cfg.paired.factual_updates
    device = torch.device(cfg.device)
    loaded = load_world_model(initial, device=device)
    rollout = _rollout(loaded, policy)
    learner = WorldModelLearner(loaded.model, settings, settings['loss'], policy_rollout=rollout)
    # Keep the small, immutable training split resident; evaluation and MuJoCo remain on CPU.
    train = {key: value.to(device) for key, value in train.items()}
    rng = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    print(f'training WM on {rollout.device}, {steps} updates per arm, {warm} shared', flush=True)

    def stage(name, length, scale, started, *, joint):
        for indices in _batches(len(train['origin']), size, length, rng):
            metrics = _update(learner, take(train, indices.to(device)), joint=joint, response_scale=scale,
                              seed=cfg.seed + 10000 + learner.updates)
            record = dict(step=learner.updates, seconds=monotonic() - started, **metrics)
            if learner.updates in (1, warm, warm + 1, steps) or learner.updates % 30 == 0:
                print(f'{name} {learner.updates}/{steps} {record["seconds"]:.1f}s loss={record["loss"]:.4f}', flush=True)
            yield json.dumps(record, allow_nan=False) + '\n'

    # Fork once instead of requiring two independently computed CUDA warm-ups to be bit identical.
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
        with (directory / 'train.jsonl').open('x', buffering=1) as log:
            log.writelines(warm_log)
            log.writelines(stage(name, steps - warm, scale, monotonic() - warm_seconds, joint=True))
        run_id = f'{output.name}/{name}'
        paths[name] = save_training_checkpoint(
            directory / 'last.pt', loaded.model, loaded.contract, run_id=run_id,
            training_state=dict(run_id=run_id, optimizer_steps=learner.updates, learner=learner.state_dict(),
                                source=str(initial), capture=capture, response_scale=scale, factual_updates=warm,
                                seed=cfg.seed, device=str(device), batch_size=size, rollout_windows=4,
                                deployment_gait_frequency_hz=1.5))
    return paths


def run_experiment(cfg: DictConfig, *, root: Path):
    """Train on the selected device, reload for the same CPU evaluation in both arms."""
    p = cfg.paired
    device = torch.device(cfg.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise RuntimeError(f'configured WM training device {device} is unavailable')
        if p.capture_dir is None:
            raise ValueError('CUDA continuation requires a precollected paired.capture_dir')
    elif device.type != 'cpu':
        raise ValueError('paired continuation supports CPU or CUDA training')
    if (cfg.training.rollout_windows != 4 or cfg.training.resume_checkpoint is not None
            or not 0 < p.factual_updates < cfg.training.max_updates or p.response_scale <= 0
            or min(p.train_tracks, p.holdout_tracks, p.workers, p.evaluation_draws, cfg.training.batch_size) < 1
            or cfg.training.loss.risk_scale != 0 or not 0 < p.reference_limit_rad <= .08):
        raise ValueError('expected a 40-tick continuation with nonempty stages and fresh optimizers')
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
    train, holdout, capture = prepare_forks(root, policy, initial, output, cfg.seed, p)
    report: dict = dict(capture=capture, checks=_check_capture(original, train, cfg.seed))
    _publish(output / 'report.json', report)
    print(json.dumps(report), flush=True)
    paths = train_arms(cfg, policy, initial, train, output, capture)
    report['checks']['identical_warmup'] = True
    rollouts = {'original': original}
    (output / 'original').mkdir()
    for name, path in paths.items():
        rollouts[name] = _rollout(load_world_model(path, expected_contract=source.contract), policy)
    report['prediction'] = {}
    for name, rollout in rollouts.items():
        rollout.model.eval().requires_grad_(False)
        scores = evaluate_forks(rollout, holdout, draws=p.evaluation_draws, seed=cfg.seed + 100000,
                                path=output / name / 'holdout.pt')
        report['prediction'][name] = scores
        print(name, json.dumps(scores), flush=True)
        _publish(output / 'report.json', report)
    report['planner'] = evaluate_planner(rollouts, root, policy, initial, output, seed=cfg.seed + 200000,
                                          draws=p.evaluation_draws, limit=p.reference_limit_rad)
    report['seconds'] = monotonic() - started
    _publish(output / 'report.json', report)
    print('planner', json.dumps(report['planner'], allow_nan=False), flush=True)
    print(f'completed in {report["seconds"]:.1f}s: {output / "report.json"}', flush=True)
    return report
