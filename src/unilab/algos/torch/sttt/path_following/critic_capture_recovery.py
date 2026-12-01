"""Seal physical capture before validating it; publish only fully matched batches."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

from omegaconf import DictConfig, OmegaConf

from .evaluation import _capture_evidence, _plain, _publish, _run_episode, _validate_pair


def _read(path):
    return json.loads(path.read_text())


@contextmanager
def _exclusive_batch(output):
    # A directory lock leaves no stale lock file after a hard process exit.
    import fcntl
    fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _archive(directory):
    pending, published = directory / 'episode.pending', directory / 'episode.pt'
    if pending.exists() and published.exists():
        raise ValueError(f'ambiguous pending and published archives: {directory}')
    return published if published.exists() else pending


def _verify_branch(directory: Path, horizon: int):
    """File-only boundary: no environment, checkpoint loading, or policy inference."""
    source = _read(directory / 'source.json')
    archive = _archive(directory)
    end_path, final_path = directory / 'physical_end.json', directory / 'summary.json'
    previous = _read(final_path) if final_path.is_file() else None
    if end_path.is_file():
        end = _read(end_path)
    elif previous is not None:
        # Older evaluators published the physical and archive results together.
        end = {'receipt': previous.get('critic_branch'), 'summary': {
            k: v for k, v in previous.items() if k not in ('critic_branch', 'decision_env_action')}}
    else:
        from .critic_capture_legacy import reconstruct_physical_end
        end = reconstruct_physical_end(directory, source, archive)
    result = dict(end['summary'])
    if any(result[k] != source[k] for k in ('mode', 'condition', 'seed')):
        raise ValueError(f'branch end does not match its source: {directory}')
    runtime = cast(DictConfig, OmegaConf.create(source['playback_config']['path_following']['critic_capture']))
    if result['complete'] or result['stop_reason'] == 'trigger_missed':
        if (source.get('actual_policy') != source['policy'] or result['error'] is not None or
                result['close_error'] is not None or not result['condition_observed']):
            raise ValueError(f'inconsistent physical end: {directory}')
        if result['complete']:
            if (result['stop_reason'] != 'horizon' or not result['horizon_reached'] or
                    result['completed_steps'] != round(source['requested_duration_s'] / source['ctrl_dt'])):
                raise ValueError(f'incomplete physical horizon: {directory}')
            result.update(_capture_evidence(archive, runtime, end['receipt'], horizon, source=source))
        else:
            if (runtime.get('trigger') is None or end['receipt'] is not None or result['horizon_reached'] or
                    result['completed_steps'] != runtime.trigger.last_step + 1 or archive.suffix == '.pt'):
                raise ValueError(f'invalid missed-trigger end: {directory}')
            if archive.exists():
                with ZipFile(archive) as z:
                    manifest = json.loads(z.read('manifest.json'))
                if manifest['outcome'] != 'trigger_missed' or 'critic_branch' in manifest['provenance']:
                    raise ValueError(f'missed trigger conflicts with sealed archive: {directory}')
    if previous is not None and result != previous:
        raise ValueError(f'archive verification disagrees with existing branch summary: {directory}')
    if not end_path.exists() and (result['complete'] or result['stop_reason'] == 'trigger_missed'):
        _publish(end_path, end)
    if previous is None:
        _publish(final_path, result)
    return result


def _finalize(directory, horizon, *, offline):
    if offline:
        return _verify_branch(directory, horizon)
    # Never rehydrate thousands of Torch storages in the process that owned MuJoCo.
    process = subprocess.run([sys.executable, '-m', __name__, str(directory), str(horizon)])
    if process.returncode:
        raise RuntimeError(f'archive verifier exited {process.returncode} for {directory}; evidence retained')
    return _read(directory / 'summary.json')


def run_paired_capture(cfg, output, cases, thresholds, root, deps, horizon, identities, action):
    if action == 'recover' and not output.is_dir():
        raise FileNotFoundError(f'no existing capture batch: {output}')
    output.mkdir(parents=True, exist_ok=True)
    with _exclusive_batch(output):
        return _run_locked(cfg, output, cases, thresholds, root, deps, horizon, identities, action)


def _run_locked(cfg, output, cases, thresholds, root, deps, horizon, identities, action):
    summary_path = output / 'summary.json'
    aggregate: dict[str, Any] = dict(format='sttt_path_following_evaluation', schema_version=1, complete=False,
                     requested_cases=len(cases), runs=[], evaluation_config=_plain(cfg), valid_pairs=0, missed_pairs=0)
    previous = None
    if any(output.iterdir()):
        if action == 'collect' or not summary_path.is_file():
            raise FileExistsError(f'evaluation output must be empty or an explicitly resumed batch: {output}')
        previous = _read(summary_path)
        if any(previous.get(k) != aggregate[k] for k in ('format', 'schema_version', 'requested_cases', 'evaluation_config')):
            raise ValueError(f'recovery configuration differs from recorded batch: {output}')
    else:
        if action == 'recover':
            raise ValueError(f'no recorded batch in {output}')
        _publish(summary_path, aggregate)
    recorded = previous['runs'] if previous else []
    names = [f'{mode}__{condition}__seed_{seed}{suffix}' for mode, condition, seed, _, suffix in cases]
    if [r['directory'] for r in recorded] != names[:len(recorded)]:
        raise ValueError(f'recorded branches are not a prefix of the requested batch: {output}')
    if previous and previous['complete'] and len(recorded) != len(cases):
        raise ValueError(f'published batch is missing branch records: {output}')
    origins = set()
    publish = []
    missed_archives = []
    for index, (name, (mode, condition, seed, playback, _)) in enumerate(zip(names, cases, strict=True)):
        directory = output / name
        pending = directory / 'episode.pending'
        OmegaConf.update(playback, 'path_following.critic_episode_path', str(pending))
        expected_playback = _plain(playback)
        if not directory.exists():
            if index < len(recorded) or any((output / later).exists() for later in names[index + 1:]):
                raise ValueError(f'missing previously recorded branch: {directory}')
            if action == 'recover':
                break  # Never create an environment or invent an unobserved branch.
            _run_episode(playback, mode=mode, condition=condition, seed=seed, duration_s=float(cfg.duration_s),
                         thresholds=thresholds, output=directory, root=root, device=str(cfg.device), playback_deps=deps,
                         return_horizon_steps=horizon)
        source = _read(directory / 'source.json')
        if (source['playback_config'] != expected_playback or source['thresholds'] != _plain(cfg.thresholds) or
                (source['mode'], source['condition'], source['seed'], source['requested_duration_s']) !=
                (mode, condition, seed, cfg.duration_s) or any(source[k] != v for k, v in identities.items())):
            raise ValueError(f'branch source does not match requested capture: {directory}')
        result = _finalize(directory, horizon, offline=action == 'recover')
        missed = result['stop_reason'] == 'trigger_missed'
        if (result['complete'] or missed) and playback.path_following.critic_capture.branch == 'reduce_turn':
            first = aggregate['runs'][-1]
            try:
                if missed != (first['stop_reason'] == 'trigger_missed'):
                    raise ValueError('critic branches disagree on whether the measured trigger was reached')
                if missed:
                    aggregate['missed_pairs'] += 1
                else:
                    _validate_pair(first, result, origins)
                    aggregate['valid_pairs'] += 1
            except ValueError as error:
                result = dict(result, complete=False, tracking_success=False, stop_reason='error',
                              error={'type': type(error).__name__, 'message': str(error)})
        row = {'directory': name, **result}
        if index < len(recorded) and recorded[index] != row:
            raise ValueError(f'branch conflicts with recorded batch result: {directory}')
        aggregate['runs'].append(row)
        if index >= len(recorded):
            _publish(summary_path, aggregate)
        if not (result['complete'] or result['stop_reason'] == 'trigger_missed'):
            return aggregate  # Failed observations stay available, never become training data.
        (missed_archives if missed else publish).append(pending)
    if len(aggregate['runs']) == len(cases):
        for pending in publish:
            if pending.exists():
                pending.rename(pending.with_suffix('.pt'))
        for pending in missed_archives:
            pending.unlink(missing_ok=True)
        aggregate['complete'] = True
    if previous != aggregate:
        _publish(summary_path, aggregate)
    return aggregate


if __name__ == '__main__':
    _verify_branch(Path(sys.argv[1]), int(sys.argv[2]))
