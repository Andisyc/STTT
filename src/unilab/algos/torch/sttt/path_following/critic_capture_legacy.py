"""Recover a legacy physical horizon only from mutually consistent, closed evidence."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .critic_capture import SourceCommandBounds
from .critic_data import _FORMAT, _validate_source
from .evaluation_metrics import PathFollowingMetrics, PathFollowingThresholds
from .reference import FixedStraightPath


def _sealed_receipt(archive: Path, source: dict) -> dict:
    # The branch finalizer verifies tensor rows and the measured return separately.
    # Do not materialize the training archive merely to read its immutable identity.
    with ZipFile(archive) as sealed:
        raw = json.loads(sealed.read('manifest.json'))
        count = raw['chunks']
        if type(count) is not int or count <= 0 or count + 2 != len(sealed.infolist()) or set(sealed.namelist()) != {
            'manifest.json', 'reference.pt', *(f'chunk_{i}.pt' for i in range(count))
        }:
            raise ValueError('missing or ambiguous sealed critic archive members')
    if (raw['format'] != _FORMAT or raw['outcome'] != 'recording_cut' or raw['pose_source'] != 'simulation'
            or raw['wm_updates'] != 0 or raw['planner_updates'] != 0):
        raise ValueError('legacy reconstruction requires a sealed frozen recording_cut')
    _validate_source(raw)
    case = raw['provenance']
    config = source['playback_config']
    path = config['path_following']
    online = path['learning']['online']
    training = config['training']
    seed = source['seed']
    if (source['format'] != 'sttt_path_following_evaluation' or source['schema_version'] != 1
            or source['mode'] != 'planner_wm_frozen' or source['condition'] != 'clean'
            or source['evaluation_pose_source'] != 'simulation_ground_truth_score_only'
            or source['controller_pose_source'] != 'simulation' or path['pose']['odometry_source'] != 'simulation'
            or path['enabled'] is not True or path['mode'] != 'planner_wm_lora'
            or online['adapt_planner'] is not False or online['adapt_world_model'] is not False
            or online['action_weight'] != 0 or config['online_adaptation']['enabled'] is not False
            or path['resume_checkpoint_path'] is not None or path['critic_checkpoint_path'] is not None
            or config['env']['runtime_payload']['enabled'] is not False
            or source['effective_conditions']['runtime_payload']['enabled'] is not False):
        raise ValueError('legacy source is not a clean frozen paired simulation capture')
    if (type(seed) is not int or not 0 <= seed < 2**32
            or any(type(s) is not int or s != seed for s in (training['seed'], config['algo']['seed'],
                                                              case['torch_seed'], case['training_seed']))
            or case['episode_index'] != 0 or case['task'] != training['task_name']
            or case['sim_backend'] != training['sim_backend'] or case['ctrl_dt'] != source['ctrl_dt']
            or case['env'] != config['env'] or case['trajectory']['kind'] != 'straight'
            or any(case['trajectory'].get(k) != v for k, v in online['trajectory'].items())
            or raw['policy_checkpoint_sha256'] != source['policy']['sha256']
            or raw['policy_checkpoint_sha256'] != source['actual_policy']['sha256']
            or raw['wm_checkpoint_sha256'] != source['world_model']['sha256']
            or source['policy']['path'] != training['play_checkpoint_path']
            or source['world_model']['path'] != path['checkpoint_path']):
        raise ValueError('legacy archive and physical source identities disagree')
    if case['payload_events'] != [{'transition_id': 0, 'active': False, 'added_mass_kg': 0.}]:
        raise ValueError('sealed capture lacks uninterrupted clean payload truth')
    # A capture without explicit bounds resolved them from its loaded policy. The sealed
    # program retains those bounds even when playback_config does not spell them out.
    captured = case['capture_program']
    requested = dict(path['critic_capture'])
    requested.setdefault('source_command_bounds', captured['source_command_bounds'])
    SourceCommandBounds.resolve(captured['source_command_bounds'], {}, raw['policy_checkpoint_sha256'])
    if requested != captured:
        raise ValueError('sealed critic capture program differs from the physical source')
    return case['critic_branch']


def _replay(directory: Path, source: dict) -> dict:
    from .evaluation import _HEADER, _RuntimeEvidence

    dt, duration = source['ctrl_dt'], source['requested_duration_s']
    if any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in (dt, duration)):
        raise ValueError('invalid legacy physical horizon')
    steps = round(duration / dt)
    if steps < 1 or not math.isclose(steps * dt, duration, rel_tol=0, abs_tol=1e-9):
        raise ValueError('legacy horizon is not an integer number of physical intervals')
    reference = FixedStraightPath(**source['reference'])
    if (reference.sequence_id, reference.tracking_epoch, reference.frame_id) != (0, 0, 'evaluation_world'):
        raise ValueError('invalid legacy evaluation truth frame')
    start = reference.timestamp_ns
    metrics = PathFollowingMetrics(PathFollowingThresholds(**source['thresholds']))
    evidence = _RuntimeEvidence(None)
    sequence = None
    with (directory / 'trajectory.csv').open(newline='') as trajectory, (directory / 'runtime.jsonl').open() as runtime:
        rows = csv.DictReader(trajectory, strict=True)
        if tuple(rows.fieldnames or ()) != _HEADER:
            raise ValueError('unexpected legacy trajectory columns')

        def record(arrival):
            line = runtime.readline()
            if not line:
                raise ValueError('incomplete legacy runtime; missing control or post-close evidence')
            row = json.loads(line)
            event = row['event']
            if (event not in ('step', 'learning_complete') or type(row['step']) is not int
                    or row['step'] != evidence.steps + (event == 'step') or row['step'] < 1
                    or type(row['arrival_timestamp_ns']) is not int or row['arrival_timestamp_ns'] != arrival
                    or row['wm_updates'] != 0 or row['planner_updates'] != 0):
                raise ValueError('unexpected legacy runtime event, update, step or arrival clock')
            if row['new_measurement'] is not evidence.observe(row):
                raise ValueError('legacy measurement accounting does not match the trace')
            return row

        for step in range(steps + 1):
            row = next(rows, None)
            if (row is None or None in row or row['completed_step'] != str(step > 0) or row['valid'] != 'True'
                    or row['payload_active'] != 'False' or row['payload_attached_this_step'] != 'False'
                    or row['payload_event_start_ns'] != '' or float(row['payload_added_mass_kg']) != 0):
                raise ValueError('legacy trajectory is missing valid clean completed steps')
            now = int(row['timestamp_ns'])
            if ((not step and now != start) or abs(now - start - round(step * dt * 1e9)) > 1
                    or float(row['elapsed_s']) != (now - start) / 1e9
                    or not all(math.isfinite(float(row[k])) for k in ('x_m', 'y_m', 'z_m'))):
                raise ValueError('legacy trajectory clock or truth disagrees with the physical horizon')
            metrics.observe(now, (float(row['ey_m']), float(row['epsi_rad'])), float(row['forward_position_m']))
            if not step:
                continue
            # Non-final learning completions are produced at act() before the next control
            # interval. They keep the *previous* step index but arrive at its successor's end.
            control = record(now)
            if control['event'] == 'learning_complete':
                control = record(now)
            measured, age = control['measurement_timestamp_ns'], control['observation_age_ns']
            if (control['event'] != 'step' or type(control['timestamp_ns']) is not int or control['timestamp_ns'] != now
                    or type(control['sequence_id']) is not int or control['sequence_id'] < 0
                    or not isinstance(control['dropped_windows'], dict) or type(control['expired_queries']) is not int
                    or (sequence is not None and control['sequence_id'] != sequence)
                    or (measured is None and age is not None) or (measured is not None and
                        (type(measured) is not int or not start <= measured < now or type(age) is not int or age != now - measured))):
                raise ValueError('invalid legacy runtime control clock or measurement identity')
            sequence = control['sequence_id']
        if next(rows, None) is not None:
            raise ValueError('legacy trajectory extends beyond the requested horizon')
        if record(now)['event'] != 'learning_complete' or runtime.readline():
            raise ValueError('legacy runtime lacks a final unambiguous post-close learning_complete')

    measured = metrics.summary()
    return dict(mode=source['mode'], condition=source['condition'], seed=source['seed'], complete=True,
                horizon_reached=True, stop_reason='horizon', error=None, close_error=None, completed_steps=steps,
                metrics=measured, post_payload_metrics=None, actual_payload_event_start_ns=None,
                condition_observed=True, tracking_success=measured['tracking_state'] in ('maintained', 'recovered')
                and measured['progress_pass'], runtime=evidence.summary(True))


def reconstruct_physical_end(directory: Path, source: dict, archive: Path) -> dict:
    """Return physical evidence only; never publish, recollect, or repair an incomplete branch."""
    try:
        receipt = _sealed_receipt(archive, source)
        return {'summary': _replay(directory, source), 'receipt': receipt}
    except (KeyError, TypeError, OSError, BadZipFile, csv.Error) as error:
        raise ValueError(f'incomplete legacy physical evidence in {directory}: {error}') from error
