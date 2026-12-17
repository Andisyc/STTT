"""Execute one frozen 3-lap holdout without rendering, or score existing --poses/--windows only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from unilab.visualization.demo_commands import FigureEightCommandConfig, FigureEightCommandProgram


def pose_metrics(path):
    route = FigureEightCommandProgram.from_config(FigureEightCommandConfig(source='gerono_reference', width_m=4,
                                                                          height_m=2), ctrl_dt=.02)
    poses = []
    with path.open() as stream:
        for line in stream:
            for pose in json.loads(line).get('poses', []):
                if pose['timestamp_ns'] != len(poses) * 20_000_000 or not pose.get('valid', True):
                    raise ValueError(f'invalid or discontinuous pose in {path} at step {len(poses)}')
                poses.append(pose['navigation_from_pelvis'])
    n = len(poses) - 1
    if n != route.total_control_steps * 3:
        raise ValueError(f'incomplete frozen trajectory: {n} of {route.total_control_steps * 3} ticks')
    m = np.asarray(poses)
    xy = m[:, 0, 3] + 1j * m[:, 1, 3]
    yaw = np.unwrap(np.arctan2(m[:, 1, 0], m[:, 0, 0]))
    commands = np.tile(np.repeat(route.commands, route.segment_steps, axis=0), (3, 1))
    w = commands[:, 2]
    dh = w * route.ctrl_dt
    heading = yaw[0] + np.r_[0., np.cumsum(dh)]
    reference = xy[0] + np.r_[0., np.cumsum((commands[:, 0] + 1j * commands[:, 1]) * route.ctrl_dt
                                            * np.exp(1j * heading[:-1]))]
    error = np.rad2deg(np.diff(yaw) - dh)
    rate = np.abs(np.rad2deg(w))
    bands = {f'{band}_{turn}': error[mask & (sign*w > 0)].sum()
             for band, mask in [('slow', rate < 8), ('medium', (rate >= 8) & (rate < 25)), ('sharp', rate >= 25)]
             for turn, sign in [('L', 1), ('R', -1)]}
    ends = np.arange(1, 4) * route.total_control_steps
    body_forward = (np.diff(xy[:201]) * np.exp(-1j * yaw[:200])).real
    return dict(laps=3, steps=n, reference_closure_m=abs(reference[-1]-reference[0]),
                reverse_windows=int(np.count_nonzero((np.diff(xy[::10]) * np.exp(-1j*yaw[:-1:10])).real < 0)),
                rmse_m=np.sqrt(np.mean(abs(xy-reference)**2)), end_distance_m=abs(xy[ends]-xy[0]).tolist(),
                end_yaw_deg=np.rad2deg(yaw[ends]-heading[ends]).tolist(), signed_yaw_deg=bands,
                slow_net_deg=bands['slow_L']+bands['slow_R'], first4s_forward_cm_s=body_forward.sum()*25,
                first4s_command_cm_s=commands[:200, 0].mean()*100)


def evaluate(checkpoint, directory):
    from hydra import compose, initialize_config_dir
    from unilab.algos.torch.sttt.path_following.command_evaluation import (
        _gerono_configuration, _load_check, _session, _snapshot, _truth,
    )
    from unilab.training import ensure_registries

    root = Path(__file__).resolve().parents[2]
    ensure_registries()
    with initialize_config_dir(config_dir=str(root/'conf/sttt'), version_base='1.3'):
        cfg = compose(config_name='calibrate_gerono_v26')
    cfg.lex_calibration_path = None  # Frozen loading uses the checkpoint settings, not new training thresholds.
    node, files = _gerono_configuration(cfg, root)
    if checkpoint is None:
        node.path_following.frozen_oat_baseline = True
    else:
        node.path_following.resume_checkpoint_path = str(checkpoint.resolve(strict=True))
    node.demo.figure_eight.enabled = True
    node.demo.figure_eight.source = 'gerono_reference'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'closed.poses.jsonl'
    started = perf_counter()
    with _session(node, files, root, 'cpu', None, 0) as session, path.open('x') as stream:
        ctl = session.controller
        state = _snapshot(ctl)
        if (node.online_adaptation.enabled or not ctl.frozen or not ctl.updater._frozen or
                session.env.cfg.reward_config.gait_frequency != 1.5 or session.command_program.total_control_steps != 2080):
            raise RuntimeError('holdout requires the frozen 1.5 Hz Planner/Tracker and an original-origin closed lap')
        def pose():
            p = _truth(session.env)
            return dict(timestamp_ns=p.timestamp_ns, navigation_from_pelvis=p.navigation_from_pelvis.tolist())
        initial = pose()
        for i in range(6240):
            session.step_once()
            _load_check(session, 3.)
            stats = session.last_update_stats
            if stats['command_frozen'] != 1 or stats['command_actor_version'] != state[-1]:
                raise RuntimeError('actor changed during frozen evaluation')
            print(json.dumps(dict(control_step=i+1, poses=[initial, pose()] if not i else [pose()])), file=stream)
        if _snapshot(ctl) != state:
            raise RuntimeError('learning counters changed during frozen evaluation')
    result = dict(checkpoint=str(checkpoint) if checkpoint else None, source='gerono_reference', seed=0, payload_kg=3., gait_hz=1.5,
                  frozen_actor_version=state[-1], updated_in_eval=0, elapsed_s=perf_counter()-started, **pose_metrics(path))
    with (directory/'metrics.json').open('x') as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint', nargs='?', type=Path)
    cli.add_argument('--output-dir', type=Path)
    cli.add_argument('--poses', type=Path, help='Offline score; no simulation')
    cli.add_argument('--windows', type=Path, help='Offline calibration report; no simulation')
    args = cli.parse_args()
    if args.checkpoint and not (args.poses or args.windows):
        result = evaluate(args.checkpoint, args.output_dir or args.checkpoint.parent/'frozen_closed_3lap')
    elif not args.checkpoint and (args.poses or args.windows) and args.output_dir is None:
        result = {}
        if args.poses:
            result['frozen'] = pose_metrics(args.poses)
        if args.windows:
            from gerono_window_report import window_report
            result['calibration'] = window_report(args.windows)
    else:
        cli.error('supply one checkpoint to run OR existing --poses/--windows to score')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
