"""Score prefixes of the same saved online forecast against later physical turns."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _angle(yaw):
    return math.atan2(math.sin(yaw), math.cos(yaw))


def score_horizon_prefixes(directory: Path, steps: tuple[int, ...], near_line_m: float) -> dict:
    """Straight-path evaluation only. Keep a common set of origins for all requested horizons."""
    period = round(json.loads((directory / 'source.json').read_text())['ctrl_dt'] * 1e9)
    with (directory / 'trajectory.csv').open(newline='') as file:
        measured = {int(row['timestamp_ns']): (float(row['ey_m']), float(row['epsi_rad']))
                    for row in csv.DictReader(file) if row['valid'] == 'True'}
    groups = {h: {group: {'count': 0, 'signed_turns': 0, 'sign_correct': 0,
                          'abs_yaw_error_rad': 0., 'abs_planner_change_rad': 0.}
                  for group in ('all', 'near_line')} for h in steps}
    last_fit_ns = -1
    seen = set()
    with (directory / 'runtime.jsonl').open() as file:
        for line in file:
            event = json.loads(line)
            if event['event'] != 'learning_complete':
                continue
            diagnostic = event.get('diagnostics', {})
            if 'wm' in diagnostic:
                last_fit_ns = max(last_fit_ns, diagnostic['wm']['end_ns'])
            planner = diagnostic.get('planner')
            if planner is None:
                continue
            start = planner['decision_timestamp_ns']
            before = planner['before_update']['predicted_poses_m_m_rad'][0]
            after = planner['after_update']['predicted_poses_m_m_rad'][0]
            if max(steps) >= min(len(before), len(after)):
                raise ValueError('horizon_scan_steps exceeds the saved Planner forecast; select a covering horizon_steps')
            if start < last_fit_ns or start in seen or any(start + i * period not in measured for i in range(max(steps) + 1)):
                continue
            seen.add(start)
            lateral, yaw = measured[start]
            for h in steps:
                actual = _angle(measured[start + h * period][1] - yaw)
                predicted = _angle(before[h][2] - before[0][2])
                changed = _angle(after[h][2] - after[0][2] - predicted)
                for key in ('all', 'near_line') if abs(lateral) <= near_line_m else ('all',):
                    stats = groups[h][key]
                    stats['count'] += 1
                    stats['abs_yaw_error_rad'] += abs(_angle(predicted - actual))
                    stats['abs_planner_change_rad'] += abs(changed)
                    if abs(actual) > 1e-6:
                        stats['signed_turns'] += 1
                        stats['sign_correct'] += int(actual * predicted > 0.)
    for cohort in groups.values():
        for stats in cohort.values():
            stats['turn_sign_accuracy'] = stats['sign_correct'] / stats['signed_turns'] if stats['signed_turns'] else None
            for name in ('abs_yaw_error_rad', 'abs_planner_change_rad'):
                total = stats.pop(name)
                stats['mean_' + name] = total / stats['count'] if stats['count'] else None
    return {'common_origins': len(seen), 'period_ns': period, 'by_steps': groups}
