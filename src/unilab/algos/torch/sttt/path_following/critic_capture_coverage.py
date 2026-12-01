"""Offline evidence at the actual intervention, not at a neighbouring training window."""
from __future__ import annotations

from collections import Counter
from typing import Any, TypedDict

import torch

from .critic_pretraining import (
    CROSSED, SETTLED, _fork_row, _fragments, qualified_fork_pairs,
)
from .critic_replenishment import classify_approach


class Approach(TypedDict):
    lateral_m: float
    heading_rad: float
    inward_m_s: float | None


def measure_fork_approach(errors: torch.Tensor, index: int, dt: float) -> Approach:
    """Signed path error and mean inward speed over the preceding ~100 ms of one fragment."""
    lag = max(1, round(.1 / dt))
    lateral, heading = errors[index].tolist()
    speed = None
    if index >= lag:
        history = errors[index - lag:index + 1, 0]
        if (history * lateral > 0).all() and abs(lateral) < abs(float(history[-2])):
            measured = (abs(float(history[0])) - abs(lateral)) / (lag * dt)
            if measured > 0:
                speed = measured
    return Approach(lateral_m=lateral, heading_rad=heading, inward_m_s=speed)


def summarize_fork_outcome(samples, decision, future_errors, dt, ranking):
    index = _fork_row(samples, decision)
    if index is None:
        return None
    label = int(samples.outcome[index])
    inside = ((future_errors[:, 0].abs() <= ranking.settled_lateral_m)
              & (future_errors[:, 1].abs() <= ranking.settled_heading_rad))
    outside = torch.where(~inside)[0]
    first = int(outside[-1]) + 1 if len(outside) else 0
    # Endpoints bound physical intervals; a single in-band endpoint is zero elapsed seconds.
    return dict(outcome={SETTLED: 'settled', CROSSED: 'crossed'}.get(label, 'other'),
                cost=float(samples.target[index]), end_in_band_s=max(0, len(inside) - first - 1) * dt)


def approach_candidates(errors, ids, case, dt, radius, origin, settled):
    """Only prefixes of the actual, unchanged pre-fork command program can be replayed."""
    for i, decision in enumerate(ids):
        if not case['approach_start_step'] < decision <= case['decision_step']:
            continue
        approach = measure_fork_approach(errors, i, dt)
        y = approach['lateral_m']
        if approach['inward_m_s'] is not None and abs(y) <= radius and y * case['yaw_rate_rad_s'] < 0:
            yield dict(**approach, origin_id=origin, case=dict(case, decision_step=decision),
                       settled=settled and decision == case['decision_step'])


def inspect_fork(episode, samples, task, ranking, *, candidates=False):
    provenance = episode.provenance
    receipt = provenance['critic_branch']
    decision, dt = receipt['decision_transition_id'], provenance['ctrl_dt']
    program, trajectory = provenance['capture_program'], provenance['trajectory']
    if trajectory['kind'] != 'straight' or any(e['active'] for e in provenance['payload_events']):
        raise ValueError('supplement requires nominal straight-line captures')
    case = {k: trajectory[k] for k in ('initial_lateral_m', 'initial_heading_rad')}
    case.update(yaw_rate_rad_s=program['yaw_rate_rad_s'], approach_start_step=program['approach_start_step'],
                decision_step=decision)
    record: dict[str, Any] = dict(settled_window_steps=samples.transition_ids[samples.outcome == SETTLED].tolist(),
                                  decision_step=decision, approach=None, result=None)
    for run in _fragments(episode, round(dt * 1e9)):
        if not run[0].transition_id <= decision <= run[-1].transition_id:
            continue
        i = decision - run[0].transition_id
        errors = torch.cat([row.path.errors() for row in run] + [run[-1].next_path.errors()])
        record['approach'] = measure_fork_approach(errors, i, dt)
        record['result'] = summarize_fork_outcome(samples, decision, errors[i:i + task.return_horizon_steps + 1], dt, ranking)
        options = []
        if candidates and receipt['branch'] == 'continue_turn' and record['result'] is not None:
            options = list(approach_candidates(errors, range(run[0].transition_id, decision + 1), case,
                           dt, min(ranking.near_line_m, program['near_line_m']), receipt['origin_id'],
                           record['result']['outcome'] == 'settled'))
        return record, options
    return record, []


def summarize_capture_coverage(samples, records, criteria=None):
    """One physical fork per observation; family-level coverage counts independent resets."""
    pairs, evidence = qualified_fork_pairs(samples)
    forks, settled_families, sides = [], set(), set()
    winners = Counter()
    winner_families = {b: set() for b in ('continue_turn', 'reduce_turn')}
    for i, _, j, _, winner in pairs:
        a, b = records[i], records[j]
        if a['family'] != b['family'] or a['approach'] != b['approach']:
            raise ValueError('the two branches disagree on predecision measurements or reset family')
        origin = samples[i].evidence['critic_branch']['origin_id']
        approach = a['approach']
        group = None
        if criteria and approach['inward_m_s'] is not None:
            group = classify_approach(approach['lateral_m'], approach['inward_m_s'], criteria)
        if any(r['result']['outcome'] == 'settled' for r in (a, b)):
            settled_families.add(a['family'])
            sides.add('left' if approach['lateral_m'] > 0 else 'right')
        winners[winner] += 1
        winner_families[winner].add(a['family'])
        forks.append(dict(origin_id=origin, family=a['family'], approach=approach, measured_group=group,
                          intended_group=a['group'], lower_cost=winner, continue_turn=a, reduce_turn=b))
    return {**evidence, 'forks': forks, 'settled_reset_families': len(settled_families),
            'settled_sides': sorted(sides), 'lower_cost_counts': dict(winners),
            'lower_cost_families': {k: len(v) for k, v in winner_families.items()}}
