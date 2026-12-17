"""Score measured W249-type deficits and W166 revisits without treating forecasts as outcomes."""
from __future__ import annotations

import json
import math
from collections import Counter


def _measured(row):
    actual, goal = row['measured_delta'], row['command_delta']
    e = row['measured_error']
    return dict(window=row['window_id'], version=row['exec_version'], measured_dx_cm=100*actual[0],
                target_dx_cm=100*goal[0], forward_error_cm=100*e[0], measured_yaw_deg=math.degrees(actual[2]),
                target_yaw_deg=math.degrees(goal[2]), yaw_error_deg=math.degrees(e[2]),
                forward_tracking_ok=abs(e[0]) <= .01, yaw_tracking_ok=abs(e[2]) <= .02,
                materially_slow=goal[0] > 0 and e[0] < -.01, retreat=goal[0] > 0 and actual[0] < 0)


def _bend(rows, first):
    if any(w not in rows for w in range(first, first+4)):
        return None
    group = [rows[w] for w in range(first, first+4)]
    measured = [_measured(r) for r in group]
    return dict(windows=measured, target_yaw_deg=sum(r['target_yaw_deg'] for r in measured),
                measured_yaw_deg=sum(r['measured_yaw_deg'] for r in measured),
                forward_error_cm=sum(r['forward_error_cm'] for r in measured),
                best_written_at_group_end=group[-1].get('lex_best_written'),
                hard_slots_at_group_end=group[-1].get('lex_protected_slots'))


def window_report(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError('empty calibration log')
    by_id = {r['window_id']: r for r in rows}
    if len(by_id) != len(rows) or len({r['sequence_id'] for r in rows}) != 1:
        raise ValueError('expected unique window ids in a single Gerono execution')
    solves = [r for r in rows if 'first_level_resolves' in r]
    constraint_batches, constraint_labels = Counter(), Counter()
    for r in solves:
        labels = [label.split(':', 1)[0] for label in r['active_constraints']]
        constraint_batches.update(set(labels))
        constraint_labels.update(labels)
    def event(r):
        follow = []
        for i in range(r['window_id']+1, r['window_id']+5):
            sample = by_id.get(i)
            if sample is None or sample['exec_version'] != r['new_version']:
                break
            follow.append(_measured(sample))
        previous = [_measured(by_id[w]) for w in r['batch_window_ids']]
        mask = r['lex_forward_slow']
        wm_change = r['lex_wm_dx_change_last_trial']
        committed = r['planner_step_applied']
        return dict(decision_window=r['window_id'], committed=committed, status=r['status'],
                    batch=previous, material_slow_mask=mask, forward_deficit_cm=-sum(x['forward_error_cm'] for x in previous),
                    linear_predicted_dx_change_m=r['lex_linear_dx_change'],
                    wm_last_candidate_dx_change_m=wm_change,
                    wm_committed_positive_on_all_slow_subwindows=(all(d>0 for m in wm_change for d,s in zip(m,mask) if s)
                                                               if committed and wm_change is not None else None),
                    next_executions=follow,
                    windows_to_first_forward_tracking=next((i for i,x in enumerate(follow, 1)
                        if x['target_dx_cm']>0 and x['forward_tracking_ok']), None),
                    windows_to_first_forward_and_yaw_tracking=next((i for i,x in enumerate(follow, 1)
                        if x['target_dx_cm']>0 and x['forward_tracking_ok'] and x['yaw_tracking_ok']), None))
    slow_events = [event(r) for r in solves if any(r['lex_forward_slow'])]
    by_lap = {}
    for lap in sorted({r['lap'] for r in rows}):
        group = [r for r in rows if r['lap'] == lap]
        by_lap[lap] = dict(windows=len(group), status=dict(Counter(r['status'] for r in group)),
                           retreat_window_ids=[r['window_id'] for r in group if _measured(r)['retreat']],
                           slow_window_count=sum(_measured(r)['materially_slow'] for r in group))
    slot_changes = []
    for r in solves:
        v = [r['lex_memory_size'], r['lex_achieved_slots'], r['lex_protected_slots']]
        if not slot_changes or slot_changes[-1][1:] != v:
            slot_changes.append([r['window_id'], *v])
    w249 = next((r for r in solves if 249 in r['batch_window_ids']), None)
    return dict(source=str(path), windows=len(rows), laps=by_lap, decisions=len(solves),
                committed=sum(r['planner_step_applied'] for r in rows), rejected=sum(r['status']=='rejected' for r in rows),
                final_rejection_reasons=dict(Counter(r['rejection'] for r in solves if not r['accepted'])),
                first_level_resolves=sum(r['first_level_resolves'] for r in solves),
                first_level_active_batches=sum(bool(r['active_constraints']) for r in solves),
                active_constraint_batches=dict(constraint_batches), active_constraint_labels=dict(constraint_labels),
                fraction_of_solves_with_active_constraint={kind: constraint_batches[kind]/len(solves)
                    for kind in ('frame', 'slot')} if solves else {},
                forward_guard_batches=sum(r['lex_forward_checks']>0 for r in solves),
                forward_blocked_batches=sum(r['lex_forward_rejections']>0 for r in solves),
                forward_candidate_rejections=sum(r['lex_forward_rejections'] for r in solves),
                backtracks=sum(r['backtracks'] for r in solves), backtracked_batches=sum(r['backtracks']>0 for r in solves),
                best_writes=sum(r['lex_best_written'] for r in solves),
                best_write_definition='Includes first measured baselines and improved revisits; the log does not distinguish them.',
                slot_changes_window_size_achieved_protected=slot_changes,
                W166_four_windows=[_bend(by_id,166), _bend(by_id,374)],
                W249_batch=event(w249) if w249 else None, slow_events=slow_events,
                interpretation='Following windows cover up to four executions of the resulting version. They are subsequent observations, not paired same-start effects. Null recovery is censored at the end of that interval.')
