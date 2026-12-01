"""Select fixed straight-path capture proposals from old training-prefix measurements only."""
from __future__ import annotations

from bisect import bisect_right
from itertools import product
import math
from typing import NamedTuple


class _Case(NamedTuple):
    initial_lateral_m: float
    initial_heading_rad: float
    approach_start_step: int
    decision_step: int
    yaw_rate_rad_s: float

    def reflected(self):
        return self._replace(initial_lateral_m=-self.initial_lateral_m, initial_heading_rad=-self.initial_heading_rad,
                             yaw_rate_rad_s=-self.yaw_rate_rad_s)


class _Prefix(NamedTuple):
    case: _Case
    lateral_m: float
    heading_rad: float
    inward_m_s: float
    settled: bool
    origin_id: str


_SCENARIOS = ('left_slow', 'left_fast', 'right_slow', 'right_fast')
# Require both a 1 mm difference in inward travel over 100 ms and a relative speed contrast.
_MIN_SPEED_GAP_M_S = .01
_MIN_SPEED_RATIO = 1.5


def classify_approach(lateral_m, inward_m_s, criteria) -> str | None:
    """Classify a newly *measured*, same-side approach, never a command or case name."""
    if lateral_m is None or inward_m_s is None or not math.isfinite(inward_m_s) or inward_m_s <= 0:
        return None
    lo, hi = criteria['lateral_band_m']
    radius = abs(lateral_m)
    if not (criteria['crossing_deadband_m'] < radius and lo <= radius <= hi):
        return None
    side = 'left' if lateral_m > 0 else 'right'
    if inward_m_s <= criteria['slow_max_m_s']:
        return f'{side}_slow'
    if inward_m_s >= criteria['fast_min_m_s']:
        return f'{side}_fast'
    return None  # Do not force a label on an approach in the gap between the two groups.


def _extremes(rows, *, fast):
    """Extreme speeds by settlement status; keep an alternative if the two ends share a schedule."""
    found = {True: set(), False: set()}
    result = [None]  # This cell can instead use the opposite side's parameters, explicitly as a proposal.
    for row in sorted(rows, key=lambda r: -r.inward_m_s if fast else r.inward_m_s):
        seen = found[row.settled]
        if len(seen) < 2 and row.case not in seen:
            seen.add(row.case)
            result.append(row)
    return result


def choose_cases(candidates, ranking) -> tuple[dict[str, dict], dict]:
    """Choose four distinct schedules, not four presumed outcomes.

    The archive reader supplies only straight-path old TRAIN rows whose case ends at the
    measured tick (approach_start_step < tick <= original decision). The ~100 ms lookback
    must be contiguous real poses, on one side, with both net and current inward motion.
    `settled` is evidence only at the actual old fork, never at an earlier proposed fork.
    Source-policy command limits, including reflected yaw, are checked by the batch owner.
    """
    deadband, near = ranking.crossing_deadband_m, ranking.near_line_m
    rows = []
    for raw in candidates:
        row = _Prefix(**{**raw, 'case': _Case(**raw['case'])})
        case = row.case
        if (type(case.approach_start_step) is not int or type(case.decision_step) is not int
                or not 0 <= case.approach_start_step < case.decision_step):
            raise ValueError('training prefix needs a signed-turn command before its decision')
        if row.inward_m_s is None:
            continue  # The archive reader cannot measure a speed over a broken or short lookback.
        if (all(math.isfinite(v) for v in (row.inward_m_s, row.heading_rad, case.initial_lateral_m,
                                           case.initial_heading_rad, case.yaw_rate_rad_s))
                and deadband < abs(row.lateral_m) <= near and row.inward_m_s > 0
                and row.lateral_m * case.yaw_rate_rad_s < 0):
            rows.append(row)

    # At most one deadband of absolute offset difference across all measured anchors. Sweep
    # the lower edge; ordering by the physical row as well makes ties independent of IO order.
    rows.sort(key=lambda r: (abs(r.lateral_m), r))
    radii = [abs(row.lateral_m) for row in rows]
    best = None
    best_score = None
    for i, lo in enumerate(radii):
        if i and lo == radii[i - 1]:
            continue
        stop = bisect_right(radii, lo + deadband, lo=i)
        sides = ([], [])
        for j in range(i, stop):
            row = rows[j]
            sides[row.lateral_m < 0].append(row)
        groups = [_extremes(side, fast=fast) for side in sides for fast in (False, True)]
        for cells in product(*groups):
            slow = [r.inward_m_s for r in cells[::2] if r is not None]
            fast = [r.inward_m_s for r in cells[1::2] if r is not None]
            if not slow or not fast:
                continue
            lower, upper = max(slow), min(fast)
            gap = upper - lower
            if gap < _MIN_SPEED_GAP_M_S or upper < lower * _MIN_SPEED_RATIO:
                continue
            # Each missing cell borrows *parameters*, not measurements, from its speed mate.
            schedules = tuple(r.case if r is not None else cells[k ^ 2].case.reflected()
                              for k, r in enumerate(cells))
            if len(set(schedules)) != 4:
                continue
            observed = [r for r in cells if r is not None]
            offsets = [abs(r.lateral_m) for r in observed]
            score = (len(observed), len({r.origin_id for r in observed if r.settled}), gap, min(offsets) - max(offsets))
            if best_score is None or score > best_score:
                best_score = score
                best = cells, schedules, lower, upper, min(offsets), max(offsets)
    if best is None:
        raise ValueError('no distinct training-prefix schedules with matched lateral offsets and separated inward speeds')

    cells, schedules, lower, upper, lo, hi = best
    center, split = (lo + hi) / 2, (lower + upper) / 2
    # Admit seed-to-seed variation around the exemplars, but keep a speed gap and a
    # common lateral band. Include both observed endpoints despite binary roundoff.
    criteria = dict(lateral_band_m=[max(deadband, min(lo, center - deadband / 2)),
                                    min(near, max(hi, center + deadband / 2))],
                    crossing_deadband_m=deadband, speed_split_m_s=split,
                    slow_max_m_s=(lower + split) / 2, fast_min_m_s=(split + upper) / 2,
                    measured_slow_max_m_s=lower, measured_fast_min_m_s=upper, sources={})
    for k, (scenario, row) in enumerate(zip(_SCENARIOS, cells, strict=True)):
        if row is None:
            criteria['sources'][scenario] = dict(kind='straight_path_reflection_proposal', from_scenario=_SCENARIOS[k ^ 2])
        else:
            criteria['sources'][scenario] = dict(kind='measured_training_prefix', origin_id=row.origin_id,
                                                  decision_step=row.case.decision_step, lateral_m=row.lateral_m,
                                                  heading_rad=row.heading_rad, inward_m_s=row.inward_m_s,
                                                  settled_at_old_fork=row.settled)
    return {name: case._asdict() for name, case in zip(_SCENARIOS, schedules, strict=True)}, criteria
