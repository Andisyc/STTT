"""Offline selection: match real approach geometries, distinguish proposals from observations."""
import math

import pytest

from unilab.algos.torch.sttt.path_following.critic_pretraining import RankingConfig
from unilab.algos.torch.sttt.path_following.critic_replenishment import choose_cases, classify_approach


RANKING = RankingConfig(near_line_m=.30, crossing_deadband_m=.02, settled_lateral_m=.05,
                        settled_heading_rad=.15, dwell_steps=10, minimum_dwell_progress_m=.02,
                        minimum_pairs=5, minimum_accuracy=.65)


def prefix(lateral, speed, step, *, settled=False, yaw=None):
    sign = math.copysign(1, lateral)
    return dict(case=dict(initial_lateral_m=.16 * sign, initial_heading_rad=-.08 * sign,
                          approach_start_step=2, decision_step=step, yaw_rate_rad_s=-.3 * sign if yaw is None else yaw),
                lateral_m=lateral, heading_rad=-.1 * sign, inward_m_s=speed,
                settled=settled, origin_id=f'{sign}:{step}')


def test_prefers_real_four_way_geometry_and_keeps_a_settled_fork_anchor():
    rows = [prefix(.10, .05, 7, settled=True), prefix(.11, .25, 13),
            prefix(-.108, .04, 9), prefix(-.105, .28, 16)]
    distractors = [prefix(.102, .01, 5), prefix(.28, .9, 22), prefix(.108, 1.1, 17, yaw=.4)]
    cases, criteria = choose_cases(reversed(rows + distractors), RANKING)
    assert (cases, criteria) == choose_cases(rows + distractors, RANKING)
    for (name, case), row in zip(cases.items(), rows, strict=True):
        assert case == row['case']
        assert classify_approach(row['lateral_m'], row['inward_m_s'], criteria) == name
        assert criteria['sources'][name]['kind'] == 'measured_training_prefix'
    assert criteria['sources']['left_slow']['settled_at_old_fork']
    assert criteria['measured_slow_max_m_s'] == .05 and criteria['measured_fast_min_m_s'] == .25
    assert criteria['speed_split_m_s'] == pytest.approx(.15)
    assert classify_approach(.28, .25, criteria) is None  # Near the line, but not comparable.
    assert classify_approach(.1, criteria['speed_split_m_s'], criteria) is None
    for speed in (0., -.05, math.nan):
        assert classify_approach(-.1, speed, criteria) is None


def test_one_sided_training_only_reflects_parameters_not_observations_or_outcomes():
    slow, fast = prefix(-.14, .07, 8, settled=True), prefix(-.145, .22, 10)
    cases, criteria = choose_cases([slow, fast], RANKING)
    for speed, row in [('slow', slow), ('fast', fast)]:
        named = 'right_' + speed
        assert cases[named] == row['case']
        reflection = cases['left_' + speed]
        assert reflection == {**row['case'], 'initial_lateral_m': .16, 'initial_heading_rad': -.08,
                              'yaw_rate_rad_s': -.3}
        assert criteria['sources']['left_' + speed] == {'kind': 'straight_path_reflection_proposal', 'from_scenario': named}
    # A proposed left-fast trial that actually comes in slowly is not left-fast evidence.
    assert classify_approach(.143, .06, criteria) == 'left_slow'


def test_partial_coverage_uses_available_measurement_instead_of_reflection():
    extra = prefix(-.098, .25, 20)
    cases, criteria = choose_cases([prefix(.1, .05, 7), prefix(.104, .20, 14), extra], RANKING)
    assert cases['right_fast'] == extra['case']
    assert criteria['sources']['right_fast']['origin_id'] == extra['origin_id']
    assert criteria['sources']['right_slow']['from_scenario'] == 'left_slow'


@pytest.mark.parametrize('second', [prefix(.105, .071, 9),  # Insufficient speed separation.
                                    prefix(.105, .25, 7),   # Same control schedule, different response.
                                    prefix(.28, .25, 9),    # Different physical offset.
                                    prefix(.015, .25, 9), prefix(.105, .25, 9, yaw=.4),
                                    prefix(.105, -.12, 9), prefix(.105, None, 9), prefix(.105, math.nan, 9)])
def test_unusable_training_prefixes_do_not_become_a_batch(second):
    with pytest.raises(ValueError, match='matched lateral offsets and separated inward speeds'):
        choose_cases([prefix(.10, .07, 7), second], RANKING)
