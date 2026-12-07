"""Offline protocol regressions; no simulator, checkpoint training, or Gerono benchmark."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_command_runtime import bind_command_session, tiny_cpu_policy as tiny_cpu_policy
from unilab.algos.torch.sttt.path_following.command_evaluation import (
    VelocityScore, command_schedule, frozen_schedule, probe_gerono_window, straight_left_schedule,
)
from unilab.algos.torch.sttt.path_following.command_evaluation_probe import _matched_motion, direction_score
from unilab.visualization.demo_commands import FigureEightCommandConfig, FigureEightCommandProgram


def test_first_gerono_command_is_not_exposed_until_real_controller_has_drained(tmp_path):
    commands = np.asarray([[.3, 0, 0], [0, -.2, 0], [0, 0, .4], [0, 0, -.4]])
    eight = FigureEightCommandProgram.from_config(FigureEightCommandConfig(
        source='ttt_v14', width_m=4., height_m=2.), ctrl_dt=.02)
    phases = command_schedule(commands, 2, eight, approach_s=30.)
    session, ctl, worker, _ = bind_command_session(tmp_path / 'evaluation', capacity=4)
    try:
        schedule = frozen_schedule(ctl, 'adapted', phases)
        for expected in commands:
            phase = next(schedule)
            assert not ctl.frozen and phase.kind == 'calibration'
            np.testing.assert_array_equal(phase.target(0, eight), expected)
            session.info['commands'][:] = expected
            for _ in range(phase.steps):
                session.step_once()
        assert ctl.backlog == len(commands) and not worker.processed
        worker.release.set()
        approach = next(schedule)
        assert approach.kind == 'straight_approach' and approach.steps == 1500
        assert ctl.frozen and ctl.backlog == 0 and len(worker.processed) == len(commands)
        np.testing.assert_array_equal(approach.target(1499, eight), [.33, 0., 0.])
        holdout = next(schedule)
        assert holdout.kind == 'gerono_first_pass' and holdout.steps == eight.total_control_steps
        assert ctl.frozen and ctl.backlog == 0 and len(worker.processed) == len(commands)
        np.testing.assert_array_equal(holdout.target(0, eight), eight.commands[0])
        np.testing.assert_array_equal(holdout.target(eight.segment_steps, eight), eight.commands[1])
        for phase, expected in zip(schedule, commands, strict=True):
            assert phase.kind == 'old_command_retest'
            np.testing.assert_array_equal(phase.command, expected)
    finally:
        worker.release.set()
        session.close()


def test_velocity_errors_are_measured_against_desired_speeds_and_physical_time():
    score = VelocityScore()
    score.observe(np.array([1., 0., .5]), np.array([0., 2., .5]), 1.)
    score.observe(np.array([1., 0., .5]), np.array([3., 0., 0.]), 3.)
    result = score.summary()
    np.testing.assert_allclose(result['rmse'], [.5, 1., np.sqrt(3 / 16)])
    np.testing.assert_allclose(result['bias'], [-.25, .5, -.375])
    np.testing.assert_allclose(result['mae'], [.25, .5, .375])


def test_real_paired_direction_is_not_inferred_from_predicted_improvement():
    before = np.array([0., .3, np.pi - .01])
    target = np.array([0., 0., -np.pi + .01])
    after = np.array([0., .4, -np.pi + .02])
    report = direction_score(before, after, target, np.array([0., -.1, .03]), np.ones(3))
    np.testing.assert_allclose(report['real_direction'], [0., .1, .03], atol=1e-12)
    assert report['real_loss_after'] > report['real_loss_before'] > report['linearized_loss_after']
    assert report['direction_cosine_weighted'] < 0
    assert direction_score(before, before, target, np.zeros(3), np.ones(3))['direction_cosine_weighted'] is None


def test_return_to_straight_is_frozen_even_when_calibration_only_updated_wm(tmp_path):
    settings = dict(straight_command=[.4, 0, 0], left_command=[.3, 0, .5], straight_windows=1,
                    left_windows=2, return_windows=3)
    session, ctl, worker, _ = bind_command_session(tmp_path / 'retention')
    worker.publish = lambda: True  # All admitted windows update WM only.
    phases = straight_left_schedule(settings, worker.window_steps, SimpleNamespace(total_control_steps=36))
    schedule = frozen_schedule(ctl, 'adapted', phases)
    try:
        for count, expected in ((2, settings['straight_command']), (4, settings['left_command'])):
            phase = next(schedule)
            np.testing.assert_array_equal(phase.command, expected)
            assert phase.steps == count and not ctl.frozen
            session.info['commands'][:] = expected
            for _ in range(count):
                session.step_once()
        assert ctl.backlog == 3
        worker.release.set()
        first_return = next(schedule)
        assert ctl.frozen and ctl.backlog == 0 and ctl.processed_windows == 3 and ctl.updated_windows == 0
        assert first_return.kind == 'first_straight_return' and first_return.steps == 6
        np.testing.assert_array_equal(first_return.command, settings['straight_command'])
        session.info['commands'][:] = first_return.command
        for _ in range(first_return.steps):
            session.step_once()
        assert next(schedule).kind == 'gerono_first_pass' and ctl.admitted_windows == 3
    finally:
        worker.release.set()
        session.close()


def test_matched_direction_keeps_two_linear_estimates_separate_from_finite_wm_change():
    origin = np.zeros(3)
    after = np.array([0., 0., -.02])
    target = -after
    # A locally accurate anchored derivative need not make this applied step a useful correction.
    forecast = {'anchored_Jd': after, 'free_Jd': target, 'free_wm_before': [0, 0, .1], 'free_wm_after': [0, 0, .35]}
    report = _matched_motion(origin, after, target, forecast, np.ones(3))
    assert report['linear']['anchored']['direction_loss'] == pytest.approx(0., abs=1e-28)
    assert report['linear']['free']['direction_cosine_weighted'] == pytest.approx(-1.)
    assert report['free_nonlinear']['change'][2] == pytest.approx(.25)
    assert report['actual_residual_loss_improvement'] == pytest.approx(-.0006)


@pytest.mark.parametrize(('version', 'norm'), [(0, 1.), (1, 0.)])
def test_gerono_refuses_wm_only_or_zero_step_before_starting_physics(tmp_path, version, norm):
    log = tmp_path / 'windows.jsonl'
    log.write_text(json.dumps(dict(window_id=0, new_version=version, old_version=0, step_norm=norm)))
    cfg = SimpleNamespace(calibration_log=log.name, window_id=0, pose_source='simulation')
    with pytest.raises(ValueError, match='no applied Planner step'):
        probe_gerono_window(cfg, root_dir=tmp_path)
