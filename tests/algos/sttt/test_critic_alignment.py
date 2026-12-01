"""Exercise the existing policy/session hooks with analytical sensor I/O, not robot dynamics."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import gc
import hashlib
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from test_latent_world_model import parts
from test_path_following_runtime import DelayedPoses, ROOT, SyntheticEnv, create_session
from test_planner_wm_lora import legacy_parts, one_thread as one_thread
from unilab.algos.torch.sttt.path_following.critic_capture import CriticCaptureProgram
from unilab.algos.torch.sttt.path_following.critic_data import load_critic_episode
from unilab.algos.torch.sttt.world_model.checkpoint import save_world_model


class _DelayedReceipts(DelayedPoses):
    """Receive t's raw poses one tick later still; never back-date their arrival."""

    def reset(self):
        super().reset()
        self.previous = ()

    def complete_step(self, control):
        update = super().complete_step(control)
        old, self.previous = self.previous, update.received_poses
        return replace(update, received_poses=tuple(replace(r, available_at_ns=control.end_ns) for r in old))


@pytest.mark.parametrize(('legacy', 'delay'), [(False, 0), (True, 2)])
def test_capture_joins_real_successor_query_and_preserves_physical_clock(tmp_path, legacy, delay):
    case, _, contract, model, _ = legacy_parts(tmp_path) if legacy else parts(tmp_path / 'inputs')
    wm = save_world_model(tmp_path / 'wm.pt', model, contract, training_state={})
    node = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_wm_lora.yaml')
    node.checkpoint_path = str(wm)
    node.critic_episode_path = str(tmp_path / 'episode.pt')
    node.pose.odometry_source = 'simulation'
    node.learning = {'online': {'adapt_world_model': False, 'adapt_planner': False}}
    case.cfg.path_following = node
    case.cfg.online_adaptation.enabled = False
    case.deps['create_pose_runtime'] = lambda env, config: _DelayedReceipts(env, config, delay=delay)
    session = create_session(case)
    session.set_autoreset(False)
    controller = session.controller
    actual, inputs = [], []
    transform = controller.playback.future_transform

    def capture(query):
        inputs.append(tuple(v.detach().clone() for v in (query.observation_history, query.action_history,
                                                         query.history_valid_mask, query.command)))
        return transform(query)

    controller.playback.future_transform = capture
    try:
        for i in range(7):
            session.env.state.info.update(runtime_payload_active=np.array([i >= 2]),
                                          runtime_payload_added_mass_kg=np.array([1.5 if i >= 2 else 0.]))
            session.step_once()
            actual.append(torch.as_tensor(session.env.state.info['current_actions']).float().clone())
        # Capture must not project any old pose or perturb live progress when successor commands arrive.
        assert controller.collector.reference.current_state.pose[0, 0].item() == pytest.approx((7-delay)*.01, abs=1e-6)
    finally:
        session.close()
    episode = load_critic_episode(tmp_path / 'episode.pt')
    assert episode.outcome == 'recording_cut'
    assert episode.wm_checkpoint_sha256 == hashlib.sha256(wm.read_bytes()).hexdigest()
    assert episode.policy_checkpoint_sha256 == contract['source']['checkpoint_sha256']
    assert episode.provenance['payload_events'] == [dict(transition_id=0, active=False, added_mass_kg=0.),
                                                   dict(transition_id=2, active=True, added_mass_kg=1.5)]
    ids = [row.transition_id for row in episode.samples]
    assert ids == list(range(min(6, 7-delay)))  # No invented final action/command, no extrapolated pose.
    for row in episode.samples:
        i = row.transition_id
        assert (row.start_ns, row.end_ns) == (20_000_000*i, 20_000_000*(i+1))
        for query, t in ((row.current, i), (row.next, i+1)):
            for value, expected in zip((query.observation_history, query.action_history, query.history_valid_mask,
                                        query.command), inputs[t], strict=True):
                torch.testing.assert_close(value, expected, atol=0, rtol=0)
            assert bool(query.ego_valid[0, -1, 0]) == (t >= 2)
            assert torch.count_nonzero(query.previous_env_actions[:, :1]).item() == 0
        torch.testing.assert_close(row.env_action, actual[i], atol=0, rtol=0)
        assert row.path.reference is row.next_path.reference
        assert row.path.pose[0, 0].item() == pytest.approx(i*.01, abs=1e-6)
        assert row.next_path.pose[0, 0].item() == pytest.approx((i+1)*.01, abs=1e-6)


def test_terminal_and_reset_never_form_a_cross_episode_pair(tmp_path):
    case, _, contract, model, _ = parts(tmp_path / 'inputs')
    wm = save_world_model(tmp_path / 'wm.pt', model, contract, training_state={})
    node = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_wm_lora.yaml')
    node.checkpoint_path = str(wm)
    node.critic_episode_path = str(tmp_path / 'capture.pt')
    node.pose.odometry_source = 'simulation'
    node.learning = {'online': {'adapt_world_model': False, 'adapt_planner': False}}
    case.cfg.path_following = node
    case.cfg.online_adaptation.enabled = False
    session = create_session(case)
    session.set_autoreset(False)
    try:
        session.step_once()
        case.wrappers[-1].terminal_next = True
        session.step_once()
        session.reset()
        session.step_once()
        session.step_once()
    finally:
        session.close()
    with pytest.raises(RuntimeError, match='closed FADA playback session'):
        session.step_once()
    controller = weakref.ref(session.controller)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        del session
        assert controller() is None, 'closed capture controller still needs cyclic GC'
    finally:
        if gc_was_enabled:
            gc.enable()
    first, second = [load_critic_episode(tmp_path / name) for name in ('capture.pt', 'capture.0001.pt')]
    assert (first.outcome, second.outcome) == ('terminated', 'recording_cut')
    assert first.episode_id != second.episode_id
    a, b = first.samples[0], second.samples[0]
    assert len(first.samples) == len(second.samples) == 1
    assert a.transition_id == b.transition_id == a.start_ns == b.start_ns == 0
    assert b.sequence_id > a.sequence_id and b.tracking_epoch > a.tracking_epoch
    assert not a.current.ego_valid.any() and not b.current.ego_valid.any()


class _MeasuredApproach(SyntheticEnv):
    """Analytical physical I/O only. State includes height even though the policy does not see it."""

    def __init__(self, override, height, trace):
        self.trace = trace
        super().__init__(override)
        self.height = height

    def get_base_pos(self):
        y = .003 * self.tick if self.trace is None else self.trace[self.tick] - self.trace[0]
        return np.array([[.01 * self.tick, y, self.height]], dtype=np.float64)

    def capture_rollout_snapshot(self):
        state = np.concatenate((self.get_base_pos(), self.get_base_quat(), self.get_base_ang_vel(),
                                self.get_dof_pos(), self.get_dof_vel()), axis=1)
        return SimpleNamespace(backend_state={'physics_state': state})


@pytest.fixture
def branch_session(tmp_path):
    case, _, contract, model, _ = parts(tmp_path / 'inputs')
    wm = save_world_model(tmp_path / 'wm.pt', model, contract, training_state={})
    digest = contract['source']['checkpoint_sha256']
    loader = case.deps['load_fada_policy']
    # A clean playback session owns its own policy (including the zero-start adapter modules).
    case.deps['load_fada_policy'] = lambda *a, **kw: deepcopy(loader(*a, **kw))
    case.cfg.env.commands.vel_limit = [[.4, 0., 0.], [.4, 0., 0.]]  # sampling, NOT policy support

    def create(name, branch, *, lateral=-.02, near=.015, yaw=.5, height=.8, delay=0, delayed_ego=False,
               trace=None, trigger=None, decision=3):
        node = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_wm_lora.yaml')
        node.checkpoint_path = str(wm)
        archive = tmp_path / f'{name}.pt'
        node.critic_episode_path = str(archive)
        node.pose.odometry_source = 'simulation'
        node.learning = {'online': {'adapt_world_model': False, 'adapt_planner': False,
                                    'trajectory': {'initial_lateral_m': lateral}}}
        node.critic_capture = dict(branch=branch, yaw_rate_rad_s=yaw, approach_start_step=1,
            decision_step=decision, near_line_m=near, source_command_bounds=dict(policy_sha256=digest,
            ranges=[[-.6, 1.], [-.4, .4], [-.8, .8]]))
        if trigger is not None:
            node.critic_capture.trigger = trigger
        case.cfg.path_following = node
        case.cfg.online_adaptation.enabled = False
        case.deps['create_env'] = lambda *_, env_cfg_override, **__: _MeasuredApproach(env_cfg_override, height, trace)
        poses = _DelayedReceipts if delayed_ego else DelayedPoses
        case.deps['create_pose_runtime'] = lambda env, config: poses(env, config, delay=delay)
        session = create_session(case)
        session.set_autoreset(False)
        return session, archive
    return create


def test_physical_fork_changes_one_planner_command_and_executed_env_action(branch_session):
    def execute(name, branch, **conditions):
        session, archive = branch_session(name, branch, **conditions)
        actual = []
        try:
            for step in range(6):
                if step <= 3:
                    assert session.controller.critic_branch_receipt is None
                session.step_once()
                actual.append(torch.as_tensor(session.env.state.info['current_actions']).float().clone())
            receipt = session.controller.critic_branch_receipt
        finally:
            session.close()
        episode = load_critic_episode(archive)
        assert receipt == episode.provenance['critic_branch']
        assert receipt['decision_transition_id'] == 3 and receipt['branch'] == branch
        program = episode.provenance['capture_program']
        assert program['branch'] == branch and program['source_command_bounds']['policy_sha256'] == episode.policy_checkpoint_sha256
        assert program['source_command_bounds']['ranges'][2] == [-.8, .8]
        assert episode.wm_updates == episode.planner_updates == 0
        for row in episode.samples:
            torch.testing.assert_close(row.env_action, actual[row.transition_id], atol=0, rtol=0)
        return receipt['origin_id'], episode

    origin, continuing = execute('continuing', 'continue_turn')
    same, reducing = execute('reducing', 'reduce_turn')
    assert same == origin and reducing.episode_id != continuing.episode_id
    assert [r.transition_id for r in continuing.samples] == [0, 1, 2, 3, 4]
    for i, (a, b) in enumerate(zip(continuing.samples, reducing.samples, strict=True)):
        assert a.current.command[0, 2].item() == (0.5 if i in (1, 2, 3) else 0.)
        assert b.current.command[0, 2].item() == (0.5 if i in (1, 2) else 0.)
        if i == 3:
            assert (a.start_ns, a.end_ns) == (60_000_000, 80_000_000)
            assert a.path.errors()[0, 0].item() == pytest.approx(-.011, abs=1e-6)
            torch.testing.assert_close(a.current.command[:, 3:], b.current.command[:, 3:], atol=0, rtol=0)
            assert not torch.equal(a.env_action, b.env_action)
        else:
            torch.testing.assert_close(a.current.command, b.current.command, atol=0, rtol=0)
        if i < 3:
            torch.testing.assert_close(a.env_action, b.env_action, atol=0, rtol=0)
    # Neither same seed nor matching policy inputs or physical pose alone establishes a common fork.
    other_native, _ = execute('height', 'continue_turn', height=np.nextafter(.8, 1.))
    other_history, _ = execute('late_ego', 'continue_turn', delayed_ego=True)
    assert len({origin, other_native, other_history}) == 3


@pytest.mark.parametrize('conditions', [
    {'lateral': .001, 'yaw': -.5},  # near but receding
    {'lateral': -.008},              # crossed between the two poses
    {'near': .005},                  # approaching but still too far
    {'yaw': -.5},                    # yaw command points away
    {'delay': 1},                    # aligned poses too old for this action
])
def test_invalid_measured_approach_fails_before_fork_action(branch_session, conditions):
    session, _ = branch_session('rejected', 'continue_turn', **conditions)
    try:
        for _ in range(3):
            session.step_once()
        with pytest.raises(ValueError, match='critic fork'):
            session.step_once()
        assert session.env.tick == 3
        assert session.controller.critic_branch_receipt is None
    finally:
        session.close()


def test_capture_uses_only_bound_source_ranges():
    digest = 'c' * 64
    spec = dict(branch='reduce_turn', yaw_rate_rad_s=.5, approach_start_step=0, decision_step=2, near_line_m=.1)
    embedded = {'source_profile': {'environment_config': {'commands': {'vel_limit': [[0., -.4, -.6], [.8, .4, .6]]}}}}

    def prepare(profile, **overrides):
        return CriticCaptureProgram.prepare({**spec, **overrides}, source_profile=profile, policy_digest=digest,
                                            command_dim=3, nominal_speed=.4)

    assert prepare(embedded).source_command_bounds.ranges == ((0., .8), (-.4, .4), (-.6, .6))
    with pytest.raises(ValueError, match='no source command bounds'):
        prepare({})
    with pytest.raises(ValueError, match='policy SHA256'):
        prepare({}, source_command_bounds=dict(policy_sha256='a' * 64, ranges=[[0., .8], [-.4, .4], [-.6, .6]]))
    with pytest.raises(ValueError, match='widen'):
        prepare(embedded, source_command_bounds=dict(policy_sha256=digest, ranges=[[0., .8], [-.4, .4], [-.7, .6]]))
    with pytest.raises(ValueError, match='exceeds'):
        prepare(embedded, yaw_rate_rad_s=.7)


# Replay the measured lateral error from seed 0, ticks 50..55; only the suffix is hypothetical.
_OUTWARD = (.0627686071, .0638950009, .0654016996, .0662331143, .0666000119, .0667659760)
_TRACE = (*_OUTWARD, .063, .0625, .062, .0615, .061)
_TRIGGER = dict(first_step=5, last_step=8, scenario='left_slow', lateral_band_m=[.04971868, .06971868],
                crossing_deadband_m=.01, slow_max_m_s=.0440244, fast_min_m_s=.1004303)


@pytest.mark.parametrize('branch', ['continue_turn', 'reduce_turn'])
def test_first_match_skips_outward_nominal_fork_then_resets(branch_session, branch):
    session, archive = branch_session('dynamic', branch, lateral=_TRACE[0], near=.08, yaw=-.28,
                                      trace=_TRACE, trigger=_TRIGGER, decision=5)
    try:
        for episode in range(2):
            if episode:
                session.reset()
            for step in range(9):
                session.step_once()
                receipt = session.controller.critic_branch_receipt
                if step < 6:
                    assert receipt is None
                else:
                    assert receipt['decision_transition_id'] == 6
    finally:
        session.close()
    for path in (archive, archive.with_name('dynamic.0001.pt')):
        rows = load_critic_episode(path).samples
        last_turn = 6 if branch == 'continue_turn' else 5
        assert [row.current.command[0, 2].item() for row in rows] == pytest.approx(
            [-.28 if 1 <= i <= last_turn else 0. for i in range(8)])


@pytest.mark.parametrize(('delay', 'last'), [(0, 5), (1, 8)])
def test_out_of_window_or_delayed_trigger_cannot_create_receipt(branch_session, delay, last):
    session, archive = branch_session('miss', 'reduce_turn', lateral=_TRACE[0], near=.08, yaw=-.28, trace=_TRACE,
                                      delay=delay, trigger=dict(_TRIGGER, last_step=last), decision=5)
    try:
        for _ in range(last + 1):
            session.step_once()
        assert session.controller.critic_branch_receipt is None
    finally:
        session.close()
    with pytest.raises(ValueError, match='trigger_missed.*missing critic_branch'):
        load_critic_episode(archive)


@pytest.mark.parametrize('override', [
    dict(first_step=True), dict(first_step=1), dict(last_step=4), dict(extra=True),
    dict(scenario='right_slow'), dict(lateral_band_m=[0., .07]), dict(lateral_band_m=[.05, .09]),
    dict(slow_max_m_s=.11), dict(fast_min_m_s=float('nan')), dict(crossing_deadband_m=False),
])
def test_invalid_trigger_is_rejected_before_capture(override):
    digest = 'a' * 64
    spec = dict(branch='continue_turn', approach_start_step=1, decision_step=5, near_line_m=.08,
                yaw_rate_rad_s=-.28, source_command_bounds=dict(policy_sha256=digest,
                ranges=[[0., .8], [-.4, .4], [-.6, .6]]), trigger=dict(_TRIGGER, **override))
    with pytest.raises(ValueError, match='trigger'):
        CriticCaptureProgram.prepare(spec, source_profile={}, policy_digest=digest, command_dim=3, nominal_speed=.4)
