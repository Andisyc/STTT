"""Command execution, delayed labels and async admission on the actual playback callbacks."""
from __future__ import annotations

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_path_following_runtime import DelayedPoses, create_session, runtime_case
from test_path_following_windows import aligned_step
from unilab.algos.torch.sttt.path_following.command_runtime import CommandTrackingController
from unilab.algos.torch.sttt.path_following.runtime import PathFollowingRuntimeConfig
from unilab.algos.torch.sttt.pose_data import PoseRuntimeConfig


class GatedWorker:
    """Deterministic scheduling seam: keep a learning job in flight across real policy queries."""

    window_steps = 2

    def __init__(self):
        self.release = Event()
        self.processed = []
        self.snapshot = (0, torch.tensor([0.]))

    def actor_snapshot(self):
        return self.snapshot

    def update_window(self, window):
        if not self.release.wait(15):
            raise TimeoutError("control did not release background worker")
        self.processed.append((window.sequence_id, window.window_id, window.actor_version))
        return SimpleNamespace(diagnostics={}, elapsed_s=0.)

    def publish(self):
        version = len(self.processed)
        self.snapshot = (version, torch.tensor([float(version)]))
        return True


def bind_command_session(directory, *, delay=0, capacity=4, window_steps=2):
    case = runtime_case(directory, enabled=False)
    session = create_session(case)
    playback = session.controller
    config = PathFollowingRuntimeConfig(window_steps, 16, capacity, 64, PoseRuntimeConfig())
    poses = DelayedPoses(session.env, config.pose, delay=delay)
    worker = GatedWorker()
    worker.window_steps = window_steps
    command = CommandTrackingController(playback, playback, session.env, worker, config, pose_runtime=poses)
    session.bind_controller(command)
    session.reset()
    return session, command, worker, poses


@pytest.fixture(autouse=True)
def tiny_cpu_policy():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_identification_clip_never_updates_planner_and_restores_actor(tmp_path):
    session, ctl, worker, _ = bind_command_session(tmp_path / "signed")
    worker._live_actor = torch.zeros(1)
    worker.layout = SimpleNamespace(copy_to_=lambda actor, value: actor.copy_(value))
    worker.release.set()
    rows = []
    ctl.on_window = rows.append
    try:
        with ctl.identification_actor(torch.tensor([.25])):
            for _ in range(worker.window_steps):
                session.step_once()
        assert rows[0].actor_version < 0 and rows[0].theta_exec.item() == .25
        assert not worker.processed and ctl.admitted_windows == 0
        with pytest.raises(ArithmeticError):
            with ctl.identification_actor(torch.tensor([-.25])):
                raise ArithmeticError()
        assert worker._live_actor.item() == worker.actor_snapshot()[1].item() == 0
        for _ in range(worker.window_steps):
            session.step_once()
        ctl.flush_learning()
        assert worker.processed == [(rows[-1].sequence_id, rows[-1].window_id, 0)]
    finally:
        session.close()


def test_turn_then_translate_and_delayed_label_do_not_change_query_or_actions(tmp_path):
    session, controller, worker, poses = bind_command_session(tmp_path / "cmd", delay=2)
    windows, commands, sources, applied = [], [], [], []
    controller.on_window = windows.append
    actual = []
    observe = controller.playback.future_transform

    def record(query):
        future = observe(query)
        actual.append(future[0].detach().clone())
        return future

    controller.playback.future_transform = record
    # Aligned labels can exist without any raw ego receipt available to the controller.
    original_complete = poses.complete_step
    poses.complete_step = lambda control: replace(original_complete(control), received_poses=())
    worker.release.set()
    try:
        velocities = [[0, 0, np.pi / .04], [1, 0, 0], [0, -.4, 0], [-.25, 0, -.2]]
        for velocity in velocities:
            session.info["commands"][:] = velocity
            full = session.official_adapter.command(session.info["commands"], session.info["gait_phase"])
            commands.append(full[0].numpy().copy())
            with torch.inference_mode():
                session.step_once()
            sources.append(controller.playback.last_source_action[0].numpy().copy())
            applied.append(session.info["current_actions"][0].copy())
        assert len(windows) == 1
        w = windows[0]
        assert w.window_id == w.actor_version == 0
        assert (w.start_pose.timestamp_ns, w.end_pose.timestamp_ns) == (0, 40_000_000)
        np.testing.assert_allclose(w.command_delta, [0, .02, np.pi / 2], atol=1e-7)
        np.testing.assert_allclose(w.measured_delta, [.02, .006, .02], atol=1e-7)
        assert w.segments == ((0, 2),)
        np.testing.assert_array_equal(w.segment_measured[0], w.measured_delta)
        np.testing.assert_array_equal(w.segment_targets[0], w.command_delta)
        np.testing.assert_array_equal(w.sequence["motion_valid"], [True, True])
        torch.testing.assert_close(w.references, torch.stack(actual[:2]))
        assert not w.references.requires_grad and not torch.is_inference(w.references)
        np.testing.assert_array_equal(w.sequence["commands"], commands[:2])
        np.testing.assert_array_equal(w.sequence["source_actions"], sources[:2])
        np.testing.assert_allclose(w.sequence["actions"], applied[:2], atol=1e-7)
        assert not np.allclose(w.sequence["actions"], w.sequence["source_actions"])
        torch.testing.assert_close(w.start.command, torch.from_numpy(commands[0])[None])
        np.testing.assert_array_equal(w.start.observation_history[0, -1], w.sequence["observations"][0])
        assert w.start.history_valid_mask.tolist() == [[False, False, False, True]]
        assert not w.start.ego_valid.any() and not w.sequence["ego_valid"].any()
        assert not torch.is_inference(w.start.observation_history)
    finally:
        session.close()


def test_freeze_drains_fifo_without_blocking_ticks_or_training_on_holdout(tmp_path):
    session, controller, worker, _ = bind_command_session(tmp_path / "async", delay=1, capacity=2)
    windows = []
    controller.on_window = windows.append
    try:
        # At ticks 3,5,7 windows 0,1,2 become aligned. The blocked worker has consumed no data.
        for _ in range(7):
            session.step_once()
        assert session.env.tick == 7 and worker.processed == []
        assert controller.admitted_windows == controller.peak_backlog == 2
        assert controller.rejected_windows == 1
        assert [int(w.theta_exec.item()) for w in windows] == [0, 0, 0]
        worker.release.set()
        controller.freeze_for_evaluation()  # Discard the partial execution and drain only the admitted FIFO.
        assert worker.processed == [(windows[0].sequence_id, i, 0) for i in range(2)]
        assert controller.updated_windows == 2 and controller.backlog == 0
        assert controller.discarded_windows["freeze_boundary"] == 1
        for _ in range(3):
            session.step_once()
        assert windows[-1].actor_version == 2 and windows[-1].theta_exec.item() == 2
        assert windows[-1].start_pose.timestamp_ns == 140_000_000
        assert windows[0].theta_exec.item() == 0 and worker.processed[-1][1] == 1
        session.reset()
        for _ in range(3):
            session.step_once()
        assert windows[-1].sequence_id != windows[0].sequence_id
        assert controller.updated_windows == controller.admitted_windows == len(worker.processed) == 2
    finally:
        worker.release.set()
        session.close()


@pytest.mark.parametrize("invalid", ["lost", "missing", "terminal"])
def test_incomplete_pose_window_never_updates(tmp_path, invalid):
    session, controller, worker, poses = bind_command_session(tmp_path / invalid)
    worker.release.set()
    try:
        poses.drop_initial = invalid == "missing"
        session.step_once()
        poses.lost = invalid == "lost"
        session.wrapped_env.terminal_next = invalid == "terminal"
        session.step_once()
        controller.freeze_for_evaluation()
        reason = {"lost": "localization_changed", "missing": "missing_pose_interval", "terminal": "terminal"}[invalid]
        assert controller.discarded_windows[reason] == 1
        assert controller.admitted_windows == 0 and worker.processed == []
    finally:
        session.close()


@pytest.mark.parametrize("case", ["reversal", "missing_boundary", "multiple_reversals", "phase_only"])
def test_segment_evidence_and_sparse_wm_supervision(tmp_path, case):
    session, controller, worker, poses = bind_command_session(tmp_path / case, window_steps=4)
    windows = []
    controller.on_window = windows.append
    worker.release.set()
    if case == "missing_boundary":
        complete = poses.complete_step

        def drop_middle(control):
            update = complete(control)
            return replace(update, aligned=()) if control.transition_id in (1, 2) else update

        poses.complete_step = drop_middle
    try:
        yaw = {"reversal": [1, 0, -1, -1], "missing_boundary": [1, 0, -1, -1],
               "multiple_reversals": [1, -1, 1, 1], "phase_only": [1, 1, 1, 1]}[case]
        for i, rate in enumerate(yaw):
            session.info["commands"][:] = [0, 0, rate]
            session.info["gait_phase"][:] = i * np.pi + .1
            session.step_once()
        window, = windows
        np.testing.assert_allclose(window.measured_delta, [.04, .012, .04], atol=1e-7)
        sparse = case == "missing_boundary"
        np.testing.assert_array_equal(window.sequence["motion_valid"], [True, not sparse, not sparse, True])
        if case == "reversal":
            assert window.segments == ((0, 2), (2, 4))
            np.testing.assert_allclose(window.segment_targets, [[0, 0, .02], [0, 0, -.04]], atol=1e-7)
            # The second segment starts at yaw .02 rad, not along the original world axes.
            c, s = np.cos(.02), np.sin(.02)
            np.testing.assert_allclose(window.segment_measured,
                [[.02, .006, .02], [c*.02 + s*.006, -s*.02 + c*.006, .02]], atol=1e-7)
            np.testing.assert_allclose(window.sequence["path_delta"][2],
                [c*.01 + s*.003, -s*.01 + c*.003, .01], atol=1e-7)
        elif case == "phase_only":
            assert window.segments == ((0, 4),)
        else:
            assert window.segments == ()
            assert window.segment_targets.shape == window.segment_measured.shape == (0, 3)
    finally:
        session.close()


def test_wm_only_publish_reaches_consumers_without_counting_a_planner_commit(tmp_path):
    session, controller, worker, _ = bind_command_session(tmp_path / "wm")
    outcomes = []
    controller.on_update = lambda window, result: outcomes.append((window.window_id, result))
    worker.publish = lambda: True  # WM publication succeeded; actor_snapshot() is unchanged.
    worker.release.set()
    try:
        session.step_once()
        session.step_once()
        controller.freeze_for_evaluation()
        assert controller.processed_windows == controller.admitted_windows == 1
        assert controller.updated_windows == 0
        assert outcomes == [(0, controller.last_update)]
    finally:
        session.close()


def test_command_fixed_queries_keep_actual_phase_without_excusing_broken_physical_continuity():
    from unilab.algos.torch.sttt.world_model.sequence_collection import aligned_window_sequence

    intervals = [aligned_step(i) for i in range(2)]
    controls = [i.control for i in intervals]
    records = {i: dict(observation=np.zeros(66), next_observation=np.zeros(66), action=c.action,
                       source_action=c.action, residual=np.zeros(29), command=c.command,
                       ego_motion=np.zeros(3), ego_valid=False, ego_age_s=0.) for i, c in enumerate(controls)}
    records[1]["observation"][-2:] = [-.7, .8]  # Actual next decision following command publication.
    args = (controls, records, intervals[0].start_pose, intervals[-1].end_pose)
    kwargs = dict(observation_dim=66, command_dim=3)
    with pytest.raises(ValueError, match="physical observation"):
        aligned_window_sequence(*args, **kwargs)
    output = aligned_window_sequence(*args, **kwargs, allow_legacy_phase_refresh=True)
    np.testing.assert_allclose(output["observations"][1, -2:], [-.7, .8])
    records[1]["observation"][63] = .1
    with pytest.raises(ValueError, match="physical observation"):
        aligned_window_sequence(*args, **kwargs, allow_legacy_phase_refresh=True)


def test_worker_finishing_mid_window_cannot_publish_into_second_action(tmp_path):
    session, controller, worker, _ = bind_command_session(tmp_path / "version")
    windows = []
    controller.on_window = windows.append
    try:
        for _ in range(3):
            session.step_once()
        worker.release.set()
        controller._running[1].result(timeout=5)  # Job is done, but action 1 of the next H was already executed.
        assert worker.actor_snapshot()[0] == 0
        session.step_once()
        assert [w.actor_version for w in windows] == [0, 0]
        assert controller.updated_windows == 1 and worker.actor_snapshot()[0] == 1
        controller.flush_learning()
        assert worker.processed == [(windows[0].sequence_id, i, 0) for i in (0, 1)]
        assert worker.actor_snapshot()[0] == 2
    finally:
        worker.release.set()
        session.close()
