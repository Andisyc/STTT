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


def bind_command_session(directory, *, delay=0, capacity=4):
    case = runtime_case(directory, enabled=False)
    session = create_session(case)
    playback = session.controller
    config = PathFollowingRuntimeConfig(2, 16, capacity, 64, PoseRuntimeConfig())
    poses = DelayedPoses(session.env, config.pose, delay=delay)
    worker = GatedWorker()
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


def test_turn_then_translate_and_delayed_label_do_not_change_query_or_actions(tmp_path):
    session, controller, worker, poses = bind_command_session(tmp_path / "cmd", delay=2)
    windows, commands, sources, applied = [], [], [], []
    controller.on_window = windows.append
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
