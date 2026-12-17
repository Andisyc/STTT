"""Match committed constant-intervention windows to delayed measured poses."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureQuery
from unilab.algos.torch.sttt.path_following.contract import (
    InterventionQueryRecord, PathFollowingWindowSample, _integer, _owned_pose, owned_control,
)
from unilab.algos.torch.sttt.path_following.intervention import compose_joint_position_residual
from unilab.algos.torch.sttt.path_following.reference import FixedStraightPath, pose_identity
from unilab.algos.torch.sttt.path_following.trajectory import MeasuredTrajectory
from unilab.algos.torch.sttt.path_following.window import ConstantResidualWindow
from unilab.algos.torch.sttt.pose_data import AlignedPoseInterval, ControlInterval, PoseRuntimeUpdate, TimedPelvisPose
from unilab.base.backend.sensors import SensorClock


@dataclass
class _Evidence:
    window_id: int
    query: InterventionQueryRecord
    controls: list[ControlInterval] = field(default_factory=list)
    aligned: dict[int, AlignedPoseInterval] = field(default_factory=dict)
    sealed: bool = False
    invalid_reason: str | None = None


class WindowCollector:
    """One task/episode, one env; no simulation loop or optimizer is owned here.

    Call begin_step -> transform (via playback) -> complete_step. Only the last
    call commits execution. Delayed labels never control window boundaries.
    A new task requires a new collector, not a path re-anchor after localization
    loss. Returned samples and dropped-window counts survive collector.close().
    """

    def __init__(self, window_steps: int, *, max_alignment_age_ns: int,
                 reference_factory: Callable | None = None, allow_command_changes: bool = False) -> None:
        self.window = ConstantResidualWindow(window_steps)
        self.max_alignment_age_ns = _integer(max_alignment_age_ns, "max_alignment_age_ns")
        if self.max_alignment_age_ns < 1:
            raise ValueError("max_alignment_age_ns must be positive")
        self.reference: FixedStraightPath | MeasuredTrajectory | None = None
        self.reference_factory = reference_factory or FixedStraightPath.from_initial_pose
        self.allow_command_changes = allow_command_changes
        self.completed_windows = 0
        self.dropped_windows: Counter[str] = Counter()
        self.halted = False
        self._closed = False
        self._task_clock: SensorClock | None = None
        self._before: SensorClock | None = None
        self._last_end_ns: int | None = None
        self._next_transition = 0
        self._last_aligned = -1
        self._queried = False
        self._query_command: np.ndarray | None = None
        self._binding: tuple | None = None
        self._active: _Evidence | None = None
        self._pending: dict[int, _Evidence] = {}
        self._owners: dict[int, _Evidence] = {}

    def submit_candidate(self, residual_rad: torch.Tensor) -> None:
        self._require_open()
        self.window.submit_candidate(residual_rad)

    def _require_open(self) -> None:
        if self._closed or self.halted:
            raise RuntimeError("collector is closed or invalidated; start a new task explicitly")

    def begin_step(self, clock: SensorClock) -> None:
        self._require_open()
        if self._before is not None:
            raise RuntimeError("previous prepared step was not committed")
        _integer(clock.sequence_id, "sequence_id")
        _integer(clock.timestamp_ns, "timestamp_ns")
        if self._task_clock is None:
            self._task_clock = clock
        elif clock.sequence_id != self._task_clock.sequence_id or clock.timestamp_ns != self._last_end_ns:
            self._stop("reset_or_time_gap")
            raise ValueError("execution crossed a reset or physical-time gap")
        self.window.lock()
        self._before = clock
        self._queried = False

    def transform(self, query: FADAFutureQuery) -> torch.Tensor:
        self._require_open()
        if self._before is None or self._queried:
            raise RuntimeError("each prepared control step requires exactly one future query")
        scales = query.preprocessing["term_scale"]
        binding = (
            query.profile.joint_names, query.profile.ctrl_dt, scales["dof_pos"], scales["dof_vel"],
            tuple(query.observation_history.shape), tuple(query.planner_future.shape),
        )
        if self._binding is None:
            self._binding = binding
        elif binding != self._binding:
            raise ValueError("source interpretation or context shape changed during collection")
        residual = self.window.lock()
        future = compose_joint_position_residual(
            query.planner_future, residual, ctrl_dt=query.profile.ctrl_dt,
            position_scale=scales["dof_pos"], velocity_scale=scales["dof_vel"],
            observation_contract=query.preprocessing.get("observation_contract", "official_compact_64_v1"),
        )
        if self.window.step_index == 0:
            if self._active is not None:
                raise RuntimeError("previous window was not sealed")
            record = InterventionQueryRecord.from_query(query, future, residual)
            if record.command.shape[0] != 1:
                raise ValueError("window capture requires exactly one environment")
            self._active = _Evidence(self.window.window_id, record)
            self._pending[self.window.window_id] = self._active
        self._query_command = query.command[0, :3].detach().cpu().numpy().copy()
        self._queried = True
        return future

    def complete_step(
        self, control: ControlInterval, update: PoseRuntimeUpdate, *, terminal: bool = False,
    ) -> tuple[PathFollowingWindowSample, ...]:
        self._require_open()
        if self._before is None or not self._queried or self._active is None or self._query_command is None:
            raise RuntimeError("execution commit requires its prepared query")
        control = owned_control(control)
        if (
            control.sequence_id != self._before.sequence_id
            or control.start_ns != self._before.timestamp_ns
            or control.transition_id != self._next_transition
            or not np.allclose(control.command, self._query_command, rtol=0, atol=1e-7)
            or abs(control.end_ns - control.start_ns - round(self._active.query.ctrl_dt * 1e9)) > 1
        ):
            self._stop("invalid_execution")
            raise ValueError("committed control does not match the prepared query and physical period")
        active = self._active
        active.controls.append(control)
        self._owners[control.transition_id] = active
        if not self.allow_command_changes and not np.array_equal(control.command, active.controls[0].command):
            active.invalid_reason = "command_changed"
        self._last_end_ns = control.end_ns
        self._next_transition += 1
        self._before = None
        self._queried = False
        if self.window.commit_step():
            active.sealed = True
            self._active = None
        if terminal:
            active.invalid_reason = "terminal"
        if (
            update.invalidated or update.status == "lost" or update.sequence_id != control.sequence_id
            or (self.reference is not None and update.tracking_epoch != self.reference.tracking_epoch)
        ):
            self._stop("localization_changed")
            return ()
        for aligned in update.aligned:
            self._accept_alignment(aligned, update.tracking_epoch)
            if self.halted:
                return ()
        result = self._drain(control.end_ns)
        if terminal:
            self.halted = True
        return result

    def _accept_alignment(self, aligned: AlignedPoseInterval, epoch: int) -> None:
        control = aligned.control
        transition = control.transition_id
        if transition <= self._last_aligned or transition >= self._next_transition:
            raise ValueError("aligned intervals must be historical, unique and increasing")
        for missing in range(self._last_aligned + 1, transition):
            owner = self._owners.get(missing)
            if owner is not None:
                owner.invalid_reason = "missing_pose_interval"
        self._last_aligned = transition
        owner = self._owners.get(transition)
        if owner is None:
            return  # This window already expired; a late pose cannot revive it.
        expected = owner.controls[transition - owner.controls[0].transition_id]
        if (
            (control.sequence_id, control.start_ns, control.end_ns)
            != (expected.sequence_id, expected.start_ns, expected.end_ns)
            or not np.array_equal(control.action, expected.action)
            or not np.array_equal(control.command, expected.command)
        ):
            raise ValueError("pose alignment does not belong to the recorded executed control")
        start, end = aligned.start_pose, aligned.end_pose
        if (
            not start.valid or not end.valid or start.timestamp_ns != control.start_ns
            or end.timestamp_ns != control.end_ns or pose_identity(start) != pose_identity(end)
            or start.sequence_id != control.sequence_id or start.tracking_epoch != epoch
        ):
            self._stop("invalid_pose_interval")
            return
        if self.reference is None:
            if transition != 0 or self._task_clock is None or start.timestamp_ns != self._task_clock.timestamp_ns:
                self._stop("initial_pose_missing")
                return
            self.reference = self.reference_factory(start)
        if pose_identity(start) != (self.reference.sequence_id, self.reference.tracking_epoch, self.reference.frame_id):
            self._stop("localization_changed")
            return
        if isinstance(self.reference, MeasuredTrajectory):
            self.reference.state_at(start)
            self.reference.state_at(end)
        owner.aligned[transition] = aligned

    def _remove(self, evidence: _Evidence, reason: str | None = None) -> None:
        if reason is not None:
            self.dropped_windows[reason] += 1
        self._pending.pop(evidence.window_id)
        for control in evidence.controls:
            self._owners.pop(control.transition_id, None)

    def _drain(self, now_ns: int) -> tuple[PathFollowingWindowSample, ...]:
        ready = []
        for evidence in tuple(self._pending.values()):
            if not evidence.sealed:
                continue
            if evidence.invalid_reason is not None:
                self._remove(evidence, evidence.invalid_reason)
                continue
            if len(evidence.aligned) == self.window.window_steps:
                assert self.reference is not None
                first, last = evidence.controls[0], evidence.controls[-1]
                ready.append(PathFollowingWindowSample(
                    evidence.window_id, evidence.query, tuple(evidence.controls),
                    evidence.aligned[first.transition_id].start_pose,
                    evidence.aligned[last.transition_id].end_pose, self.reference,
                ))
                self.completed_windows += 1
                self._remove(evidence)
            elif now_ns - evidence.controls[-1].end_ns > self.max_alignment_age_ns:
                self._remove(evidence, "alignment_timeout")
        return tuple(ready)

    def _stop(self, reason: str) -> None:
        for evidence in tuple(self._pending.values()):
            self._remove(evidence, reason)
        self._active = None
        self.halted = True

    def close(self) -> None:
        if self._closed:
            return
        for evidence in tuple(self._pending.values()):
            reason = evidence.invalid_reason or ("unresolved_pose" if evidence.sealed else "partial_window")
            self._remove(evidence, reason)
        self._active = None
        self._before = None
        self._closed = True


@dataclass(frozen=True)
class CommandStart:
    """The first executed Planner query and raw ego inputs available at each history tick."""

    observation_history: torch.Tensor
    action_history: torch.Tensor
    history_valid_mask: torch.Tensor
    command: torch.Tensor
    ego_motion: torch.Tensor
    ego_valid: torch.Tensor
    ego_age_s: torch.Tensor
    velocity: torch.Tensor | None = None  # m/s, m/s, rad/s in the latest measured horizontal heading.


@dataclass(frozen=True)
class CommandWindow:
    sequence_id: int
    window_id: int
    start: CommandStart
    sequence: dict[str, np.ndarray]
    command_delta: np.ndarray
    measured_delta: np.ndarray
    actor_version: int
    theta_exec: torch.Tensor
    start_pose: TimedPelvisPose
    end_pose: TimedPelvisPose
    segments: tuple[tuple[int, int], ...]  # Half-open control indices, in execution order.
    segment_measured: np.ndarray
    segment_targets: np.ndarray
    references: torch.Tensor  # [H, future horizon, observation width], actual Planner outputs.


def integrate_command_window(commands: np.ndarray, timestamps_ns: np.ndarray) -> np.ndarray:
    """Compose held body velocities in the heading at the *start* of each tick."""
    commands, times = np.asarray(commands), np.asarray(timestamps_ns)
    if (commands.ndim != 2 or not len(commands) or commands.shape[1] < 3
            or times.shape != (len(commands) + 1,) or times.dtype.kind != "i"
            or not np.isfinite(commands).all() or not np.all(times[1:] > times[:-1])):
        raise ValueError("expected finite per-tick commands and increasing physical nanosecond timestamps")
    dx, dy, dyaw = (commands[:, :3] * (np.diff(times) * 1e-9)[:, None]).T
    yaw = np.cumsum(dyaw)
    heading = np.empty_like(yaw)
    heading[0], heading[1:] = 0., yaw[:-1]
    c, s = np.cos(heading), np.sin(heading)
    return np.asarray([c @ dx - s @ dy, s @ dx + c @ dy,
                       np.arctan2(np.sin(yaw[-1]), np.cos(yaw[-1]))], dtype=np.float32)


@dataclass
class _CommandEvidence:
    window_id: int
    start: CommandStart
    actor_version: int
    theta_exec: torch.Tensor
    controls: list[ControlInterval] = field(default_factory=list)
    records: dict[int, dict] = field(default_factory=dict)
    poses: dict[int, TimedPelvisPose] = field(default_factory=dict)  # Physical timestamp -> measured pose.


def _command_segments(commands: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Split at the first opposite nonzero command on any physical axis; ignore phase."""
    split = None
    for axis in commands[:, :3].T:
        moving = np.flatnonzero(axis)
        signs = np.signbit(axis[moving])
        for index in moving[1:][signs[1:] != signs[:-1]]:
            if split is not None and split != index:
                return ()
            split = int(index)
    return ((0, len(commands)),) if split is None else ((0, split), (split, len(commands)))


def build_command_window(owner: _CommandEvidence, *, allow_legacy_phase_refresh: bool) -> CommandWindow:
    # Offline sequence collection also imports the path_following package entry point.
    from unilab.algos.torch.sttt.world_model.sequence_collection import _path_delta, aligned_window_sequence

    start, end = owner.poses[owner.controls[0].start_ns], owner.poses[owner.controls[-1].end_ns]
    sequence = aligned_window_sequence(owner.controls, owner.records, start, end,
        observation_dim=owner.start.observation_history.shape[-1], command_dim=owner.start.command.shape[-1],
        allow_legacy_phase_refresh=allow_legacy_phase_refresh)
    commands, times = sequence["commands"], sequence["timestamps_ns"]
    target, measured = integrate_command_window(commands, times), sequence["window_delta"][0]

    segments = _command_segments(commands)
    if len(segments) == 2 and times[segments[1][0]] not in owner.poses:
        segments = ()  # Never estimate a missing reversal pose from the full-window delta.
    if len(segments) == 1:
        segment_measured, segment_targets = measured[None], target[None]
    else:
        segment_measured = np.empty((len(segments), 3), dtype=np.float32)
        segment_targets = np.empty_like(segment_measured)
        for i, (a, b) in enumerate(segments):
            segment_measured[i] = _path_delta(owner.poses[times[a]], owner.poses[times[b]])
            segment_targets[i] = integrate_command_window(commands[a:b], times[a:b+1])
    with torch.inference_mode(False):
        references = torch.stack([owner.records[c.transition_id]["reference"] for c in owner.controls])
    return CommandWindow(start.sequence_id, owner.window_id, owner.start, sequence, target, measured,
                         owner.actor_version, owner.theta_exec, start, end,
                         segments, segment_measured, segment_targets, references)


class CommandWindowCollector:
    """Match sparse delayed labels to disjoint, executed H-step windows; no path or replay."""

    def __init__(self, window_steps: int, *, ctrl_dt: float, max_cached_queries: int,
                 max_alignment_age_ns: int, discarded: Counter[str], allow_legacy_phase_refresh: bool = False) -> None:
        if not 1 <= window_steps <= max_cached_queries or max_alignment_age_ns < 1:
            raise ValueError("command windows require positive H, alignment age and capacity for at least H steps")
        self.window_steps = window_steps
        self.period_ns = round(ctrl_dt * 1e9)
        self.capacity = max_cached_queries
        self.max_age_ns = max_alignment_age_ns
        self.discarded = discarded
        self._allow_phase_refresh = allow_legacy_phase_refresh
        self._active: _CommandEvidence | None = None
        self._pending: dict[int, _CommandEvidence] = {}
        self._owners: dict[int, _CommandEvidence] = {}
        self._window_id = self._next_transition = 0
        self._last_aligned = -1
        self._sequence_id: int | None = None
        self._end_ns: int | None = None
        self._epoch: int | None = None

    @property
    def at_boundary(self) -> bool:
        return self._active is None

    @property
    def awaiting_labels(self) -> bool:
        return bool(self._pending)

    def begin_window(self, start: CommandStart, snapshot: tuple[int, torch.Tensor]) -> None:
        if not self.at_boundary:
            raise RuntimeError("cannot change actor or start history mid-window")
        self._active = _CommandEvidence(self._window_id, start, *snapshot)
        self._pending[self._window_id] = self._active
        self._window_id += 1

    def _remove(self, owner: _CommandEvidence, reason: str | None = None) -> None:
        if reason is not None:
            self.discarded[reason] += 1
        if self._active is owner:
            self._active = None
        del self._pending[owner.window_id]
        for control in owner.controls:
            del self._owners[control.transition_id]

    def cut(self, reason: str) -> None:
        """Discard only unfinished evidence, never a window already admitted to the learner."""
        for owner in tuple(self._pending.values()):
            self._remove(owner, reason)

    def _align(self, aligned: AlignedPoseInterval, epoch: int) -> None:
        from unilab.algos.torch.sttt.world_model.sequence_collection import _path_delta

        ctrl = aligned.control
        i = ctrl.transition_id
        if not self._last_aligned < i < self._next_transition or ctrl.sequence_id != self._sequence_id:
            raise ValueError("pose alignment is not a unique historical interval of this sequence")
        self._last_aligned = i
        owner = self._owners.get(i)
        if owner is None:  # Already expired or cut at the evaluation boundary.
            return
        committed = owner.controls[i - owner.controls[0].transition_id]
        start, end = aligned.start_pose, aligned.end_pose
        if ((ctrl.start_ns, ctrl.end_ns) != (committed.start_ns, committed.end_ns)
                or not np.array_equal(ctrl.action, committed.action)
                or not np.array_equal(ctrl.command, committed.command)):
            raise ValueError("pose label does not match its executed control")
        for pose, timestamp in ((start, ctrl.start_ns), (end, ctrl.end_ns)):
            if not pose.valid:
                continue
            if (pose.timestamp_ns != timestamp or pose.tracking_epoch != epoch
                    or pose.sequence_id != ctrl.sequence_id or not pose.frame_id or
                    (owner.poses and pose.frame_id != next(iter(owner.poses.values())).frame_id)):
                self._remove(owner, "invalid_pose_interval")
                return
            if timestamp not in owner.poses:
                owner.poses[timestamp] = _owned_pose(pose)
        if start.valid and end.valid:
            owner.records[i]["path_delta"] = _path_delta(start, end)

    def commit(self, control: ControlInterval, record: dict, update: PoseRuntimeUpdate, *,
               actor_version: int) -> tuple[CommandWindow, ...]:
        active = self._active
        if active is None or actor_version != active.actor_version:
            raise RuntimeError("command execution must have exactly one actor version throughout H steps")
        if (control.transition_id != self._next_transition or self._sequence_id not in (None, control.sequence_id)
                or self._end_ns not in (None, control.start_ns)
                or abs(control.end_ns - control.start_ns - self.period_ns) > 1):
            raise ValueError("command window crossed a reset, gap or non-physical step")
        self._sequence_id, self._end_ns = control.sequence_id, control.end_ns
        self._next_transition += 1
        active.controls.append(control)
        active.records[control.transition_id] = record
        self._owners[control.transition_id] = active
        if len(active.controls) == self.window_steps:
            self._active = None
        if (update.invalidated or update.status == "lost" or update.sequence_id != control.sequence_id
                or self._epoch not in (None, update.tracking_epoch)):
            self.cut("localization_changed")
            self._epoch = update.tracking_epoch
            return ()
        self._epoch = update.tracking_epoch
        for aligned in update.aligned:
            self._align(aligned, update.tracking_epoch)
        ready = []
        for owner in tuple(self._pending.values()):
            if owner is self._active:
                break
            last = owner.controls[-1]
            if control.end_ns - last.end_ns > self.max_age_ns:
                self._remove(owner, "alignment_timeout")
            elif self._last_aligned >= last.transition_id:
                if owner.controls[0].start_ns in owner.poses and last.end_ns in owner.poses:
                    ready.append(build_command_window(owner, allow_legacy_phase_refresh=self._allow_phase_refresh))
                    self._remove(owner)
                else:
                    self._remove(owner, "missing_pose_interval")
            elif len(self._owners) > self.capacity:
                self._remove(owner, "alignment_capacity")
            else:
                break  # Later windows cannot have labels before this alignment watermark.
        return tuple(ready)
