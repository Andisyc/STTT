"""Path-free velocity calibration on the session's actual control and pose callbacks."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureQuery
from unilab.algos.torch.sttt.odometry_runtime import create_pose_runtime
from unilab.algos.torch.sttt.path_following.collection import CommandStart, CommandWindow, CommandWindowCollector
from unilab.algos.torch.sttt.path_following.runtime import PathFollowingRuntimeConfig
from unilab.algos.torch.sttt.pose_data import ControlInterval
from unilab.algos.torch.sttt.world_model.sequence_collection import CausalEgoHistory


def _row(value: Any, width: int, name: str) -> np.ndarray:
    value = torch.as_tensor(value).detach()
    if value.shape != (1, width):
        raise ValueError(f"{name} requires [1,{width}]")
    row = value[0].to(device="cpu", dtype=torch.float32, copy=True).numpy()
    if not np.isfinite(row).all():
        raise ValueError(f"{name} is not finite")
    return row


class CommandTrackingController:
    """The control thread owns execution, historical labels, bounded admission and publication.

    The single worker owns optimization and never touches playback. Each admitted window
    is submitted exactly once in FIFO order. Only a control boundary may publish an
    update. Slow learning rejects *new* admissions explicitly rather than delaying act().
    """

    def __init__(self, inner: Any, playback: Any, env: Any, updater: Any,
                 config: PathFollowingRuntimeConfig, *, pose_runtime: Any = None,
                 save_checkpoint_path: Path | None = None) -> None:
        if playback.future_transform is not None:
            raise ValueError("command tracking must be the sole Planner future observer")
        if config.update_interval_steps != updater.window_steps:
            raise ValueError("command tracking updates require one full H-step physical window")
        if config.max_pending_windows < 1 or config.max_cached_queries < updater.window_steps:
            raise ValueError("command tracking capacities must allow at least one full window")
        self.inner, self.playback, self.env = inner, playback, env
        self.policy = playback.policy
        self.updater, self.config = updater, config
        self.save_checkpoint_path = save_checkpoint_path
        self.poses = pose_runtime if pose_runtime is not None else create_pose_runtime(env, config.pose)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="command-lora")
        # Do not enqueue the learner's Jacobian/rank-three kernels ahead of
        # playback inference on the same CUDA default stream.
        device = torch.device(playback.device)
        self._learning_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._queue: deque[CommandWindow] = deque()
        self._running: tuple[CommandWindow, Future] | None = None
        self._collector: CommandWindowCollector | None = None
        self._ego = CausalEgoHistory(max_records=config.pose.max_pose_samples)
        self._empty_ego = (np.zeros(3, dtype=np.float32), False, 0.)
        self._current_ego = self._empty_ego
        self._causal_rows = deque(maxlen=playback.spec.history_length)
        self._residual = np.zeros(29, dtype=np.float32)  # No intervention, existing WM sequence schema.
        self.trace = deque(maxlen=config.max_trace_records)
        self.discarded_windows: Counter[str] = Counter()
        self.completed_windows = self.admitted_windows = self.updated_windows = self.rejected_windows = 0
        self.processed_windows = 0
        self.peak_backlog = 0
        self.frozen = self._closed = self._failed = self._terminal = False
        self._before = self._record = self._version = None
        self._identification_actor = None
        self._steps = 0
        self.last_update = self.last_pose_update = None
        # Optional synchronous evaluation consumers; none is installed during normal deployment.
        self.on_window = self.on_update = None
        playback.future_transform = self._observe_query

    @property
    def collector(self) -> CommandWindowCollector:
        if self._collector is None:
            raise RuntimeError("command tracking requires an explicit reset before collecting")
        return self._collector

    @property
    def backlog(self) -> int:
        return len(self._queue) + int(self._running is not None)

    def _update_on_stream(self, window: CommandWindow, stream: torch.cuda.Stream, ready: torch.cuda.Event):
        with torch.cuda.stream(stream):
            stream.wait_event(ready)  # Raw query tensors and the previous publication are ready.
            result = self.updater.update_window(window)
        stream.synchronize()  # On the worker: a completed future is genuinely safe to publish.
        return result

    def _submit_next(self) -> None:
        if self._running is None and self._queue:
            window = self._queue[0]
            if self._learning_stream is None:
                future = self._executor.submit(self.updater.update_window, window)
            else:
                ready = torch.cuda.current_stream(self._learning_stream.device).record_event()
                future = self._executor.submit(self._update_on_stream, window, self._learning_stream, ready)
            self._running = window, future
            self._queue.popleft()

    def _finish_learning(self, *, wait: bool = False) -> None:
        if self._running is None:
            return
        window, future = self._running
        if not wait and not future.done():
            return
        result = future.result()  # Surface worker exceptions; never replay a partially processed window.
        previous_version = self.updater.actor_snapshot()[0]
        with torch.inference_mode(False):
            self.updater.publish()
        self._running = None
        published_version = self.updater.actor_snapshot()[0]
        self.processed_windows += 1
        self.updated_windows += int(published_version != previous_version)
        self.last_update = result
        self.trace.append({"event": "learning_complete", "sequence_id": window.sequence_id,
                           "window_id": window.window_id, "actor_version": window.actor_version,
                           "published_version": published_version, "backlog": self.backlog,
                           "diagnostics": result.diagnostics, "elapsed_s": result.elapsed_s})
        if self.on_update is not None:
            self.on_update(window, result)

    def _drain_learning(self) -> None:
        try:
            while self.backlog:
                self._submit_next()
                self._finish_learning(wait=True)
        except Exception:
            self._failed = True
            raise

    def flush_learning(self) -> None:
        """Blocking diagnostic barrier between full windows; does not disable future admission."""
        if self._closed or self._failed or self._before is not None or (
                self._collector is not None and not self.collector.at_boundary):
            raise RuntimeError("flush_learning requires a healthy controller at an execution window boundary")
        self._drain_learning()

    @contextmanager
    def identification_actor(self, theta: torch.Tensor):
        """Execute one temporary actor for WM identification, never for Planner admission."""
        self.flush_learning()
        if self.frozen or self._identification_actor is not None or self.collector.awaiting_labels:
            raise RuntimeError("identification requires a fresh, idle collection boundary")
        _, published = self.updater.actor_snapshot()
        trial = theta.detach().clone()
        self.updater.layout.copy_to_(self.updater._live_actor, trial)
        self._identification_actor = (-1, trial)
        try:
            yield
            if not self.collector.at_boundary or self.collector.awaiting_labels:
                raise RuntimeError("incomplete identification clip")
        finally:
            self.updater.layout.copy_to_(self.updater._live_actor, published)
            self._identification_actor = None

    def freeze_for_evaluation(self) -> None:
        """Stop admission, discard incomplete calibration evidence, then publish every admitted update."""
        if self._closed or self._failed or self._before is not None:
            raise RuntimeError("freeze_for_evaluation requires a healthy controller between physical steps")
        if self.frozen:
            return
        self.frozen = True
        if self._collector is not None:
            self.collector.cut("freeze_boundary")
        self._drain_learning()
        self.trace.append({"event": "frozen", "published_version": self.updater.actor_snapshot()[0],
                           "processed_windows": self.processed_windows, "updated_windows": self.updated_windows,
                           "rejected_windows": self.rejected_windows})

    def _admit(self, window: CommandWindow) -> None:
        self.completed_windows += 1
        admitted = False
        if not self.frozen and window.actor_version >= 0:
            if self.backlog == self.config.max_pending_windows:
                self.rejected_windows += 1
            else:
                self._queue.append(window)
                self.admitted_windows += 1
                admitted = True
                self.peak_backlog = max(self.peak_backlog, self.backlog)
        self.trace.append({"event": "command_window", "sequence_id": window.sequence_id, "window_id": window.window_id,
                           "actor_version": window.actor_version, "admitted": admitted, "frozen": self.frozen,
                           "backlog": self.backlog, "rejected_windows": self.rejected_windows,
                           "command_delta": window.command_delta.tolist(), "measured_delta": window.measured_delta.tolist()})
        if self.on_window is not None:
            self.on_window(window)
        self._submit_next()

    def _own_start(self, query: FADAFutureQuery) -> CommandStart:
        obs = query.observation_history
        length = obs.shape[1]
        motion = np.zeros((1, length, 3), np.float32)
        valid = np.zeros((1, length, 1), np.bool_)
        age = np.zeros((1, length, 1), np.float32)
        for i, (delta, ok, seconds) in enumerate(self._causal_rows, start=length-len(self._causal_rows)):
            motion[0, i], valid[0, i, 0], age[0, i, 0] = delta, ok, seconds
        # Learning may save these tensors for backward; session act() can run under inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            velocity = self._ego.velocity_at(self._before.timestamp_ns)
            return CommandStart(obs.detach().clone(), query.action_history.detach().clone(),
                query.history_valid_mask.detach().clone(), query.command.detach().clone(),
                torch.as_tensor(motion, device=obs.device, dtype=obs.dtype), torch.as_tensor(valid, device=obs.device),
                torch.as_tensor(age, device=obs.device, dtype=obs.dtype),
                None if velocity is None else obs.new_tensor(velocity))

    def _observe_query(self, query: FADAFutureQuery) -> torch.Tensor:
        if self._before is None or self._record is not None:
            raise RuntimeError("exactly one Planner query must belong to each physical tick")
        snapshot = self._identification_actor or self.updater.actor_snapshot()
        self._version = snapshot[0]
        ego, valid, age = self._current_ego  # Only complete_step delivers raw receive envelopes.
        self._causal_rows.append((ego, valid, age))
        if self.collector.at_boundary:
            self.collector.begin_window(self._own_start(query), snapshot)
        self._record = {"observation": _row(query.observation_history[:, -1], self.playback.spec.obs_dim, "observation"),
                        "command": _row(query.command, self.playback.spec.command_dim, "executed policy command"),
                        "reference": query.planner_future[0].detach().clone(),
                        "residual": self._residual, "ego_motion": ego, "ego_valid": valid, "ego_age_s": age}
        return query.planner_future  # Observe, never intervene in the policy target.

    def act(self, observation: Any, command: Any) -> torch.Tensor:
        if self._closed or self._failed or self._terminal or self._before is not None:
            raise RuntimeError("command tracking cannot open a physical step; complete or reset the current episode")
        try:
            if self.collector.at_boundary:
                self._finish_learning()  # Nonblocking, and only before the first Planner query of H.
                self._submit_next()
            self._before = self.poses.begin_step()
            source = self.inner.act(observation, command)
            if self._record is None:
                raise RuntimeError("playback did not emit its bound Planner query")
            self._record["source_action"] = _row(source, 29, "source action")
            return source
        except Exception:
            self._failed = True
            raise

    def on_env_step(self, *, executed_action: Any, next_observation: Any, done: Any = None) -> dict:
        before, row = self._before, self._record
        if self._closed or self._failed or self._terminal or before is None or row is None:
            raise RuntimeError("no live command step to commit")
        try:
            terminal = done is not None and bool(torch.as_tensor(done).any())
            if terminal:
                self._terminal = True
                self.collector.cut("terminal")  # Terminal observation may already belong to the reset row.
            else:
                after = self.poses.clock
                if after.sequence_id != before.sequence_id or after.timestamp_ns <= before.timestamp_ns:
                    raise ValueError("physical clock crossed a reset or did not advance")
                row["action"] = _row(executed_action, 29, "actual ENV action")
                row["next_observation"] = _row(self.playback.project_observation(next_observation),
                                                self.playback.spec.obs_dim, "next observation")
                control = ControlInterval(before.sequence_id, self._steps, before.timestamp_ns, after.timestamp_ns,
                                          row["action"], row["command"][:3])
                update = self.poses.complete_step(control)
                prior = self.last_pose_update
                if (update.invalidated or update.status == "lost" or prior is not None and
                        (update.sequence_id, update.tracking_epoch) != (prior.sequence_id, prior.tracking_epoch)):
                    self._ego.clear()
                    self._causal_rows.clear()
                self.last_pose_update = update
                if update.status == "lost" or update.invalidated:
                    self._current_ego = self._empty_ego
                else:
                    self._ego.add(update.received_poses)
                    self._current_ego = self._ego.at(after.timestamp_ns)
                row["next_ego_motion"], row["next_ego_valid"], row["next_ego_age_s"] = self._current_ego
                complete = self.collector.commit(control, row, update, actor_version=self._version)
                if self.collector.at_boundary:
                    self._finish_learning()  # Reclaim completed admission capacity before accepting a new window.
                    self._submit_next()
                for window in complete:
                    self._admit(window)
            result = self.inner.on_env_step(executed_action=executed_action, next_observation=next_observation, done=done)
            self._steps += 1
            self._before = self._record = self._version = None
            return {**(result or {}), "command_windows": self.completed_windows, "command_backlog": self.backlog,
                    "command_admitted": self.admitted_windows, "command_updated": self.updated_windows,
                    "command_processed": self.processed_windows,
                    "command_rejected": self.rejected_windows, "command_peak_backlog": self.peak_backlog,
                    "command_discarded": sum(self.discarded_windows.values()), "command_frozen": int(self.frozen),
                    "command_actor_version": self.updater.actor_snapshot()[0]}
        except Exception:
            self._failed = True
            raise

    def drain_trace(self) -> tuple[dict, ...]:
        events = tuple(self.trace)
        self.trace.clear()
        return events

    def reset(self, done: Any = None) -> None:
        if done is not None and not bool(torch.as_tensor(done).any()):
            return
        if self._closed:
            raise RuntimeError("command tracking is closed")
        if self._collector is not None:
            self.collector.cut("reset")
        self._drain_learning()
        self.poses.reset()
        self.inner.reset(done)
        self._collector = CommandWindowCollector(self.updater.window_steps, ctrl_dt=self.playback.profile.ctrl_dt,
            max_cached_queries=self.config.max_cached_queries, discarded=self.discarded_windows,
            allow_legacy_phase_refresh=self.playback.profile.gait_clock_mode == "command_fixed",
            max_alignment_age_ns=round(self.config.pose.max_alignment_age_s * 1e9))
        self._ego.clear()
        self._current_ego = self._empty_ego
        self._causal_rows.clear()
        self._before = self._record = self._version = self.last_pose_update = None
        self._steps = 0
        self._failed = self._terminal = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._collector is not None:
                self.collector.cut("close")
            self._drain_learning()
            if not self._failed and self.save_checkpoint_path is not None:
                self.updater.save(self.save_checkpoint_path)
        finally:
            self._executor.shutdown(wait=True)
            self.playback.future_transform = None
            self._before = self._record = None
            try:
                self.poses.close()
            finally:
                close = getattr(self.inner, "close", None)
                if callable(close):
                    close()
