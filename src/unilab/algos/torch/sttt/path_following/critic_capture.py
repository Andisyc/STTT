"""Frozen command schedule and measured pre-action identity for paired critic capture."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .critic_replenishment import classify_approach
from .trajectory import MeasuredTrajectory

if TYPE_CHECKING:
    from .critic_data import CriticQuery


@dataclass(frozen=True)
class SourceCommandBounds:
    policy_sha256: str
    ranges: tuple[tuple[float, float], ...]

    @classmethod
    def resolve(cls, supplied, source_profile, digest):
        def bounds(value, *, embedded=False):
            elements = np.asarray(value, dtype=object)
            if any(type(x) not in (int, float) for x in elements.flat):
                raise ValueError('source command bounds must contain numeric physical limits')
            raw = elements.astype(np.float64)
            if embedded:
                raw = raw.T  # source env vel_limit is [lower_xyz, upper_xyz]
            if (raw.shape != (3, 2) or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all()
                    or (raw[:, 0] > raw[:, 1]).any()):
                raise ValueError('source command bounds require finite, ordered [vx,vy,yaw_rate] ranges')
            return raw

        embedded = source_profile.get('source_profile', {}).get('environment_config', {}).get('commands', {}).get('vel_limit')
        available = None if embedded is None else bounds(embedded, embedded=True)
        if supplied is not None:
            if (not isinstance(supplied, dict) or set(supplied) != {'policy_sha256', 'ranges'}
                    or supplied['policy_sha256'] != digest):
                raise ValueError('source_command_bounds must name the loaded policy SHA256 and ranges')
            declared = bounds(supplied['ranges'])
            if available is not None and ((declared[:, 0] < available[:, 0]) | (declared[:, 1] > available[:, 1])).any():
                raise ValueError('declared source_command_bounds widen the embedded source ranges')
            available = declared
        if available is None:
            raise ValueError('policy profile has no source command bounds; provide checkpoint-bound source_command_bounds')
        return cls(digest, tuple((float(lo), float(hi)) for lo, hi in available))


def validate_trigger(trigger, start, decision, near, yaw):
    fields = {'first_step', 'last_step', 'scenario', 'lateral_band_m', 'crossing_deadband_m',
              'slow_max_m_s', 'fast_min_m_s'}
    if not isinstance(trigger, dict) or trigger.keys() != fields:
        raise ValueError('invalid critic trigger fields')
    first, last = trigger['first_step'], trigger['last_step']
    if (any(type(x) is not int for x in (start, decision, first, last))
            or not 0 <= start < first <= decision <= last):
        raise ValueError('invalid critic trigger decision window')
    scenario = trigger['scenario']
    band = trigger['lateral_band_m']
    if (scenario not in ('left_slow', 'left_fast', 'right_slow', 'right_fast')
            or not isinstance(band, (list, tuple)) or len(band) != 2):
        raise ValueError('invalid critic trigger scenario or lateral band')
    dead, slow, fast = (trigger[k] for k in ('crossing_deadband_m', 'slow_max_m_s', 'fast_min_m_s'))
    if (any(type(x) not in (int, float) or not math.isfinite(x) for x in (*band, dead, slow, fast, near, yaw))
            or not 0 <= dead <= band[0] <= band[1] <= near or dead >= band[1]
            or not 0 < slow < fast or not (yaw < 0 if scenario.startswith('left') else yaw > 0)):
        raise ValueError('invalid critic trigger physical bounds or turn direction')


def _direct_interval(interval, step, start_ns, now_ns, dt):
    control = interval.control
    return (control.transition_id == step - 1 and control.end_ns == now_ns
            and abs(control.end_ns - control.start_ns - round(dt * 1e9)) <= 1
            and abs(now_ns - start_ns - round(step * dt * 1e9)) <= 1
            and interval.start_pose.tracking_epoch == interval.end_pose.tracking_epoch
            and all(p.valid and p.frame_id == 'world' and p.timestamp_ns == stamp
                    and p.sequence_id == control.sequence_id and p.source_timestamps_ns == (stamp, stamp)
                    for p, stamp in ((interval.start_pose, control.start_ns), (interval.end_pose, now_ns))))


class ForkLatch:
    """One episode's contiguous pre-action measurements, never post-action predictions."""

    def __init__(self, trigger, dt):
        self.trigger = trigger
        self.dt = dt
        self.lag = max(1, round(.1 / dt))
        self.history = deque(maxlen=self.lag + 1)
        self.reset()

    def reset(self):
        self.history.clear()
        self.endpoint = None
        self.hit = None

    def observe(self, step, start, now, update, measured):
        t = self.trigger
        if self.hit is not None or not t['first_step'] - self.lag + 1 <= step <= t['last_step']:
            return
        interval = update.aligned[-1] if update is not None and update.aligned else None
        if (interval is None or measured is None or update.invalidated or update.status != 'tracking'
                or interval.control.sequence_id != start.sequence_id or now.sequence_id != start.sequence_id
                or not _direct_interval(interval, step, start.timestamp_ns, now.timestamp_ns, self.dt)):
            self.history.clear()
            self.endpoint = None
            return
        control = interval.control
        epoch = interval.end_pose.tracking_epoch
        previous, current = measured.cached_state(control.start_ns), measured.cached_state(now.timestamp_ns)
        if previous is None or current is None:
            self.history.clear()
            self.endpoint = None
            return
        if self.endpoint != (step - 1, control.start_ns, epoch):
            self.history.clear()
            self.history.append(previous.errors())
        self.history.append(current.errors())
        self.endpoint = (step, now.timestamp_ns, epoch)
        if step >= t['first_step'] and len(self.history) == self.lag + 1:
            # Offline coverage imports the archive reader; avoid a module initialization cycle.
            from .critic_capture_coverage import measure_fork_approach
            approach = measure_fork_approach(torch.cat(tuple(self.history)), self.lag, self.dt)
            if classify_approach(approach['lateral_m'], approach['inward_m_s'], t) == t['scenario']:
                self.hit = step


@dataclass(frozen=True)
class CriticCaptureProgram:
    branch: str
    yaw_rate_rad_s: float
    approach_start_step: int
    decision_step: int
    near_line_m: float
    source_command_bounds: SourceCommandBounds
    trigger: dict | None = None

    @classmethod
    def prepare(cls, values, *, source_profile, policy_digest, command_dim, nominal_speed):
        required = {'branch', 'yaw_rate_rad_s', 'approach_start_step', 'decision_step', 'near_line_m'}
        if not isinstance(values, dict) or not required <= values.keys() <= required | {'source_command_bounds', 'trigger'}:
            raise ValueError('invalid critic_capture fields')
        if values['branch'] not in ('continue_turn', 'reduce_turn') or command_dim not in (3, 7):
            raise ValueError('critic_capture requires a supported branch and a physical velocity command prefix')
        start, decision = values['approach_start_step'], values['decision_step']
        if type(start) is not int or type(decision) is not int or not 0 <= start < decision:
            raise ValueError('critic_capture needs 0 <= approach_start_step < decision_step')
        yaw, near = values['yaw_rate_rad_s'], values['near_line_m']
        if (type(yaw) not in (float, int) or not math.isfinite(yaw) or yaw == 0
                or type(near) not in (float, int) or not math.isfinite(near) or near <= 0):
            raise ValueError('critic_capture needs finite nonzero yaw_rate_rad_s and positive near_line_m')
        trigger = values.get('trigger')
        if 'trigger' in values:
            validate_trigger(trigger, start, decision, near, yaw)
            trigger = dict(trigger, lateral_band_m=tuple(trigger['lateral_band_m']))
        bounds = SourceCommandBounds.resolve(values.get('source_command_bounds'), source_profile, policy_digest)
        for value, (low, high) in zip((nominal_speed, 0., yaw), bounds.ranges, strict=True):
            if not low <= value <= high:
                raise ValueError('critic_capture command exceeds source command bounds')
        if not bounds.ranges[2][0] <= 0 <= bounds.ranges[2][1]:
            raise ValueError('source yaw-rate range must include the reduced turn at zero')
        return cls(values['branch'], float(yaw), start, decision, float(near), bounds, trigger)

    def apply(self, step: int, command: torch.Tensor, bounds: torch.Tensor, *, hit: int | None = None) -> None:
        """Modify only yaw in the fresh nominal command, never the reference or gait."""
        decision = self.decision_step if self.trigger is None else hit
        end = self.trigger['last_step'] if decision is None else decision
        if self.approach_start_step <= step <= end:
            command[:, 2] = 0. if step == decision and self.branch == 'reduce_turn' else self.yaw_rate_rad_s
        if bool(((command[:, :3] < bounds[:, 0] - 1e-5) | (command[:, :3] > bounds[:, 1] + 1e-5)).any()):
            raise ValueError('executed Planner command exceeds source command bounds')

    def origin_id(self, *, env: Any, start_ns: int, now_ns: int, ctrl_dt: float,
                  update, measured: MeasuredTrajectory, query: CriticQuery, step: int | None = None) -> str:
        # The two aligned endpoints immediately before the fork must be direct truth on the
        # same physical clock. Never project stale measurements onto the current policy query.
        if update is None or not update.aligned or measured is None:
            raise ValueError('critic fork requires a measured predecision interval')
        interval = update.aligned[-1]
        control = interval.control
        if not _direct_interval(interval, self.decision_step if step is None else step, start_ns, now_ns, ctrl_dt):
            raise ValueError('critic fork requires consecutive, current simulation ground-truth poses')
        previous, current = measured.cached_state(control.start_ns), measured.cached_state(now_ns)
        if previous is None or current is None:
            raise ValueError('critic fork lacks predecision measured path states')
        before, at = previous.errors()[0, 0].item(), current.errors()[0, 0].item()
        if not (before * at > 0 and abs(at) < abs(before) and abs(at) <= self.near_line_m and at * self.yaw_rate_rad_s < 0):
            raise ValueError('critic fork must be approaching on the same side, near the line, with a signed inward turn')

        native = np.asarray(env.capture_rollout_snapshot().backend_state['physics_state'])
        if native.dtype != np.float64 or native.ndim != 2 or native.shape[0] != 1 or not native.shape[1]:
            raise ValueError('critic fork requires single-row native float64 physics state')
        gait = np.asarray(env.state.info['gait_phase'])
        if gait.shape != (1, 2):
            raise ValueError('critic fork requires measured two-leg gait phase')
        ref = measured.reference
        digest = hashlib.sha256(json.dumps(asdict(ref.config), sort_keys=True, allow_nan=False).encode())
        # Use native precision, delimit all arrays, and omit branch, current command, Planner future and action.
        for value in (native, (start_ns, control.start_ns, now_ns), gait, control.action,
                      query.observation_history, query.action_history, query.history_valid_mask, query.previous_env_actions,
                      query.ego_motion, query.ego_valid, query.ego_age_s, measured.origin_xy, measured.heading_rad,
                      previous.pose, previous.progress, current.pose, current.progress, ref.xy, ref.speed):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            array = np.ascontiguousarray(value)
            if not np.isfinite(array).all():
                raise ValueError('critic fork identity requires finite physical state and histories')
            digest.update(json.dumps([array.dtype.str, array.shape]).encode())
            digest.update(memoryview(array).cast('B'))
        return digest.hexdigest()
