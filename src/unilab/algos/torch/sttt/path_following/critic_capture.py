"""Frozen command schedule and measured pre-action identity for paired critic capture."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import torch

from .critic_data import CriticQuery
from .trajectory import MeasuredTrajectory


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


@dataclass(frozen=True)
class CriticCaptureProgram:
    branch: str
    yaw_rate_rad_s: float
    approach_start_step: int
    decision_step: int
    near_line_m: float
    source_command_bounds: SourceCommandBounds

    @classmethod
    def prepare(cls, values, *, source_profile, policy_digest, command_dim, nominal_speed):
        required = {'branch', 'yaw_rate_rad_s', 'approach_start_step', 'decision_step', 'near_line_m'}
        if not isinstance(values, dict) or not required <= values.keys() <= required | {'source_command_bounds'}:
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
        bounds = SourceCommandBounds.resolve(values.get('source_command_bounds'), source_profile, policy_digest)
        for value, (low, high) in zip((nominal_speed, 0., yaw), bounds.ranges, strict=True):
            if not low <= value <= high:
                raise ValueError('critic_capture command exceeds source command bounds')
        if not bounds.ranges[2][0] <= 0 <= bounds.ranges[2][1]:
            raise ValueError('source yaw-rate range must include the reduced turn at zero')
        return cls(values['branch'], float(yaw), start, decision, float(near), bounds)

    def apply(self, step: int, command: torch.Tensor, bounds: torch.Tensor) -> None:
        """Modify only yaw in the fresh nominal command, never the reference or gait."""
        if self.approach_start_step <= step <= self.decision_step:
            command[:, 2] = 0. if step == self.decision_step and self.branch == 'reduce_turn' else self.yaw_rate_rad_s
        if bool(((command[:, :3] < bounds[:, 0] - 1e-5) | (command[:, :3] > bounds[:, 1] + 1e-5)).any()):
            raise ValueError('executed Planner command exceeds source command bounds')

    def origin_id(self, *, env: Any, start_ns: int, now_ns: int, ctrl_dt: float,
                  update, measured: MeasuredTrajectory, query: CriticQuery) -> str:
        # The two aligned endpoints immediately before the fork must be direct truth on the
        # same physical clock. Never project stale measurements onto the current policy query.
        if update is None or not update.aligned or measured is None:
            raise ValueError('critic fork requires a measured predecision interval')
        interval = update.aligned[-1]
        control = interval.control
        if (control.transition_id != self.decision_step - 1 or control.end_ns != now_ns
                or abs(control.end_ns - control.start_ns - round(ctrl_dt * 1e9)) > 1
                or abs(now_ns - start_ns - round(self.decision_step * ctrl_dt * 1e9)) > 1
                or any(not p.valid or p.frame_id != 'world' or p.timestamp_ns != stamp
                       or p.source_timestamps_ns != (stamp, stamp)
                       for p, stamp in ((interval.start_pose, control.start_ns), (interval.end_pose, now_ns)))):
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
