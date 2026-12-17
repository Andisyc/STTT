"""Paired closed-loop Planner updates on measured left and right path segments."""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.world_model.command_planner_step import FunctionalPlannerReference, reference_scale_sq
from unilab.algos.torch.sttt.world_model.motion import motion_prefix

from .planner_samples import PlannerSamples, window_samples

if TYPE_CHECKING:
    from .collection import CommandStart, CommandWindow

_WINDOW_STEPS = 10
_WINDOWS_PER_SEGMENT = 4
_SEGMENTS_PER_SIDE = 2
_POOL_CAPACITY = 16
_INITIAL_STEP = .04
_MAX_TRIALS = 25
_REFERENCE_LIMIT = .05

Pose = tuple[float, float, float]


def _compose(pose: Pose, delta: np.ndarray) -> Pose:
    x, y, yaw = pose
    dx, dy, dyaw = map(float, delta)
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * dx - s * dy, y + s * dx + c * dy, yaw + dyaw


def _endpoint_error(measured: Pose, target: Pose, measured_origin: Pose) -> Pose:
    # Both endpoints are expressed in the measured start heading. Subtracting
    # cancels the shared translation, not the accumulated path or heading error.
    dx, dy = measured[0] - target[0], measured[1] - target[1]
    c, s = math.cos(measured_origin[2]), math.sin(measured_origin[2])
    return c * dx + s * dy, -s * dx + c * dy, measured[2] - target[2]


@dataclass(frozen=True)
class _Segment:
    window_ids: tuple[int, ...]
    version: int
    theta_exec: torch.Tensor
    start: CommandStart
    commands: torch.Tensor
    phases: torch.Tensor | None
    measured_error: torch.Tensor
    command_distance: float
    replay: PlannerSamples


@dataclass(frozen=True)
class _RolloutGroup:
    segments: tuple[_Segment, ...]
    args: tuple[torch.Tensor, ...]
    kwargs: dict[str, torch.Tensor | None]
    seed: int


class BilateralPathSolver:
    """Install after updater initialization with ``u.solver = BilateralPathSolver(u, opt)``.

    The command updater fits the WM before ``process`` and restores and publishes
    the Planner's accepted ``theta`` afterward. No replay branch modifies the WM.
    """

    def __init__(self, u, opt):
        self.u = u
        self.theta = u.solver.theta.detach()
        self.version = u.solver.version
        self._weights = torch.as_tensor(opt.axis_weights, dtype=u.rollout.dtype, device=u.rollout.device)
        self._limit = min(float(opt.reference_limit), _REFERENCE_LIMIT)
        self._reference = FunctionalPlannerReference(u.rollout.policy, u.rollout.spec, u.layout)
        self._rng = random.Random(0)
        self._pools: dict[int, deque[_Segment]] = {sign: deque(maxlen=_POOL_CAPACITY) for sign in (1, -1)}
        self._pending: list[CommandWindow] = []
        self._pending_errors: list[Pose] = []
        self._pending_sign = 0
        self._measured_pose = self._target_pose = self._segment_origin = (0., 0., 0.)
        self._last_endpoint: tuple[int, int, int, int, str] | None = None

    def _collect(self, w: CommandWindow, diagnostics: dict) -> bool:
        start, end = w.start_pose, w.end_pose
        contiguous = self._last_endpoint == (
            w.sequence_id, w.window_id - 1, start.timestamp_ns, start.tracking_epoch, start.frame_id)
        if not contiguous:
            diagnostics['origin_reset'] = self._last_endpoint is not None
            self._measured_pose = self._target_pose = (0., 0., 0.)
            self._pending.clear()
            self._pending_errors.clear()
        self._last_endpoint = (w.sequence_id, w.window_id, end.timestamp_ns, end.tracking_epoch, end.frame_id)
        measured_start = self._measured_pose
        self._measured_pose = _compose(measured_start, w.measured_delta)
        self._target_pose = _compose(self._target_pose, w.command_delta)

        commands = w.sequence['commands']
        yaw = commands[:, 2]
        sign = int(np.all(yaw > 0.)) - int(np.all(yaw < 0.))
        diagnostics['window_sign'] = sign
        if (not sign or len(commands) != _WINDOW_STEPS or
                (self._pending and (sign != self._pending_sign or w.actor_version != self._pending[-1].actor_version))):
            self._pending.clear()
            self._pending_errors.clear()
        if not sign or len(commands) != _WINDOW_STEPS:
            return False
        if not self._pending:
            self._segment_origin = measured_start
            self._pending_sign = sign
        self._pending.append(w)
        self._pending_errors.append(_endpoint_error(self._measured_pose, self._target_pose, self._segment_origin))
        diagnostics['pending_window_ids'] = [row.window_id for row in self._pending]
        if len(self._pending) < _WINDOWS_PER_SEGMENT:
            return False

        rollout = self.u.rollout
        windows = self._pending
        commands = np.concatenate([row.sequence['commands'] for row in windows])
        # Integrate the magnitude of the commanded horizontal velocity, not the chord.
        intervals = np.concatenate([np.diff(row.sequence['timestamps_ns']) for row in windows])
        distance = float(np.linalg.norm(commands[:, :2], axis=1) @ intervals * 1e-9)
        commands = torch.as_tensor(commands, dtype=rollout.dtype, device=rollout.device)
        phases = None
        if rollout.spec.family == 'legacy':
            # The two clock channels are exogenous. No recorded future body state or action enters a rollout.
            recorded_clock = np.concatenate([row.sequence['observations'][:-1, 64:66] for row in windows])
            phases = torch.as_tensor(recorded_clock, dtype=rollout.dtype, device=rollout.device)
        first = windows[0]
        segment = _Segment(tuple(row.window_id for row in windows), first.actor_version, first.theta_exec,
                           first.start, commands, phases, commands.new_tensor(self._pending_errors), distance,
                           PlannerSamples.cat(window_samples(row) for row in windows))
        self._pools[sign].append(segment)
        diagnostics.update(segment_window_ids=list(segment.window_ids), segment_sign=sign,
                           segment_exec_version=segment.version, segment_command_distance_m=distance)
        self._pending.clear()
        self._pending_errors.clear()
        return True

    def _group(self, segments: tuple[_Segment, ...], seed: int) -> _RolloutGroup:
        def histories(name):
            values = tuple(getattr(segment.start, name) for segment in segments)
            return values[0] if len(values) == 1 else torch.cat(values)

        def trajectories(name):
            values = tuple(getattr(segment, name) for segment in segments)
            if values[0] is None:
                return None
            return values[0][None] if len(values) == 1 else torch.stack(values)

        args = (histories('observation_history'), histories('action_history'), histories('history_valid_mask'),
                trajectories('commands'))
        kwargs = {name: histories(name) for name in ('ego_motion', 'ego_valid', 'ego_age_s')}
        kwargs['source_phases'] = trajectories('phases')
        group_seed = (seed * 2129 + segments[0].window_ids[0]) % (2**63)
        return _RolloutGroup(segments, args, kwargs, group_seed)

    def _predict(self, group: _RolloutGroup) -> torch.Tensor:
        result = self.u.rollout.run_command_window(*group.args, **group.kwargs, generator=self.u._generator(group.seed))
        return motion_prefix(result.body_delta)[:, _WINDOW_STEPS::_WINDOW_STEPS]

    @torch.enable_grad()
    def process(self, w: CommandWindow, seed: int, pars, count: int, **unused) -> tuple[dict, torch.Tensor]:
        diagnostics = {'algorithm': 'bilateral_path', 'status': 'collecting', 'processed_count': count,
                       'pending_window_ids': []}
        ready = self._collect(w, diagnostics)
        positive, negative = self._pools.values()
        diagnostics.update(pool_plus=len(positive), pool_minus=len(negative))
        if not ready or min(len(positive), len(negative)) < _SEGMENTS_PER_SIDE:
            return diagnostics, torch.zeros_like(self.theta)
        start = perf_counter()
        step = self._solve(seed, pars, diagnostics)
        diagnostics['planner_solve_s'] = perf_counter() - start
        return diagnostics, step

    def _solve(self, seed: int, pars, diagnostics: dict) -> torch.Tensor:
        old = self.theta
        layout, actor = self.u.layout, self.u._actor
        selected = [segment for pool in self._pools.values() for segment in self._rng.sample(list(pool), _SEGMENTS_PER_SIDE)]
        by_version: dict[int, list[int]] = {}
        for i, segment in enumerate(selected):
            by_version.setdefault(segment.version, []).append(i)
        groups = tuple(self._group(tuple(selected[i] for i in ids), seed) for ids in by_version.values())
        order = [i for ids in by_version.values() for i in ids]
        side_order = torch.as_tensor(np.argsort(order), device=old.device)
        distance = self._weights.new_tensor([selected[i].command_distance for i in order])[:, None]
        measured_error = torch.stack([selected[i].measured_error for i in order])
        diagnostics.update(batch_window_ids=[list(segment.window_ids) for segment in selected],
                           batch_signs=[1] * _SEGMENTS_PER_SIDE + [-1] * _SEGMENTS_PER_SIDE,
                           batch_exec_versions=[segment.version for segment in selected],
                           batch_command_distance_m=[segment.command_distance for segment in selected],
                           rollout_group_seeds=[group.seed for group in groups], status='rejected')

        baselines = []
        with torch.no_grad():
            for group in groups:
                segment = group.segments[0]
                if segment.version == self.version:
                    # The differentiated current prediction can itself supply its factual baseline.
                    baselines.append(None)
                else:
                    layout.copy_to_(actor, segment.theta_exec)
                    baselines.append(self._predict(group))
        layout.copy_to_(actor, old)
        current = tuple(self._predict(group) for group in groups)
        baseline = torch.cat([value.detach() if factual is None else factual
                              for value, factual in zip(current, baselines, strict=True)])

        def score(change):
            residual = measured_error + change
            scaled_yaw = wrap_to_pi(residual[..., 2]) * distance
            cost = ((residual[..., :2].square() * self._weights[:2]).sum(-1)
                    + scaled_yaw.square() * self._weights[2]).mean(-1)
            side = cost.index_select(0, side_order).reshape(2, _SEGMENTS_PER_SIDE).mean(1)
            return .5 * (side.mean() + side.amax()), side

        difference = torch.cat(current) - baseline
        loss, sides = score(difference)
        if not bool(loss.isfinite()):
            diagnostics['rejection'] = 'nonfinite_loss'
            return torch.zeros_like(old)
        before, (c_plus, c_minus) = float(loss.detach()), sides.detach().tolist()
        grad = torch.cat([value.reshape(-1) for value in torch.autograd.grad(loss, pars)]).to(old)
        norm = float(grad.norm())
        diagnostics.update(loss_before=before, loss_after=before, loss_plus_before=c_plus, loss_plus_after=c_plus,
                           loss_minus_before=c_minus, loss_minus_after=c_minus,
                           paired_prediction_diff_max=float(difference.detach().abs().amax()),
                           grad_norm=norm if math.isfinite(norm) else None)
        if not math.isfinite(norm) or norm == 0.:
            diagnostics['rejection'] = 'invalid_gradient'
            return torch.zeros_like(old)

        direction = grad * (-_INITIAL_STEP / norm)
        with torch.no_grad():
            return self._backtrack(old, direction, groups, baseline, score, before, diagnostics)

    def _backtrack(self, old, direction, groups, baseline, score, before, diagnostics) -> torch.Tensor:
        layout, actor = self.u.layout, self.u._actor
        replay = None
        diagnostics['rejection'] = 'no_strict_decrease'
        for k in range(_MAX_TRIALS):
            candidate = torch.add(old, direction, alpha=.5**k)
            if torch.equal(candidate, old):
                break
            diagnostics['halvings'] = k
            layout.copy_to_(actor, candidate)
            loss, sides = score(torch.cat([self._predict(group) for group in groups]) - baseline)
            after = float(loss)
            if not math.isfinite(after) or after >= before:
                continue
            if replay is None:
                positive, negative = self._pools.values()
                replay = PlannerSamples.cat(segment.replay for pool in (positive, negative) for segment in pool)
                plus_queries = len(positive) * _WINDOWS_PER_SEGMENT * _WINDOW_STEPS
                reference = self._reference(old, replay)
                scale = reference_scale_sq(reference)
                diagnostics['trust_query_count'] = len(scale)
            delta = self._reference(candidate, replay) - reference
            mse = delta.flatten(1).square().mean(1) / scale
            plus, minus = float(mse[:plus_queries].amax().sqrt()), float(mse[plus_queries:].amax().sqrt())
            diagnostics.update(trust_rms_plus=plus if math.isfinite(plus) else None,
                               trust_rms_minus=minus if math.isfinite(minus) else None,
                               trust_rms_max=max(plus, minus) if math.isfinite(plus) and math.isfinite(minus) else None)
            if not (plus <= self._limit and minus <= self._limit):
                diagnostics['rejection'] = 'replay_reference_limit'
                continue
            self.theta = candidate
            self.version += 1
            c_plus, c_minus = sides.tolist()
            diagnostics.update(status='committed', loss_after=after, loss_plus_after=c_plus, loss_minus_after=c_minus)
            del diagnostics['rejection']
            return candidate - old
        return torch.zeros_like(old)
