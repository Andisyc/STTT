"""Relative, closed-loop Planner calibration with archived 08 reference anchors."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from inspect import unwrap
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.world_model.motion import motion_prefix

from .bilateral_path_solver import BilateralPathSolver, _Segment, _WINDOW_STEPS, _WINDOWS_PER_SEGMENT
from .collection import CommandStart, CommandWindow
from .latent_rollout import _motion_jacobian
from .planner_samples import PlannerSamples, window_samples

_RECENT_PER_SIDE = 2
_ALGORITHM = 'relative_batch'
_REPLAY_WINDOWS = 16 * _WINDOWS_PER_SEGMENT


@dataclass(frozen=True)
class _Window:
    begin: tuple
    end: tuple
    sign: int
    version: int
    theta_exec: torch.Tensor
    start: CommandStart
    measured: torch.Tensor
    target: torch.Tensor
    distance: float
    replay: PlannerSamples
    segments: tuple[tuple[int, int], ...]
    segment_measured: torch.Tensor
    segment_targets: torch.Tensor


def _wrapped_error(value):
    return torch.cat((value[..., :2], wrap_to_pi(value[..., 2:3])), dim=-1)


def _native_numerics(native):
    # paired_planner loads the overlay into temporary sys.modules entries.
    # Recover the function from its actual archived owner, not the live import.
    for cls in type(native).__mro__:
        process = cls.__dict__.get('process')
        if process is not None:
            select_step = unwrap(process).__globals__.get('select_step')
            if select_step is not None:
                scope = unwrap(select_step).__globals__
                return scope['_joint_gn_step'], scope['_reference_scale_sq'], scope['_relative_mse']
    raise TypeError('relative batch solver requires the archived 08 AnchoredPlanner')


class RelativeBatchSolver:
    """Use factual turn segments and paired counterfactuals without fitting the WM."""

    _group = BilateralPathSolver._group

    def __init__(self, u, opt, native):
        if u.config.wm_ensemble_size != 1:
            raise ValueError('relative batch calibration requires the Champion single WM')
        self.u, self.opt, self._native = u, opt, native
        self._joint_gn_step, self._reference_scale_sq, self._relative_mse = _native_numerics(native)
        self._pending: list[_Window] = []
        self._pools: dict[int, deque[tuple[int, _Segment]]] = {
            sign: deque(maxlen=_RECENT_PER_SIDE) for sign in (1, -1)}

    @property
    def theta(self):
        return self._native.theta

    @property
    def version(self):
        return self._native.version

    def _predict(self, group):
        result = self.u.rollout.run_command_window(
            *group.args, **group.kwargs, generator=self.u._generator(group.seed))
        return result.window_displacement

    def _collect(self, w: CommandWindow, diagnostics):
        commands = w.sequence['commands']
        yaw = commands[:, 2]
        sign = int(np.all(yaw > 0.)) - int(np.all(yaw < 0.))
        diagnostics['window_sign'] = sign
        if not sign or len(commands) != _WINDOW_STEPS:
            self._pending.clear()
            return None

        start, end = w.start_pose, w.end_pose
        begin = (w.sequence_id, w.window_id, start.timestamp_ns, start.tracking_epoch, start.frame_id)
        finish = (w.sequence_id, w.window_id + 1, end.timestamp_ns, end.tracking_epoch, end.frame_id)
        if self._pending:
            prior = self._pending[-1]
            if (prior.end != begin or prior.version != w.actor_version or prior.sign != sign
                    or not torch.equal(prior.theta_exec, w.theta_exec)):
                self._pending.clear()
        samples = window_samples(w)
        elapsed = np.diff(w.sequence['timestamps_ns']) * 1e-9
        distance = float(np.linalg.norm(commands[:, :2], axis=1) @ elapsed)
        self._pending.append(_Window(begin, finish, sign, w.actor_version, w.theta_exec.detach(), w.start,
                                     samples.command.new_tensor(w.measured_delta), samples.command.new_tensor(w.command_delta),
                                     distance, samples, w.segments, samples.command.new_tensor(w.segment_measured),
                                     samples.command.new_tensor(w.segment_targets)))
        diagnostics['windows'] = [row.begin[1] for row in self._pending]
        diagnostics['pending_window_ids'] = diagnostics['windows']
        if len(self._pending) < _WINDOWS_PER_SEGMENT:
            return None

        windows = self._pending
        self._pending = []
        measured = motion_prefix(torch.stack([row.measured for row in windows]))[-1]
        target = motion_prefix(torch.stack([row.target for row in windows]))[-1]
        replay = PlannerSamples.cat(row.replay for row in windows)
        phases = replay.observation_history[:, -1, 64:66] if self.u.rollout.spec.family == 'legacy' else None
        first = windows[0]
        segment = _Segment(tuple(diagnostics['windows']), first.version, first.theta_exec, first.start,
                           replay.command, phases, measured - target, sum(row.distance for row in windows), replay)
        self._pools[sign].append((diagnostics['processed_count'], segment))
        diagnostics['pending_window_ids'] = []
        return windows, segment

    def _record_anchors(self, windows, committed, diagnostics):
        if any(not w.segments for w in windows):
            return False
        group = []
        for w in windows:
            a, b = w.segments[-1]
            tick = a + w.begin[1] % (b - a)
            slot = self._native.memory.key(w.replay.command[tick], switch=len(w.segments) == 2)
            evidence = SimpleNamespace(
                sequence_id=w.begin[0], window_id=w.begin[1], actor_version=w.version,
                start_pose=SimpleNamespace(timestamp_ns=w.begin[2], tracking_epoch=w.begin[3]),
                end_pose=SimpleNamespace(timestamp_ns=w.end[2], tracking_epoch=w.end[3]),
                segments=w.segments, segment_measured=w.segment_measured, segment_targets=w.segment_targets)
            group.append((evidence, None, w.replay, None, slot, tick))

        # Archived turn checks classify real reference evidence only. They never
        # participate in the Planner solve or its step acceptance.
        yaw_ok, eligible, slow_segments, runs = self._native._slow_gate(group)
        bends = self._native._bend_gate(group)
        diagnostics.update(slow_yaw_runs=runs, bend_yaw_deficits_rad=bends)
        yaw_ok &= all(abs(error) <= self.opt.slow_yaw_min_angle for error in bends)
        written = False
        if yaw_ok and self._native._on_target(group, self.theta.new_tensor(self.opt.tracking_tolerances), slow_segments):
            for use, (_, _, frames, _, slot, tick) in zip(eligible, group, strict=True):
                if use:
                    written |= self._native.memory.record_success(slot, frames.row(tick))
        if committed:
            for slot in {item[4] for item in group}:
                self._native.memory.mark_for_refresh(slot)
        return written

    @torch.enable_grad()
    def process(self, w: CommandWindow, seed: int, parameters, processed_count: int, *, prefit_x=None):
        diagnostics = {'algorithm': _ALGORITHM, 'status': 'collecting', 'processed_count': processed_count,
                       'windows': [], 'pending_window_ids': [], 'batch': [], 'solver': None, 'rejection': None}
        if processed_count <= self.opt.warmup_windows:
            diagnostics['status'] = 'warmup'
            return diagnostics, torch.zeros_like(self.theta)
        expired = []
        for pool in self._pools.values():
            while pool and processed_count - pool[0][0] >= _REPLAY_WINDOWS:
                expired.append(list(pool.popleft()[1].window_ids))
        diagnostics.update(replay_horizon_windows=_REPLAY_WINDOWS, replay_expired_windows=expired)
        complete = self._collect(w, diagnostics)
        diagnostics.update(pool_plus=len(self._pools[1]), pool_minus=len(self._pools[-1]))
        if complete is None:
            return diagnostics, torch.zeros_like(self.theta)
        windows, segment = complete
        version = self.version
        started = perf_counter()
        try:
            step = self._solve(segment, seed, parameters, diagnostics)
        finally:
            self.u.layout.copy_to_(self.u._actor, self.theta)
        diagnostics['anchor_written'] = (segment.version == version and
                                         self._record_anchors(windows, diagnostics['status'] == 'committed', diagnostics))
        diagnostics['planner_solve_s'] = perf_counter() - started
        return diagnostics, step

    def _solve(self, fresh, seed, parameters, diagnostics):
        theta, cfg = self.theta, self.opt
        layout, actor = self.u.layout, self.u._actor
        sides = [(sign, pool) for sign, pool in self._pools.items() if pool]
        by_version = {}
        for sign, pool in sides:
            mass = 1. / (len(sides) * len(pool))
            for completed, segment in pool:
                by_version.setdefault(segment.version, []).append((segment, sign, mass, completed))
        entries = [row for group in by_version.values() for row in group]
        groups = tuple(self._group(tuple(row[0] for row in rows), seed) for rows in by_version.values())
        batch = [{'windows': list(segment.window_ids), 'sign': sign, 'exec_version': segment.version,
                  'weight': mass, 'command_distance_m': segment.command_distance,
                  'age_windows': diagnostics['processed_count'] - completed}
                 for segment, sign, mass, completed in entries]
        diagnostics.update(status='rejected', batch=batch, batch_window_ids=[row['windows'] for row in batch],
                           batch_signs=[row['sign'] for row in batch], batch_exec_versions=[row['exec_version'] for row in batch],
                           rollout_group_seeds=[group.seed for group in groups])

        def reject(reason):
            diagnostics['rejection'] = reason
            return torch.zeros_like(theta)

        baselines, currents, jacobians = [], [], []
        for group in groups:
            execution = group.segments[0]
            factual = None
            if execution.version != self.version:
                with torch.no_grad():
                    layout.copy_to_(actor, execution.theta_exec)
                    factual = self._predict(group)
            layout.copy_to_(actor, theta)
            prediction = self._predict(group)
            if not bool(prediction.isfinite().all()):
                return reject('nonfinite_prediction')
            current, jacobian = _motion_jacobian(prediction.reshape(-1), parameters)
            del prediction
            current = current.reshape(len(group.segments), 3)
            currents.append(current)
            baselines.append(current if factual is None else factual)
            jacobians.append(jacobian)
        measured = torch.stack([row[0].measured_error for row in entries])
        factual = torch.cat(baselines)
        axes = theta.new_tensor(cfg.axis_weights)
        mass = theta.new_tensor([row[2] for row in entries])
        scale = (mass[:, None] * axes).sqrt()

        def residual(predicted):
            return (_wrapped_error(measured + (predicted - factual)) * scale).reshape(-1).to(theta)

        e = residual(torch.cat(currents))
        j = torch.cat(jacobians).to(theta) * scale.reshape(-1, 1)
        if not bool(e.isfinite().all() & j.isfinite().all()):
            return reject('nonfinite_linearization')

        reference = self._native.reference
        anchors = self._native.memory.anchors()
        old = [(sample, self._reference_scale_sq(sample)) for sample in anchors.values()]
        if old and cfg.keep_weight:
            d, iterations = self._joint_gn_step(theta, j, e, old, reference, cfg.keep_weight, cfg.step_ridge, cfg.cg_iters)
            diagnostics.update(solver='joint_gn_cg', cg_iterations=iterations)
        else:
            # Exact task-space DLS branch of archived 08 select_step, with the
            # already normalized relative-residual rows in place of native rows.
            gram = j @ j.T
            gram.diagonal().add_(cfg.step_ridge)
            d = -(j.T @ torch.linalg.solve(gram, e))
            diagnostics.update(solver='task_space_dls', cg_iterations=0)
        if d is None or not bool(d.isfinite().all()):
            return reject('invalid_gn_step')
        return self._accept(theta, d, e, groups, residual, fresh, old, diagnostics, reject)

    @torch.no_grad()
    def _accept(self, theta, d, e, groups, residual, fresh, old, diagnostics, reject):
        cfg = self.opt
        reference = self._native.reference
        current = fresh.replay
        if fresh.version != self.version:
            current = current._replace(reference=reference(theta, current))
        current_scale = self._reference_scale_sq(current)
        baseline = [self._relative_mse(theta, batch, reference, scale) for batch, scale in old]
        bounds = [mse.clamp_min(cfg.anchor_limit**2) for mse in baseline]
        keep = .5 * cfg.keep_weight / len(old) if old else 0.
        task_before = float(.5 * e.dot(e))
        anchor_before = keep * sum(float(mse.mean()) for mse in baseline)
        before = task_before + anchor_before
        diagnostics.update(task_before=task_before, task_after=task_before, anchor_before=anchor_before,
                           anchor_after=anchor_before, loss_before=before, loss_after=before)
        if not math.isfinite(before):
            return reject('nonfinite_objective')

        reason = 'no_nonlinear_total_decrease'
        for attempt in range(cfg.max_backtracks + 1):
            diagnostics['backtracks'] = attempt
            candidate = torch.add(theta, d, alpha=.5**attempt)
            if torch.equal(candidate, theta):
                break
            current_rms = float(self._relative_mse(candidate, current, reference, current_scale).max().sqrt())
            diagnostics['current_reference_rms_max'] = current_rms if math.isfinite(current_rms) else None
            if not current_rms <= cfg.reference_limit:
                reason = 'current_reference_limit'
                continue
            mses = [self._relative_mse(candidate, batch, reference, scale) for batch, scale in old]
            old_rms = max((float(mse.max().sqrt()) for mse in mses), default=0.)
            diagnostics['old_reference_rms_max'] = old_rms if math.isfinite(old_rms) else None
            if any(not bool((mse <= bound).all()) for mse, bound in zip(mses, bounds, strict=True)):
                reason = 'old_reference_limit'
                continue
            self.u.layout.copy_to_(self.u._actor, candidate)
            error = residual(torch.cat([self._predict(group) for group in groups]))
            task_after = float(.5 * error.dot(error))
            anchor_after = keep * sum(float(mse.mean()) for mse in mses)
            after = task_after + anchor_after
            if not math.isfinite(after) or not after < before:
                reason = 'no_nonlinear_total_decrease'
                continue
            self._native.theta = candidate
            self._native.version += 1
            diagnostics.update(status='committed', task_after=task_after, anchor_after=anchor_after, loss_after=after)
            return candidate - theta
        return reject(reason)

    def state_dict(self):
        """Tensor/primitive-only state for torch.load(weights_only=True)."""
        def pack(row):
            state = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in vars(row).items()
                     if k not in ('start', 'replay', 'commands', 'phases')}
            state['start'] = {k: None if v is None else v.detach().cpu() for k, v in vars(row.start).items()}
            state['replay'] = tuple(x.detach().cpu() for x in row.replay)
            return state

        return {'algorithm': _ALGORITHM, 'schema_version': 1, 'native': self._native.state_dict(),
                'slow_tail': self._native._slow_tail, 'bend_tail': self._native._bend_tail,
                'pending': [pack(row) for row in self._pending],
                'pools': {sign: [(completed, pack(row)) for completed, row in pool]
                          for sign, pool in self._pools.items()}}

    def load_state_dict(self, state):
        if (state.get('algorithm') != _ALGORITHM or state.get('schema_version') != 1
                or set(state['pools']) != set(self._pools)
                or len(state['pending']) >= _WINDOWS_PER_SEGMENT
                or any(len(pool) > _RECENT_PER_SIDE for pool in state['pools'].values())):
            raise ValueError('incompatible relative batch Planner checkpoint')
        device = self.u.rollout.device

        def unpack(raw, kind):
            row = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()
                   if k not in ('start', 'replay')}
            row['start'] = CommandStart(**{k: None if v is None else v.to(device) for k, v in raw['start'].items()})
            replay = row['replay'] = PlannerSamples(*(x.to(device) for x in raw['replay']))
            if kind is _Segment:
                row['commands'] = replay.command
                row['phases'] = (replay.observation_history[:, -1, 64:66]
                                 if self.u.rollout.spec.family == 'legacy' else None)
            return kind(**row)

        pending = [unpack(row, _Window) for row in state['pending']]
        pools = {sign: deque(((completed, unpack(row, _Segment)) for completed, row in rows),
                             maxlen=_RECENT_PER_SIDE)
                 for sign, rows in state['pools'].items()}
        self._native.load_state_dict(state['native'])
        self._native._slow_tail = state['slow_tail']
        self._native._bend_tail = state['bend_tail']
        self._pending, self._pools = pending, pools
