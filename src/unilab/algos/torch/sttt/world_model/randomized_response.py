"""WM-only identification of randomized, finite Planner intervention responses."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from ..path_following.collection import CommandWindow, integrate_command_window
from ..path_following.reference import pose_identity
from .motion import window_motion

if TYPE_CHECKING:
    from .command_online import CommandLoRAUpdater

_WINDOWS, _TICKS = 4, 10


def _check_clip(windows: tuple[CommandWindow, ...], period_ns: int) -> None:
    if not isinstance(windows, tuple) or len(windows) != _WINDOWS:
        raise ValueError("response clips must be tuples of four complete 10-tick command windows")
    previous = None
    for window in windows:
        if not isinstance(window, CommandWindow):
            raise ValueError("response clips require collected CommandWindow evidence")
        seq = window.sequence
        times = seq['timestamps_ns']
        start, end = window.start_pose, window.end_pose
        if (len(seq['commands']) != _TICKS or times.shape != (_TICKS + 1,) or times.dtype.kind != 'i'
                or not np.all(np.abs(np.diff(times) - period_ns) <= 1)
                or not np.array_equal(seq['window_start'], [0])
                or not np.array_equal(seq['window_end'], [_TICKS])
                or not np.array_equal(seq['window_valid'], [True]) or seq['terminal'].any()
                or not (start.valid and end.valid and start.frame_id)
                or (times[0], times[-1]) != (start.timestamp_ns, end.timestamp_ns)
                or start.sequence_id != window.sequence_id or pose_identity(start) != pose_identity(end)):
            raise ValueError("response clips require complete measured 10-tick command windows")
        if previous is not None and (window.window_id != previous.window_id + 1
                or pose_identity(start) != pose_identity(previous.end_pose)
                or start.timestamp_ns != previous.end_pose.timestamp_ns):
            raise ValueError("response clip windows are not physically contiguous")
        previous = window


def _recorded_inputs(updater: CommandLoRAUpdater, clips: Sequence[tuple[CommandWindow, ...]]) -> dict:
    rollout = updater.rollout
    first = tuple(windows[0].start for windows in clips)

    def history(field):
        parts = tuple(getattr(start, field) for start in first)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def tensor(rows):
        return torch.as_tensor(np.asarray(rows), device=rollout.device, dtype=rollout.dtype)

    commands = tensor([[w.sequence['commands'] for w in windows] for windows in clips]).flatten(1, 2)
    if not torch.equal(commands[:, 0], history('command')):
        raise ValueError("response clip's first command differs from its recorded start")
    # Legacy phase lives in the last two channels of each actual policy query;
    # the preceding window's terminal row can predate a command-fixed clock reset.
    phases = None
    if rollout.spec.family == 'legacy':
        phases = tensor([[w.sequence['observations'][:_TICKS, 64:66] for w in windows]
                         for windows in clips]).flatten(1, 2)
    return dict(commands=commands, source_phases=phases, observation_history=history('observation_history'),
                action_history=history('action_history'), history_valid_mask=history('history_valid_mask'),
                ego_motion=history('ego_motion'), ego_valid=history('ego_valid'), ego_age_s=history('ego_age_s'))


class _ClosedLoop(nn.Module):
    def __init__(self, updater: CommandLoRAUpdater) -> None:
        super().__init__()
        self.rollout = updater.rollout
        self.policy = self.rollout.policy
        self.layout = updater.layout
        self.actor_sizes = tuple(updater._actor[name].numel() for name in self.layout.names)

    def forward(self, **inputs) -> torch.Tensor:
        body = self.rollout.run_command_window(**inputs).body_delta
        starts = torch.arange(0, _WINDOWS * _TICKS, _TICKS, device=body.device).expand(body.shape[0], -1)
        return window_motion(body, starts, starts + _TICKS)

    def at(self, theta: torch.Tensor, inputs: dict, seed: int, *, train_wm: bool = False) -> torch.Tensor:
        if (theta.shape != (self.layout.numel,) or not theta.is_floating_point()
                or not bool(theta.isfinite().all())):
            raise ValueError("response branches require a finite flat Planner vector")
        params = theta.detach().to(device=self.rollout.device, dtype=self.rollout.dtype)
        actor = {f'policy.{name}': value.view(shape) for name, shape, value in
                 zip(self.layout.names, self.layout.shapes, params.split(self.actor_sizes), strict=True)}
        # Do not copy into real Parameters: both branch graphs may save their fixed
        # Planner weights for input VJPs. functional_call restores them on error too.
        generator = torch.Generator(device=self.rollout.device).manual_seed(seed)
        return functional_call(self, actor, (), dict(inputs, generator=generator, _train_wm=train_wm))


@torch.no_grad()
def closed_loop_segments(updater: CommandLoRAUpdater, windows: tuple[CommandWindow, ...],
                         theta: torch.Tensor, seed: int) -> torch.Tensor:
    """Forecast four endpoint displacements in their moving 10-tick window origins."""
    _check_clip(windows, round(updater.ctrl_dt * 1e9))
    return _ClosedLoop(updater).at(theta, _recorded_inputs(updater, (windows,)), seed)[0]


def closed_loop_difference(updater, windows, base, candidate, seed, *, train_wm=False):
    """Finite policy contrast: identical initial history, commands and random numbers."""
    _check_clip(windows, round(updater.ctrl_dt * 1e9))
    rollout = _ClosedLoop(updater)
    inputs = _recorded_inputs(updater, (windows,))
    with torch.set_grad_enabled(train_wm):
        return (rollout.at(candidate, inputs, seed, train_wm=train_wm)
                - rollout.at(base, inputs, seed, train_wm=train_wm))[0]


@torch.enable_grad()
def fit_response_group(updater: CommandLoRAUpdater, base: torch.Tensor, direction: torch.Tensor, amplitude: float,
                       clips: Sequence[tuple[CommandWindow, ...]], signs: Sequence[int], seed: int) -> dict:
    """Fit the plus/minus group-mean response from a balanced, randomly ordered block."""
    if (not clips or len(clips) != len(signs) or any(z not in (-1, 1) for z in signs)
            or not math.isfinite(amplitude) or amplitude <= 0.):
        raise ValueError("response requires a nonempty group with one ±1 sign per clip and positive amplitude")
    n_plus = sum(int(z == 1) for z in signs)
    if 2 * n_plus != len(signs):
        raise ValueError("response requires equal numbers of positive and negative clips")
    if (base.shape != (updater.layout.numel,) or direction.shape != base.shape
            or not base.is_floating_point() or direction.dtype != base.dtype or direction.device != base.device
            or not bool(base.isfinite().all() & direction.isfinite().all())):
        raise ValueError("response inputs must be matching finite flat Planner vectors")
    if updater._frozen or updater.wm_ensemble is not None or torch.is_inference_mode_enabled():
        raise RuntimeError("response fitting requires an unfrozen single-WM learner outside inference_mode")
    with torch.no_grad():
        perturbation = amplitude * direction
        minus, plus = base - perturbation, base + perturbation
        period_ns = round(updater.ctrl_dt * 1e9)
        residuals = []
        for windows, z in zip(clips, signs, strict=True):
            _check_clip(windows, period_ns)
            expected = plus if z == 1 else minus
            rows = []
            for window in windows:
                actual = window.theta_exec
                if actual.dtype != expected.dtype or not torch.equal(actual.to(expected.device), expected):
                    raise ValueError("response window theta_exec differs from base + sign * amplitude * direction")
                measured, target = window.measured_delta, window.command_delta
                if (not np.array_equal(measured, window.sequence['window_delta'][0])
                        or not np.isfinite(measured).all() or not np.array_equal(target, integrate_command_window(
                            window.sequence['commands'], window.sequence['timestamps_ns']))):
                    raise ValueError("response window displacement provenance does not match its physical record")
                rows.append(measured - target)
            residuals.append(rows)
        inputs = _recorded_inputs(updater, clips)
        scores = inputs['commands'].new_tensor(np.asarray(residuals))
        positive = torch.as_tensor(signs, device=scores.device) == 1
        pos, neg = scores[positive], scores[~positive]
        target = pos.mean(0) - neg.mean(0)
        n = len(clips)
        # Descriptive uncertainty of the two means, using within-sign variation.
        stderr = ((pos.var(0) + neg.var(0)) / n_plus).sqrt() if n_plus > 1 else None
        xy, yaw = updater.config.motion_xy_tolerance_m, updater.config.motion_yaw_tolerance_rad
        scale = target.new_tensor((xy, xy, yaw))

    params = tuple(updater._wm.values())
    optimizer = updater.model_optimizer
    optimized = {id(param) for group in optimizer.param_groups for param in group['params']}
    if not params or optimized != {id(param) for param in params} or any(not param.requires_grad for param in params):
        raise RuntimeError("response optimizer must own exactly the trainable WM adapters")
    rollout = _ClosedLoop(updater)
    optimizer.zero_grad(set_to_none=True)
    try:
        # Each branch uses the same histories, commands and posterior/prior RNG draws.
        # Average the paired finite contrasts over all starts, not over sign strata.
        prediction = (rollout.at(plus, inputs, seed, train_wm=True)
                      - rollout.at(minus, inputs, seed, train_wm=True)).mean(0)
        loss = ((prediction - target) / scale).square().mean()
        if not bool(loss.isfinite()) or (stderr is not None and not bool(stderr.isfinite().all())):
            raise ValueError("nonfinite randomized WM response loss or uncertainty")
        loss.backward(inputs=params)
        if any(param.grad is None for param in params):
            raise RuntimeError("missing gradient for a randomized response WM adapter")
        norm = torch.nn.utils.clip_grad_norm_(params, updater.config.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)

    return dict(response_steps=1, response_loss=float(loss.detach()), wm_grad_norm=float(norm),
                clip_count=n, plus_count=n_plus, minus_count=n - n_plus, two_signs_observed=0 < n_plus < n,
                target_response=target.tolist(), prefit_response=prediction.detach().tolist(),
                standard_error=None if stderr is None else stderr.tolist(), standard_error_clip_count=n if stderr is not None else 0,
                coordinates_above_2se=None if stderr is None else int((target.abs() > 2 * stderr).sum()),
                tolerances=scale.tolist())
