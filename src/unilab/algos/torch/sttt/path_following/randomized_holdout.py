"""Two matched physical forks, kept out of command-window admission and training."""
from __future__ import annotations

import random
from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..world_model.randomized_response import closed_loop_difference, closed_loop_segments
from ..world_model.sequence_collection import _path_delta, _wrap
from .collection import CommandWindow
from .command_evaluation_probe import _RecordedCommands, _capture, _playback_copy, _restore, _same_rng, window_digest
from .evaluation import _truth
from .latent_rollout import _frozen_model


_WINDOW_TICKS = 10
_WINDOW_COUNT = 4
_EPISODE_TICKS = _WINDOW_TICKS * _WINDOW_COUNT


@dataclass(frozen=True)
class RandomizedHoldout:
    windows: tuple[CommandWindow, ...]
    old: np.ndarray  # [4, 3]: x, y, yaw in each physical branch's window-entry frame.
    new: np.ndarray
    target: np.ndarray
    window_sha256: tuple[str, ...]
    seed: int


def _nominal_collector(controller, snapshot, windows):
    """Fork the observation-only command controller, not the optimizer or live policy."""
    nominal = copy(controller)
    nominal.updater = copy(controller.updater)
    nominal.updater._snapshot = snapshot
    nominal.inner = nominal.playback = _playback_copy(controller.playback)
    nominal.playback.future_transform = nominal._observe_query
    nominal.poses = deepcopy(controller.poses, {id(controller.env): controller.env})
    nominal.discarded_windows = controller.discarded_windows.copy()
    nominal._collector = deepcopy(controller.collector, {id(controller.discarded_windows): nominal.discarded_windows})
    nominal._ego = copy(controller._ego)
    nominal._ego.receipts = controller._ego.receipts.copy()
    nominal._causal_rows = controller._causal_rows.copy()
    nominal.trace = deque(maxlen=controller.trace.maxlen)
    nominal._queue = deque()
    nominal.frozen = True
    nominal.on_window = windows.append
    nominal.on_update = None
    return nominal


def _advance(session, commands):
    for command in commands:
        session.set_external_command(command[None])
        session.step_once()
        state = session.env.state
        if state.terminated.any() or state.truncated.any():
            raise RuntimeError('holdout terminated before completing 40 continuous physical ticks')


@torch.no_grad()
def measure_holdout(session, base, candidate, commands, seed) -> RandomizedHoldout:
    """Measure from a shared MuJoCo origin, restoring the actor and session on exit."""
    commands = np.asarray(commands, dtype=np.float32)
    if commands.shape != (_EPISODE_TICKS, 3) or not np.isfinite(commands).all():
        raise ValueError('holdout requires 40 finite [vx, vy, yaw_rate] command rows')
    ctl = session.controller
    updater = ctl.updater
    version, reference = updater.actor_snapshot()
    if (updater.window_steps != _WINDOW_TICKS or ctl.config.pose.odometry_source != 'simulation'
            or ctl.backlog or not ctl.collector.at_boundary or ctl._before is not None):
        raise RuntimeError('holdout requires an idle simulation controller at a 10-tick boundary')
    if any(theta.shape != reference.shape or not bool(torch.isfinite(theta).all()) for theta in (base, candidate)):
        raise ValueError('holdout requires finite Planner vectors in the current layout')
    base = base.to(reference)
    # The factual probe runs immediately after publication; its base is the prior execution version.
    snapshot = (version, reference) if torch.equal(base, reference) else (version - 1, base.detach().clone())

    seed = int(seed)
    origin = _capture(session)
    branch = copy(session)
    branch.command_program = branch.footprint_recorder = None
    rng = {'cpu': torch.Generator(device='cpu').manual_seed(seed).get_state()}
    device = updater.rollout.device
    device_rng = (torch.Generator(device=device).manual_seed(seed).get_state()
                  if device.type in ('cuda', 'mps') else None)
    if device.type == 'cuda':
        rng['cuda'] = device_rng
    mps = device_rng if device.type == 'mps' else None

    def start_fork(controller):
        _restore(branch, origin)
        branch.set_autoreset(False)
        branch.bind_controller(controller)
        # The snapshot restores the outside RNG state; each fork uses a common, private draw.
        random.seed(seed)
        np.random.seed(seed % (2**32))

    windows = []
    try:
        start_fork(_nominal_collector(ctl, snapshot, windows))
        updater.layout.copy_to_(updater._live_actor, snapshot[1])
        with _same_rng(ctl.playback.policy, rng, mps):
            _advance(branch, commands)
        if (len(windows) != _WINDOW_COUNT
                or any(len(w.sequence['commands']) != _WINDOW_TICKS for w in windows)
                or any(a.sequence_id != b.sequence_id or a.end_pose.timestamp_ns != b.start_pose.timestamp_ns
                       for a, b in zip(windows, windows[1:]))):
            raise RuntimeError('holdout did not collect four contiguous complete command windows')
        recorded = np.concatenate([w.sequence['commands'] for w in windows])
        if not np.allclose(recorded[:, :3], commands, rtol=0, atol=1e-7):
            raise RuntimeError('held-out execution did not use the prescribed command rows')

        playback = _playback_copy(ctl.playback)
        start_fork(_RecordedCommands(playback, recorded))
        updater.layout.copy_to_(updater._live_actor, candidate)
        new = []
        with _same_rng(playback.policy, rng, mps):
            start = _truth(branch.env)
            for tick in range(0, _EPISODE_TICKS, _WINDOW_TICKS):
                _advance(branch, commands[tick:tick + _WINDOW_TICKS])
                end = _truth(branch.env)
                new.append(_path_delta(start, end))
                start = end
    finally:
        updater.layout.copy_to_(updater._live_actor, reference)
        _restore(session, origin)

    return RandomizedHoldout(tuple(windows), np.stack([w.measured_delta for w in windows]), np.stack(new),
                             np.stack([w.command_delta for w in windows]), tuple(map(window_digest, windows)), seed)


def _difference(after, before):
    change = np.subtract(after, before, dtype=np.float64)
    change[..., 2] = _wrap(change[..., 2])
    return change


def _sign_agreement(real, predicted):
    # A tied physical outcome supplies no direction; a tied prediction misses a real nonzero direction.
    return None if real == 0 else bool(np.sign(real) == np.sign(predicted))


def _tracking_report(real_before, real_after, anchored_after, free_after):
    real_change = real_after - real_before
    anchored_change = anchored_after - real_before
    free_change = free_after - real_before
    return {'real_before': float(real_before), 'real_after': float(real_after), 'real_change': float(real_change),
            'anchored_change': float(anchored_change), 'free_change': float(free_change),
            'anchored_sign_agreement': _sign_agreement(real_change, anchored_change),
            'free_sign_agreement': _sign_agreement(real_change, free_change)}


def _tracking_windows(heldout, base):
    windows = heldout.windows
    if len(windows) != _WINDOW_COUNT or any(not torch.equal(w.theta_exec, base) for w in windows):
        raise ValueError('holdout scoring requires four command windows executed at base')
    # Collection may split a window at a reversal, or omit the split when not representable.
    # Here the observation unit is always the complete ten-tick CommandWindow.
    full = ((0, _WINDOW_TICKS),)
    tracking_windows = tuple(w if w.segments == full else replace(w, segments=full,
                             segment_measured=w.measured_delta[None], segment_targets=w.command_delta[None])
                             for w in windows)
    return tracking_windows


@torch.inference_mode(False)
@torch.enable_grad()
def fit_matched_forward(updater, comparisons):
    """Take the first clipped-gradient step that improves the scored training contrasts."""
    if not comparisons:
        raise ValueError('matched response calibration needs at least one comparison')
    wm = tuple(updater._wm.values())
    # The equal-length offline comparison used steps of 0.00048 and 0.00061.
    response_step_cap = 5e-4
    targets = []
    observations = []
    updater.model_optimizer.zero_grad(set_to_none=True)
    try:
        for pair, candidate in comparisons:
            base = pair.windows[0].theta_exec
            windows = _tracking_windows(pair, base)
            prediction = closed_loop_difference(updater, windows, base, candidate, pair.seed, train_wm=True)[:, 0]
            target = prediction.new_tensor(pair.new[:, 0] - pair.old[:, 0])
            loss = ((prediction - target) / updater.config.motion_xy_tolerance_m).square().mean()
            (loss / len(comparisons)).backward(inputs=wm)
            targets.append(target)
            observations.append(dict(seed=pair.seed, origin=pair.window_sha256, real_x=target.tolist()))
        norm = torch.nn.utils.clip_grad_norm_(wm, response_step_cap, error_if_nonfinite=True)

        @torch.no_grad()
        def score():
            predictions, losses = [], []
            for (pair, candidate), target in zip(comparisons, targets, strict=True):
                pred = closed_loop_difference(updater, pair.windows, pair.windows[0].theta_exec, candidate, pair.seed)[:, 0]
                predictions.append(pred.tolist())
                losses.append(((pred - target) / updater.config.motion_xy_tolerance_m).square().mean())
            return torch.stack(losses).mean().item(), predictions

        fit_loss, before = score()
        final_loss, after = fit_loss, before
        scale = 0.
        trials = 0
        with torch.no_grad():
            saved = [(p, p.detach().clone()) for p in wm if p.grad is not None]
            try:
                if norm > 0:
                    for trial in range(7):  # Full step down to 1/64; otherwise keep the factual WM.
                        fraction = 0.5 ** trial
                        for p, original in saved:
                            torch.add(original, p.grad, alpha=-fraction, out=p)
                        trials += 1
                        candidate_loss, predictions = score()
                        if candidate_loss < fit_loss:
                            scale, final_loss, after = fraction, candidate_loss, predictions
                            break
            finally:
                if not scale:
                    for p, original in saved:
                        p.copy_(original)
        for row, pre, post in zip(observations, before, after, strict=True):
            row.update(prefit_x=pre, postfit_x=post)
        return dict(response_steps=int(scale > 0), wm_grad_norm=float(norm), response_step_cap=response_step_cap,
                    response_optimizer='backtracked_clipped_negative_gradient', response_loss=fit_loss,
                    postfit_loss=final_loss, step_fraction=scale, trials=trials, pairs=observations)
    finally:
        updater.model_optimizer.zero_grad(set_to_none=True)


@torch.inference_mode(False)
@torch.enable_grad()
def score_holdout(updater, heldout, base, candidate, seed) -> dict:
    """Compare physical response, its anchored tangent, and a free paired response."""
    windows = heldout.windows
    tracking_windows = _tracking_windows(heldout, base)
    direction = (candidate.to(base) - base).detach()
    restore = updater.layout.flatten(updater._actor)
    try:
        updater.layout.copy_to_(updater._actor, base)
        rollout = updater.rollout
        with _frozen_model(rollout.model), _frozen_model(rollout.policy.idm):
            _, jac = rollout.linearize_anchored_windows(
                tracking_windows, parameters=updater._ordered_actor, generator=updater._generator(seed))
            anchored = (jac @ direction.to(jac)).reshape(_WINDOW_COUNT, 3).detach().cpu().numpy()
            del jac
        with torch.no_grad():
            free_before = closed_loop_segments(updater, windows, base, seed).detach().cpu().numpy()
            free_after = closed_loop_segments(updater, windows, candidate, seed).detach().cpu().numpy()
    finally:
        updater.layout.copy_to_(updater._actor, restore)

    old, new, target = (np.asarray(x, dtype=np.float64) for x in (heldout.old, heldout.new, heldout.target))
    weights = np.asarray(updater.config.axis_weights, dtype=np.float64)
    real = _difference(new, old)
    anchored_effect = _difference(anchored, 0.)
    free = _difference(free_after, free_before)
    anchored_error, free_error = np.abs(_difference(anchored, real)), np.abs(_difference(free, real))

    def loss(motion):
        return .5 * (_difference(motion, target)**2 @ weights)

    # Both predictions use the physical baseline residual: this isolates the modeled
    # response to the parameter step from the WM's error at the nominal policy.
    costs = np.stack((loss(old), loss(new), loss(old + anchored), loss(old + free)))
    segments = []
    for i, w in enumerate(windows):
        segments.append({'ticks': [i * _WINDOW_TICKS, (i + 1) * _WINDOW_TICKS],
                         'window_id': w.window_id, 'window_sha256': heldout.window_sha256[i],
                         'real_before': old[i].tolist(), 'real_after': new[i].tolist(), 'target': target[i].tolist(),
                         'real_direction': real[i].tolist(), 'anchored_Jd': anchored[i].tolist(),
                         'free_before': free_before[i].tolist(), 'free_after': free_after[i].tolist(),
                         'free_direction': free[i].tolist(),
                         'direction_sign_agreement': {
                             'anchored': [_sign_agreement(a, b) for a, b in zip(real[i], anchored_effect[i], strict=True)],
                             'free': [_sign_agreement(a, b) for a, b in zip(real[i], free[i], strict=True)]},
                         'delta_abs_error': {'anchored': anchored_error[i].tolist(), 'free': free_error[i].tolist()},
                         'tracking_cost': _tracking_report(*costs[:, i])})
    return {'seed': int(seed), 'physical_seed': int(heldout.seed), 'axis_weights': weights.tolist(),
            'axes': ['x_m', 'y_m', 'yaw_rad'], 'segments': segments,
            'delta_mae': {'anchored': anchored_error.mean(0).tolist(), 'free': free_error.mean(0).tolist()},
            'tracking_cost': _tracking_report(*costs.mean(1))}
