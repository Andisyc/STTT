"""No-fit, source-policy MuJoCo forks for selecting and reporting nominal WM responses."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from ..path_following.command_evaluation import _configuration, _load_check, _session
from ..path_following.command_evaluation_probe import _physical_pair, motion_difference, window_digest
from ..path_following.planner_lora import adapter_parameters, inject_planner_lora
from .recursive_update import build_parameter_layout

H = 10
# Report numerical nulls separately rather than declaring a random sign or an infinite gain.
_ZERO = 1e-6  # m for x,y and rad for yaw


@dataclass(frozen=True)
class ResponseCase:
    regime: str
    start_tick: int
    commands: tuple[tuple[float, float, float], ...]
    physical_seed: int
    direction_seed: int
    forecast_seed: int


def build_nominal_response_cases(*, split: str, seed: int) -> tuple[ResponseCase, ...]:
    """Balanced source commands; each split owns different starts, directions and latent draws."""
    partitions = {'selection': 0, 'report': 1, 'smoke': 2}
    if split not in partitions or type(seed) is not int or seed < 0:
        raise ValueError('expected selection, report or smoke split and a nonnegative experiment seed')
    partition = partitions[split]
    physical, directions, forecasts, amplitudes = np.random.SeedSequence([seed, partition]).spawn(4)
    physical_seed = int(physical.generate_state(1)[0])
    rng = np.random.default_rng(amplitudes)
    straight = (float(rng.uniform(.25, .35)), 0., 0.)
    side = (0., float(rng.uniform(.12, .22)) * (-1 if partition % 2 else 1), 0.)
    left = (straight[0], 0., float(rng.uniform(.25, .4)))
    right = (straight[0], 0., -float(rng.uniform(.25, .4)))
    tables = [('straight', (straight,) * H), ('side', (side,) * H), ('left', (left,) * H),
              ('right', (right,) * H), ('switch', (left,) * (H // 2) + (right,) * (H // 2))]
    # Even deterministic-reset simulation gets non-overlapping physical windows (not merely new seeds).
    return tuple(ResponseCase(name, H * (2 + partition + 4 * i), commands, physical_seed, int(d), int(f))
                 for i, ((name, commands), d, f) in enumerate(zip(tables, directions.generate_state(len(tables)),
                     forecasts.generate_state(len(tables)), strict=True)) if split != 'smoke' or i == 0)


class FrozenResponseProbe:
    """Single-thread, shared source policy for physical and imagined forks. No solver or optimizer."""

    window_steps = H

    def __init__(self, rollout, learning, basis_seed, *, source_sha256, wm_sha256):
        self.rollout = rollout
        rollout.model.eval().requires_grad_(False)
        self.source_sha256, self.wm_sha256 = source_sha256, wm_sha256
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(basis_seed)
            inject_planner_lora(rollout.policy, rank=learning.lora_rank, alpha=learning.lora_alpha)
        self.parameters = adapter_parameters(rollout.policy)
        self.layout = build_parameter_layout(self.parameters)
        self.before = self.layout.flatten(self.parameters)
        self.step_norm = learning.max_step_norm

    def actor_snapshot(self):
        return 0, self.before

    def direction(self, seed):
        # Only B contributes at the unadapted source (B=0). Never consult a WM or a learned delta.
        rng = torch.Generator().manual_seed(seed)
        d = torch.zeros_like(self.before)
        offset = 0
        for name in self.layout.names:
            n = self.parameters[name].numel()
            if name.endswith('_B.weight'):
                d[offset:offset + n].normal_(generator=rng)
            offset += n
        return d.mul_(self.step_norm / d.norm())

    @torch.inference_mode(False)
    def _forecast_at(self, window, theta, seed, *, jacobian):
        rollout, start = self.rollout, window.start
        args = (start.observation_history, start.action_history, start.history_valid_mask,
                torch.as_tensor(window.sequence['commands'], dtype=rollout.dtype)[None])
        kwargs = dict(ego_motion=start.ego_motion, ego_valid=start.ego_valid, ego_age_s=start.ego_age_s,
                      generator=torch.Generator().manual_seed(seed))
        if rollout.spec.family == 'legacy':
            kwargs['source_phases'] = torch.as_tensor(window.sequence['observations'][:-1, 64:66], dtype=rollout.dtype)[None]
        self.layout.copy_to_(self.parameters, theta)
        try:
            if jacobian:
                return rollout.linearize_command_window(*args, **kwargs,
                    parameters=tuple(self.parameters[name] for name in self.layout.names))
            with torch.no_grad():
                result = rollout.run_command_window(*args, **kwargs)
                return result.window_displacement[0], result.actions[0]
        finally:
            self.layout.copy_to_(self.parameters, self.before)


def _response_errors(predicted, measured):
    pred, true = np.asarray(predicted), np.asarray(measured)
    if pred.shape != (3,) or true.shape != (3,) or not np.isfinite([pred, true]).all():
        raise ValueError('response requires finite x,y,yaw vectors')
    p, t = abs(pred), abs(true)
    return {'predicted': pred.tolist(), 'error': motion_difference(pred, true).tolist(),
            'magnitude_error': (p - t).tolist(), 'true_near_zero': (t <= _ZERO).tolist(),
            'predicted_near_zero': (p <= _ZERO).tolist(),
            'sign_correct': [None if b <= _ZERO else bool(a > _ZERO and np.sign(x) == np.sign(y))
                             for a, b, x, y in zip(p, t, pred, true, strict=True)],
            'magnitude_ratio': [None if b <= _ZERO else float(a / b) for a, b in zip(p, t, strict=True)]}


def _digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy()).hexdigest()


@torch.inference_mode(False)
def evaluate_nominal_response(*, checkpoint: Path, policy_checkpoint: Path, root: Path, split: str,
                              seed: int, xy_tolerance: float, yaw_tolerance: float) -> dict:
    """Lower is better: worst tolerance-normalized response RMSE over both probes and three axes."""
    cases = build_nominal_response_cases(split=split, seed=seed)
    tol = np.asarray([xy_tolerance, xy_tolerance, yaw_tolerance], dtype=np.float64)
    if not np.isfinite(tol).all() or not np.all(tol > 0):
        raise ValueError('response tolerances must be finite and positive')
    root = Path(root).resolve()
    files = {k: {'path': str((root / v).resolve(strict=True))} for k, v in [('wm', checkpoint), ('policy', policy_checkpoint)]}
    cfg = SimpleNamespace(source_overrides=(), pose_source='simulation', payload_kg=0.)
    physical_seed = cases[0].physical_seed
    node = _configuration(cfg, root, files, physical_seed)
    basis_seed = int(np.random.SeedSequence([seed, 19]).generate_state(1)[0])
    OmegaConf.update(node, 'path_following.nominal_probe_basis_seed', basis_seed, force_add=True)
    node.path_following.deployment_gait_frequency_hz = 1.5
    rows = []
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]), _session(node, files, root, 'cpu', None, physical_seed) as session:
            ctl = session.controller
            ctl.freeze_for_evaluation()
            probe = ctl.updater
            before = probe.before
            basis_digest = _digest(before)
            ctrl_dt = float(session.env.cfg.ctrl_dt)
            for case in cases:
                commands = np.asarray(case.commands, dtype=np.float32)
                while session.step_count < case.start_tick:
                    session.set_external_command(commands[:1])
                    session.step_once()
                    _load_check(session, 0.)
                if session.step_count != case.start_tick:
                    raise RuntimeError('nominal cases must be ordered nonoverlapping physical starts')
                d = probe.direction(case.direction_seed)
                replay = {}
                w, old, new = _physical_pair(session, commands, before, before + d, cfg,
                    after_env_actions=np.empty((H, 29), dtype=np.float32), action_replay=replay, forecast_seed=case.forecast_seed)
                if w.actor_version != 0 or not torch.equal(w.theta_exec, before):
                    raise RuntimeError('measured response did not start from the original source Planner')
                _, jacobian = probe._forecast_at(w, before, case.forecast_seed, jacobian=True)
                jd = (jacobian @ d.to(jacobian)).numpy()
                real = motion_difference(new, old)
                rows.append({'regime': case.regime, 'start_tick': case.start_tick, 'commands': commands.tolist(),
                    'physical_window_sha256': window_digest(w), 'direction_seed': case.direction_seed,
                    'direction_sha256': _digest(d), 'direction_norm': float(d.norm()), 'forecast_seed': case.forecast_seed,
                    'actual_before': old.tolist(), 'actual_after': new.tolist(), 'actual_response': real.tolist(),
                    'action_replay_before': replay['before'], 'action_replay_after': replay['after'],
                    'action_replay_before_error': motion_difference(replay['before'], old).tolist(),
                    'action_replay_after_error': motion_difference(replay['after'], new).tolist(),
                    'action_replay_response': _response_errors(replay['change'], real),
                    'Jd': _response_errors(jd, real)})
            if ctl.admitted_windows or ctl.updated_windows or ctl.backlog:
                raise RuntimeError('nominal evaluation must never admit learning windows')
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    errors = {key: np.sqrt(np.mean(np.square([r[key]['error'] for r in rows]), axis=0))
              for key in ('action_replay_response', 'Jd')}
    score = max(float((v / tol).max()) for v in errors.values())
    if not np.isfinite(score):
        raise ValueError('nonfinite nominal response score')
    return {'score': score, 'score_definition': 'max over methods and axes of response RMSE / axis tolerance',
            'rmse': {k: v.tolist() for k, v in errors.items()}, 'tolerances': tol.tolist(), 'units': ['m', 'm', 'rad'],
            'near_zero_threshold': _ZERO, 'split': split, 'seed': seed, 'physical_seed': physical_seed,
            'basis_seed': basis_seed, 'basis_sha256': basis_digest, 'payload_kg': 0., 'gait_hz': 1.5,
            'H': H, 'ctrl_dt': ctrl_dt, 'policy_checkpoint': files['policy']['path'], 'wm_checkpoint': files['wm']['path'],
            'source_sha256': probe.source_sha256, 'wm_sha256': probe.wm_sha256,
            'cases': rows}
