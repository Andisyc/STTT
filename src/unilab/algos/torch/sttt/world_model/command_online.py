"""Single-window, measured-command WM identification and versioned Planner LoRA."""
from __future__ import annotations

import copy
import math
import random
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.collection import CommandStart, CommandWindow
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout, _frozen_model, _motion_jacobian
from unilab.algos.torch.sttt.path_following.planner_lora import (
    adapter_parameters, inject_planner_lora, inject_wm_lora,
)
from unilab.algos.torch.sttt.path_following.planner_losses import (
    action_consistency_loss, identification_loss, rolling_command_action_loss,
)
from unilab.algos.torch.sttt.pose_data import TimedPelvisPose
from .anchored_online import AnchoredPlanner
from .checkpoint import LoadedWorldModel, canonical_contract
from .command_wm_ensemble import CommandWMEnsemble
from .kernel_coverage_pool import KernelCoveragePool
from .model import LatentWorldModel, WorldModelConfig
from .motion import motion_prefix, window_motion
from .recursive_update import RecursiveUpdate, build_parameter_layout
from .reference import categorical_probs, categorical_sample
from .types import LatentState


def _action_tick_comparison(wm_old, wm_new, sim_old, sim_new):
    """Rows are aligned control ticks; columns retain deployed ENV joint order."""
    sim_old, sim_new = (torch.as_tensor(x, device=wm_old.device, dtype=wm_old.dtype) for x in (sim_old, sim_new))
    if not (wm_old.ndim == 2 and wm_old.shape == wm_new.shape == sim_old.shape == sim_new.shape):
        raise ValueError('action comparisons require four matching [tick,joint] arrays')
    predicted, measured = wm_new - wm_old, sim_new - sim_old
    def rms(x):
        return x.square().mean(-1).sqrt()
    den = predicted.norm(dim=-1) * measured.norm(dim=-1)
    cosine = ((predicted * measured).sum(-1) / den).clamp(-1, 1)
    rows = zip(predicted.tolist(), measured.tolist(), rms(predicted).tolist(), rms(measured).tolist(),
               rms(predicted - measured).tolist(), cosine.tolist(), (den > 0).tolist(),
               rms(wm_old - sim_old).tolist(), rms(wm_new - sim_new).tolist(), strict=True)
    return [{'tick': i, 'wm_delta': p, 'sim_delta': m, 'wm_delta_rms': pr, 'sim_delta_rms': mr,
             'delta_error_rms': err, 'delta_cosine': cos if valid else None,
             'old_action_error_rms': old, 'new_action_error_rms': new}
            for i, (p, m, pr, mr, err, cos, valid, old, new) in enumerate(rows, 1)]


@torch.no_grad()
def _velocity_transmission(model, belief, measured, alternate, field, rng, tick_rng, original):
    """Keep the original branch fixed; intervene only on its 29 measured joint velocities."""
    swapped = measured.clone()
    swapped[:, field] = alternate[:, field]
    target = swapped[:, field] - measured[:, field]
    motion, flag = measured.new_zeros((1, 3)), measured.new_zeros((1, 1))
    embeddings = [model.encoder(frame, motion, flag, flag) for frame in (measured, swapped)]
    logits = [model.posterior_net(belief, x) for x in embeddings]
    probs = [categorical_probs(x, model.config.unimix) for x in logits]
    # Pair each row by using the very same uniform draws on both sides. Row zero
    # is the original diagnostic draw; only the posterior draw varies across rows.
    draws = 1024
    codes, velocities = [], []
    for x in logits:
        rng.set_state(tick_rng)
        state = categorical_sample(x.expand(draws, -1, -1), model.config.unimix, generator=rng)
        codes.append(state.argmax(-1))
        velocities.append(model.decode(LatentState(state, belief.expand(draws, -1)))[:, field])
    torch.testing.assert_close(codes[0][:1], original.state.argmax(-1))
    changes = (codes[1] != codes[0]).sum(-1)
    delta = velocities[1] - velocities[0]
    def rms(x):
        return x.square().mean().sqrt().item()
    return {'draws': draws, 'actual_velocity_delta_rms': rms(target),
            'encoder_delta_rms': rms(embeddings[1] - embeddings[0]),
            'posterior_mean_group_tv': (probs[1] - probs[0]).abs().sum(-1).mean().item() / 2,
            'draws_with_changed_code': int((changes > 0).sum()),
            'original_draw_changed_groups': int(changes[0]),
            'original_draw_decoded_delta_rms': rms(delta[:1]),
            'decoded_mean_delta_rms': rms(delta.mean(0)),
            'paired_velocity_delta_error_rms': rms(delta - target),
            'same_code_max_decode_diff': delta[changes == 0].abs().max().item() if (changes == 0).any() else None}


_ENSEMBLE_FIELDS = frozenset(('wm_ensemble_size', 'wm_prior_scale', 'wm_replay_capacity', 'wm_replay_draws'))
_SAMPLING_FIELDS = ('trajectory_sampling', 'd_optimal_epsilon', 'd_optimal_tau', 'old_reference_weight')
_KERNEL_FIELDS = ('wm_replay_mode', 'wm_replay_kernel_sigma')
_LEX_FIELDS = ('planner_solver_mode', 'lex_reference_scales', 'lex_step_limit', 'lex_slot_limit')


@dataclass(frozen=True)
class CommandOnlineConfig:
    lora_rank: int = 8
    lora_alpha: float = 16.
    wm_learning_rate: float = .0001
    max_grad_norm: float = 1.
    action_weight: float = 1.
    motion_xy_tolerance_m: float = .01
    motion_yaw_tolerance_rad: float = .02
    ridge: float = 1.
    max_step_norm: float = .1
    tile_size: int = 256
    axis_weights: tuple[float, float, float] = (1., 1., 1.)
    sigma2: float = 1.
    rollout_seed: int = 0
    algorithm: str = 'anchored'
    warmup_windows: int = 2
    planner_batch_windows: int = 4
    trajectory_capacity: int = 32
    velocity_scales: tuple[float, float, float] = (1., .4, .8)  # body vx, vy (m/s), yaw (rad/s)
    tracking_tolerances: tuple[float, float, float] = (.01, .01, .02)
    cg_iters: int = 15
    keep_weight: float = 1.
    step_ridge: float = .001
    reference_limit: float = .05
    max_backtracks: int = 8
    wm_ensemble_size: int = 1  # Single-WM v14 uses no random prior or replay.
    wm_prior_scale: float | None = None
    wm_split_motion: bool = False
    wm_replay_capacity: int = 64
    wm_replay_draws: int = 1
    wm_replay_mode: str = 'none'
    wm_replay_kernel_sigma: float = .25
    trajectory_sampling: str = 'uniform_distant'
    on_target_check_batch_sum: bool = False
    history_objective_mode: str = 'transport_replay'
    history_nullspace_weight: float = 1.
    d_optimal_epsilon: float = .02
    d_optimal_tau: float = 2.
    old_reference_weight: float | None = None
    wm_prefit_x_tolerance_m: float | None = None
    history_yaw_guard: bool = False
    forward_stall_guard: bool = False
    history_directional_yaw: bool = False
    planner_solver_mode: str = 'legacy'
    lex_reference_scales: tuple[float, ...] = ()
    lex_step_limit: float | None = None
    lex_slot_limit: float | None = None
    lex_recovery: str = 'none'

    @property
    def reference_weight(self):
        return self.keep_weight if self.old_reference_weight is None else self.old_reference_weight

    def __post_init__(self) -> None:
        if self.lex_recovery not in ('none', 'speed', 'speed_pitch') or (
                self.lex_recovery != 'none' and self.planner_solver_mode != 'lexicographic'):
            raise ValueError('recovery requires lexicographic Planner')
        if self.planner_solver_mode not in ('legacy', 'lexicographic'):
            raise ValueError('unknown Planner solver mode')
        if self.planner_solver_mode == 'lexicographic':
            if (self.algorithm != 'anchored' or self.planner_batch_windows != 4
                    or self.wm_ensemble_size != 1 or self.wm_replay_mode != 'kernel_dopt'
                    or tuple(self.axis_weights) != (1., 1., 1.) or self.history_yaw_guard
                    or self.forward_stall_guard or self.history_directional_yaw):
                raise ValueError('lexicographic planning requires four windows, three axes and no legacy guards')
            if (len(self.lex_reference_scales) != 66 or not all(
                    isinstance(x, (int, float)) and math.isfinite(x) and x > 0
                    for x in (*self.lex_reference_scales, self.lex_step_limit, self.lex_slot_limit))):
                raise ValueError('lexicographic planning needs 66 calibrated scales and positive step/slot limits')
        object.__setattr__(self, 'lex_reference_scales', tuple(self.lex_reference_scales))
        if self.history_objective_mode not in ('transport_replay', 'short_transport', 'nullspace_rls', 'anchors_only'):
            raise ValueError('unknown Planner history objective')
        if self.history_objective_mode == 'short_transport' and (
                self.algorithm != 'anchored' or self.trajectory_sampling not in ('kernel_dopt', 'mir_planner', 'kernel_farthest')
                or self.reference_weight != 0 or self.planner_batch_windows != 4):
            raise ValueError('short transport requires four anchored windows, kernel coverage and no reference anchors')
        if type(self.history_yaw_guard) is not bool or (self.history_yaw_guard and
                (self.history_objective_mode != 'short_transport' or self.keep_weight <= 0)):
            raise ValueError('history yaw guard requires weighted short-transport history')
        if type(self.forward_stall_guard) is not bool or (self.forward_stall_guard and
                (not self.history_yaw_guard or self.wm_ensemble_size != 1)):
            raise ValueError('forward stall guard requires single-model short transport with history yaw guard')
        if type(self.history_directional_yaw) is not bool or (self.history_directional_yaw and not self.forward_stall_guard):
            raise ValueError('directional history yaw requires the forward stall guard')
        if not math.isfinite(self.history_nullspace_weight) or self.history_nullspace_weight <= 0:
            raise ValueError('history_nullspace_weight must be positive and finite')
        if self.history_objective_mode == 'nullspace_rls' and (
                self.algorithm != 'anchored' or self.wm_ensemble_size != 1 or self.reference_weight != 0):
            raise ValueError('nullspace guard requires one anchored WM and no old-reference objective')
        if type(self.on_target_check_batch_sum) is not bool:
            raise ValueError('on_target_check_batch_sum must be boolean')
        if self.trajectory_sampling == 'mir_planner' and (
                self.history_objective_mode != 'short_transport' or self.wm_replay_mode != 'kernel_dopt'):
            raise ValueError('MIR screening requires short transport and single-WM kernel replay')
        if self.trajectory_sampling not in ('uniform_distant', 'd_optimal', 'kernel_dopt', 'mir_planner', 'kernel_farthest'):
            raise ValueError('unknown trajectory sampling mode')
        if not all(math.isfinite(v) and v > 0 for v in (self.d_optimal_epsilon, self.d_optimal_tau)):
            raise ValueError('D-optimal epsilon and tau must be finite and positive')
        if self.old_reference_weight is not None and not (math.isfinite(self.old_reference_weight) and self.old_reference_weight >= 0):
            raise ValueError('old_reference_weight must be finite and nonnegative')
        for name in ('wm_ensemble_size', 'wm_replay_capacity', 'wm_replay_draws'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"invalid {name}")
        if self.wm_prior_scale is not None and (type(self.wm_prior_scale) not in (float, int)
                or not math.isfinite(self.wm_prior_scale) or self.wm_prior_scale <= 0):
            raise ValueError("wm_prior_scale must be finite and positive")
        if self.wm_ensemble_size > 1 and self.algorithm != 'anchored':
            raise ValueError("multiple WM members require anchored planning")
        if self.wm_replay_mode not in ('none', 'kernel_dopt'):
            raise ValueError('unknown WM replay mode')
        if self.wm_replay_mode == 'kernel_dopt' and (
                self.wm_ensemble_size != 1 or self.algorithm != 'anchored' or self.wm_replay_draws != 2
                or not math.isfinite(self.wm_replay_kernel_sigma) or self.wm_replay_kernel_sigma <= 0):
            raise ValueError('kernel replay requires one anchored WM, two draws and positive kernel width')
        if self.wm_ensemble_size == 1:
            # These settings are inactive in v14 and are not part of its v7 checkpoint contract.
            object.__setattr__(self, 'wm_prior_scale', None)
            if self.wm_replay_mode == 'none':
                object.__setattr__(self, 'wm_replay_capacity', CommandOnlineConfig.wm_replay_capacity)
                object.__setattr__(self, 'wm_replay_draws', CommandOnlineConfig.wm_replay_draws)
                object.__setattr__(self, 'wm_replay_kernel_sigma', CommandOnlineConfig.wm_replay_kernel_sigma)
        if type(self.planner_batch_windows) is not int or self.planner_batch_windows < 1:
            raise ValueError("planner_batch_windows must be a positive integer")
        for value in (self.lora_rank, self.tile_size):
            if type(value) is not int or value <= 0:
                raise ValueError("command LoRA rank and covariance tile size must be positive integers")
        if type(self.rollout_seed) is not int or not 0 <= self.rollout_seed < 2**63:
            raise ValueError("command rollout seed must be a nonnegative int64")
        if not isinstance(self.axis_weights, (tuple, list)) or len(self.axis_weights) != 3:
            raise ValueError("command objective requires three axis weights")
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in self.axis_weights)
                or not any(self.axis_weights) or self.algorithm == 'recursive_v5' and not all(self.axis_weights)):
            raise ValueError("invalid command objective axis weights")
        if self.wm_prefit_x_tolerance_m is not None and (self.algorithm != 'anchored'
                or not math.isfinite(self.wm_prefit_x_tolerance_m) or self.wm_prefit_x_tolerance_m <= 0):
            raise ValueError("WM prefit gate requires anchored planning and a positive finite tolerance")
        for value in (self.lora_alpha, self.wm_learning_rate, self.max_grad_norm, self.action_weight,
                      self.motion_xy_tolerance_m, self.motion_yaw_tolerance_rad, self.ridge,
                      self.max_step_norm, self.sigma2):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("command scales, learning rates and objective weights must be finite and positive")
        object.__setattr__(self, "axis_weights", tuple(self.axis_weights))
        if self.algorithm not in {'anchored', 'recursive_v5'}:
            raise ValueError("unknown command Planner algorithm")
        for n in ('warmup_windows', 'trajectory_capacity', 'cg_iters', 'max_backtracks'):
            v = getattr(self, n)
            if type(v) != int or v < (1 if n in ('trajectory_capacity', 'cg_iters') else 0):
                raise ValueError(f"invalid {n}")
        for n in ('velocity_scales', 'tracking_tolerances'):
            v = getattr(self, n)
            if (not isinstance(v, (list, tuple)) or len(v) != 3
                    or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in v)):
                raise ValueError(f"invalid {n}")
            object.__setattr__(self, n, tuple(v))
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.keep_weight, self.step_ridge, self.reference_limit)):
            raise ValueError("invalid anchored Planner update settings")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> CommandOnlineConfig:
        return cls(**values)

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, Any], *, frozen: bool) -> CommandOnlineConfig:
        """Decode the exact saved config schema, never reinterpret bucket history as trajectories."""
        version, values = payload['schema_version'], payload.get('config')
        if not isinstance(values, dict):
            raise ValueError("incomplete command checkpoint config")
        keys = {f.name for f in fields(cls)}
        if version < 18:
            keys.discard('lex_recovery')
        if version < 17:
            keys.difference_update(_LEX_FIELDS)
        if version < 16:
            keys.remove('history_directional_yaw')
        if version < 15:
            keys.remove('forward_stall_guard')
        if version < 14:
            keys.remove('history_yaw_guard')
        if version < 13:
            keys.remove('wm_prefit_x_tolerance_m')
        if version < 12:
            keys.difference_update(('history_objective_mode', 'history_nullspace_weight'))
        if version < 11:
            keys.remove('on_target_check_batch_sum')
        if version < 10:
            keys.difference_update(_KERNEL_FIELDS)
        if version < 9:
            keys.difference_update(_SAMPLING_FIELDS)
        if version < 8:
            keys -= _ENSEMBLE_FIELDS
        if version in (1, 2):
            keys = {'lora_rank', 'lora_alpha', 'wm_learning_rate', 'max_grad_norm', 'action_weight',
                    'motion_xy_tolerance_m', 'motion_yaw_tolerance_rad', 'ridge', 'max_step_norm',
                    'tile_size', 'axis_weights', 'sigma2', 'rollout_seed'}
            if set(values) != keys:
                raise ValueError("incomplete legacy command configuration")
            return cls(**values, algorithm='recursive_v5')
        if version in (3, 4, 5, 6):
            retired = {'anchor_limit'}
            if version < 6:
                retired.update(('bucket_capacity', 'bucket_dead', 'bucket_fast'))
                keys.difference_update(('trajectory_capacity', 'velocity_scales'))
            if version == 5:
                retired.update(('slow_yaw_rate', 'slow_yaw_min_angle', 'slow_yaw_relative_tolerance'))
            if version == 3:
                keys.remove('planner_batch_windows')
            if set(values) != keys | retired:
                raise ValueError("incomplete legacy command configuration")
            if values['algorithm'] == 'anchored' and not frozen:
                raise ValueError("legacy anchored checkpoints are frozen playback only; start a new calibration")
            settings = {key: values[key] for key in keys}
            if version == 3:
                settings['planner_batch_windows'] = 1
            return cls.from_mapping(settings)
        if version not in range(7, 19) or set(values) != keys:
            raise ValueError("incomplete command checkpoint config")
        if version == 8 and values['wm_ensemble_size'] == 1:
            raise ValueError("v8 requires an ensemble command configuration")
        if version == 10 and values['wm_replay_mode'] != 'kernel_dopt':
            raise ValueError('v10 requires kernel WM replay')
        if version == 17 and values['planner_solver_mode'] != 'lexicographic':
            raise ValueError('v17 requires lexicographic planning')
        return cls.from_mapping(values)


@dataclass(frozen=True)
class CommandUpdateResult:
    wm_loss: float
    body_loss: float
    motion_loss: float
    action_loss: float
    elapsed_s: float
    diagnostics: dict[str, Any]
    planner_step: torch.Tensor  # Signed applied d, kept off the bounded control trace.


def _sha256(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError("command learner requires the SHA-256 identities of the WM and calibrated Tracker")
    return value


def checkpoint_gait_frequency(payload: Mapping[str, Any]) -> float:
    if not isinstance(payload, Mapping) or payload.get('format') != 'sttt_command_wm_lora':
        raise ValueError("expected a command Planner/WM checkpoint")
    version = payload.get('schema_version')
    if type(version) is not int:
        raise ValueError("unsupported command Planner/WM checkpoint version")
    if version == 1:  # Original runs always used the source clock.
        hz = payload['contract']['source']['source_profile']['gait_frequency']
    elif version in range(2, 18):
        hz = payload.get('deployment_gait_frequency_hz')
    else:
        raise ValueError("unsupported command Planner/WM checkpoint version")
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("invalid checkpoint deployment gait frequency")
    return float(hz)


class CommandLoRAUpdater:
    """A single worker owns adaptation. Only publish() touches execution weights.

    The controller calls publish/save/held-out prediction only with the worker
    quiescent. Windows keep a reference to the immutable vector of their live
    publication, not a pointer into any module or mutable solver storage.
    """

    def __init__(self, loaded: LoadedWorldModel, rollout: PlannerTrackerRollout, config: CommandOnlineConfig,
                 *, tracker_sha256: str, wm_sha256: str) -> None:
        if rollout.model is not loaded.model:
            raise ValueError("command learner and rollout must share the same physical WM")
        if (rollout.dtype not in (torch.float32, torch.float64) or loaded.model.action_scale.dtype != rollout.dtype
                or loaded.model.action_scale.device != rollout.device):
            raise ValueError("command identification requires colocated WM and policy with matching FP32/FP64 weights")
        if config.wm_ensemble_size > 1 and config.wm_prior_scale is None:
            raise ValueError("a nominally calibrated wm_prior_scale is required before creating the command learner")
        self.tracker_sha256, self.wm_sha256 = _sha256(tracker_sha256), _sha256(wm_sha256)
        self.contract, self.config = canonical_contract(loaded.contract), config
        self.window_steps = int(self.contract['data']['window_steps'])
        self.ctrl_dt = self.contract['data']['ctrl_dt']
        self.model, self.rollout, self.live_policy = loaded.model, rollout, rollout.policy
        self.model.configure_observation_loss(self.contract['source']['preprocessing'])
        # Inject once, then clone: zero B does not make two independent random A's the same execution version.
        self.planner_targets = inject_planner_lora(self.live_policy, rank=config.lora_rank, alpha=config.lora_alpha)
        self.policy = rollout.policy = copy.deepcopy(self.live_policy)
        self.live_policy.eval().requires_grad_(False)
        self.wm_ensemble = None
        self.member_rollouts = (rollout,)
        self.wm_pool = None
        if config.wm_replay_mode == 'kernel_dopt':
            self.wm_pool = KernelCoveragePool(config.wm_replay_capacity, config.wm_replay_kernel_sigma)
            self.wm_replay_rng = random.Random(config.rollout_seed)
        if config.wm_ensemble_size == 1:
            self.wm_targets = inject_wm_lora(self.model, rank=config.lora_rank, alpha=config.lora_alpha)
            self.inference_model = copy.deepcopy(self.model).eval().requires_grad_(False)
        else:
            self._base_model = self.model
            self.wm_ensemble = CommandWMEnsemble(self._base_model, members=config.wm_ensemble_size,
                rank=config.lora_rank, alpha=config.lora_alpha, learning_rate=config.wm_learning_rate,
                max_grad_norm=config.max_grad_norm, replay_capacity=config.wm_replay_capacity,
                replay_draws=config.wm_replay_draws, seed=config.rollout_seed, prior_scale=config.wm_prior_scale)
            self.wm_targets = self.wm_ensemble.targets
            self.member_rollouts += tuple(copy.copy(rollout) for _ in self.wm_ensemble.models[1:])
            for member, model in zip(self.member_rollouts, self.wm_ensemble.models, strict=True):
                member.model = model  # Share the learner policy, Tracker, and deployment affine map.
            self.model = rollout.model
            self.inference_model = self.wm_ensemble.inference_copy()
        self._actor = adapter_parameters(self.policy)
        self._live_actor = adapter_parameters(self.live_policy)
        self._wm = adapter_parameters(self.model)
        self._live_wm = adapter_parameters(self.inference_model)
        self.layout = build_parameter_layout(self._actor)
        self._ordered_actor = tuple(self._actor[name] for name in self.layout.names)
        theta = self.layout.flatten(self._actor)
        if config.algorithm == 'anchored':
            self.solver = AnchoredPlanner(self.layout, theta, config, rollout, member_rollouts=self.member_rollouts)
        else:
            self.solver = RecursiveUpdate(self.layout, theta, ridge=config.ridge,
                max_step_norm=config.max_step_norm, tile_size=config.tile_size, weights=config.axis_weights,
                sigma_sq=config.sigma2)
        if rollout.dtype == torch.float64:
            # theta is defined in FP32, even when the network computes in FP64.
            self.layout.copy_to_(self._live_actor, self.solver.theta)
            self.layout.copy_to_(self._actor, self.solver.theta)
        self._axis_weights = self.solver.theta.new_tensor(config.axis_weights)
        if self.wm_ensemble is None:
            self.model_optimizer = torch.optim.AdamW([
                {'params': [p for name, p in self._wm.items() if name.startswith('prior_net.')],
                 'lr': config.wm_learning_rate},
                {'params': [p for name, p in self._wm.items() if name.startswith('motion_head.')],
                 'lr': .1 * config.wm_learning_rate},
            ], betas=(.9, .99), weight_decay=0.)
        self.wm_updates = 0
        self._frozen = False
        self._legacy_playback = False
        self._completed_wm_updates = self._published_wm_updates = 0
        self._last_window: tuple[int, int] | None = None
        self._snapshot = (0, self.solver.theta.detach().clone())

    @property
    def published_version(self) -> int:
        return self._snapshot[0]

    def actor_snapshot(self) -> tuple[int, torch.Tensor]:
        return self._snapshot

    def update_counters(self) -> dict[str, int]:
        return {'wm_updates': self.wm_updates, 'planner_updates': self.solver.version}

    def _require_pair(self) -> None:
        if self.wm_ensemble is not None:
            self.wm_ensemble.require_complete()
        if self.wm_updates != self._completed_wm_updates:
            raise RuntimeError("incomplete command window after WM update; restore a completed checkpoint")

    def _clock(self) -> float:
        if self.rollout.device.type == 'cuda':
            torch.cuda.synchronize(self.rollout.device)
        return time.perf_counter()

    def _generator(self, seed: int) -> torch.Generator:
        return torch.Generator(device=self.rollout.device).manual_seed(seed)

    @staticmethod
    def _history(window: CommandWindow):
        s = window.start
        return (s.observation_history, s.action_history, s.history_valid_mask), {
            'ego_motion': s.ego_motion, 'ego_valid': s.ego_valid, 'ego_age_s': s.ego_age_s}

    def _wm_loss(self, rollout, history, batch, generator):
        start = rollout.encode_command_start(**history, command=batch['commands'][:, 0], generator=generator)
        losses = identification_loss(rollout.model, start.latent, batch,
            xy_tolerance_m=self.config.motion_xy_tolerance_m, yaw_tolerance_rad=self.config.motion_yaw_tolerance_rad,
            generator=generator, supervise_step_motion=self.config.algorithm == 'anchored' or self.config.wm_split_motion,
            detach_motion_latent=self.config.wm_split_motion)
        # Freeze policy weights but differentiate its response to the decoded body history.
        action = (rolling_command_action_loss(rollout, start, batch, losses)
                  if self.config.algorithm == 'anchored'
                  else action_consistency_loss(rollout, start, batch, losses, recorded_clock=True))
        identification = (losses['body_loss'] + losses['step_motion_loss'] + .1 * losses['motion_loss']
                          if self.config.wm_split_motion else losses['loss'])
        loss = identification + self.config.action_weight * action['action_loss']
        return loss, {'wm_loss': float(loss.detach()), 'body_loss': float(losses['body_loss'].detach()),
                      'wm_prefit_real_actions_delta': losses['motion_prediction'][0, 0].detach().tolist(),
                      'step_motion_loss': float(losses.get('step_motion_loss', 0.)),
                      'motion_loss': float(losses['motion_loss'].detach()),
                      'action_loss': float(action['action_loss'].detach()), 'action_count': int(action['action_count'])}

    def _fit_wm(self, window: CommandWindow, batch: dict[str, torch.Tensor], seed: int) -> dict[str, Any]:
        args, kwargs = self._history(window)
        history = dict(zip(('observation_history', 'action_history', 'history_valid_mask'), args, strict=True), **kwargs)
        if self.wm_ensemble is not None or self.wm_pool is not None:
            # Only measured supervision and its execution policy belong to WM replay; no Planner targets or clips.
            sample = {'history': {k: v.detach().cpu() for k, v in history.items()},
                      'batch': {k: v.detach().cpu() for k, v in batch.items()},
                      'theta_exec': window.theta_exec.detach().cpu(), 'actor_version': window.actor_version}
            installed_version = window.actor_version  # update_window already installed the current window's actor.

            def identify(index, row, generator):
                nonlocal installed_version
                rollout = self.member_rollouts[index]
                if installed_version != row['actor_version']:
                    self.layout.copy_to_(self._actor, row['theta_exec'].to(self.solver.theta))
                    installed_version = row['actor_version']
                return self._wm_loss(rollout, {k: v.to(rollout.device) for k, v in row['history'].items()},
                                     {k: v.to(rollout.device) for k, v in row['batch'].items()}, generator)

            # Each backward finishes before the next callback installs its historical execution actor.
            if self.wm_pool is not None:
                sample['window_key'] = (window.sequence_id, window.window_id)
                cmd = batch['commands'][0, :, :3].mean(0)
                u = cmd / cmd.new_tensor(self.config.velocity_scales)
                prior = self.wm_pool.sample_mixed(u, self.wm_replay_rng)
                weights = [1.] if not prior else [.5] + [.5 / len(prior)] * len(prior)
                mixed = 0.
                try:
                    for i, (row, weight) in enumerate(zip([sample, *prior], weights, strict=True)):
                        rng = self._generator(seed if i == 0 else self.wm_replay_rng.getrandbits(63))
                        loss, stats = identify(0, row, rng)
                        if not bool(loss.isfinite()):
                            raise ValueError('nonfinite kernel WM identification loss')
                        (weight * loss).backward()
                        mixed += weight * stats['wm_loss']
                        if i == 0:
                            result = stats
                    if any(p.grad is None for p in self._wm.values()):
                        raise RuntimeError('missing gradient for a command WM adapter')
                    norm = torch.nn.utils.clip_grad_norm_(self._wm.values(), self.config.max_grad_norm,
                                                          error_if_nonfinite=True)
                    self.model_optimizer.step()
                    self.wm_updates += 1
                finally:
                    self.model_optimizer.zero_grad(set_to_none=True)
                    if installed_version != window.actor_version:
                        self.layout.copy_to_(self._actor, window.theta_exec)
                self.wm_pool.consider(u, sample)
                return {**result, 'wm_grad_norm': float(norm), 'wm_mixed_loss': mixed,
                        'wm_replay_keys': [r['window_key'] for r in prior], 'wm_replay_weights': weights,
                        'wm_pool_size': len(self.wm_pool)}
            rows = self.wm_ensemble.fit(sample, identify)
            self.wm_updates = self.wm_ensemble.seen
            if installed_version != window.actor_version:
                self.layout.copy_to_(self._actor, window.theta_exec)
            count = len(rows)
            result = {k: sum(row[k] for row in rows) / count for k in
                      ('wm_loss', 'body_loss', 'motion_loss', 'step_motion_loss', 'action_loss', 'wm_grad_norm')}
            result.update(action_count=rows[0]['action_count'], wm_ensemble_size=count,
                          wm_prefit_real_actions_delta=[sum(axis) / count for axis in zip(
                              *(row['wm_prefit_real_actions_delta'] for row in rows), strict=True)])
            return result

        loss, metrics = self._wm_loss(self.rollout, history, batch, self._generator(seed))
        try:
            if not bool(loss.isfinite()):
                raise ValueError("nonfinite command identification loss")
            loss.backward()
            if any(p.grad is None for p in self._wm.values()):
                raise RuntimeError("missing gradient for a command WM adapter")
            norm = torch.nn.utils.clip_grad_norm_(self._wm.values(), self.config.max_grad_norm, error_if_nonfinite=True)
            self.model_optimizer.step()
            self.wm_updates += 1
        finally:
            self.model_optimizer.zero_grad(set_to_none=True)
        return {**metrics, 'wm_grad_norm': float(norm)}

    def _prediction(self, window, commands, seed, *, jacobian, source_phases, prior_seed=None):
        args, kwargs = self._history(window)
        if source_phases is not None:
            kwargs['source_phases'] = source_phases
        if prior_seed is not None:
            kwargs['prior_generator'] = self._generator(prior_seed)
        generator = self._generator(seed)
        if jacobian:
            return self.rollout.linearize_command_window(*args, commands, **kwargs, generator=generator,
                                                          parameters=self._ordered_actor)
        with torch.no_grad():
            result = self.rollout.run_command_window(*args, commands, **kwargs, generator=generator)
            return result.window_displacement[0], result.actions[0]

    @torch.inference_mode(False)
    @torch.enable_grad()
    def _forecast_at(self, window, theta, seed, *, jacobian, prior_seed=None):
        self._require_pair()
        commands = torch.as_tensor(window.sequence['commands'], device=self.rollout.device, dtype=self.rollout.dtype)[None]
        phases = None if self.rollout.spec.family != 'legacy' else torch.as_tensor(
            window.sequence['observations'][:-1, 64:66], device=commands.device, dtype=commands.dtype)[None]
        self.layout.copy_to_(self._actor, theta)
        try:
            return self._prediction(window, commands, seed, jacobian=jacobian, source_phases=phases, prior_seed=prior_seed)
        finally:
            self.layout.copy_to_(self._actor, self.solver.theta)

    def predict_heldout(self, window: CommandWindow, theta: torch.Tensor, *, direction: torch.Tensor | None = None,
                        seed: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Paired held-out forecasts with fixed WM/Tracker, without changing published or solver state."""
        motion, jacobian = self._forecast_at(window, theta, seed, jacobian=direction is not None)
        return motion, None if direction is None else jacobian @ direction.to(jacobian)

    @torch.no_grad()
    def _second_action_group_swaps(self, window, theta, frame, seed, expected_actions, *, velocity_from=None):
        """Compare second-tick observations with policy history and phase fixed."""
        rollout = self.rollout
        histories, ego = self._history(window)
        commands = torch.as_tensor(window.sequence['commands'][:2], device=rollout.device, dtype=rollout.dtype)
        phase = None if rollout.spec.family != 'legacy' else commands.new_tensor(
            window.sequence['observations'][1:2, 64:66])
        groups = (rollout.preprocessing['observation_layout'] if phase is not None else
                  (('gyro', 3), ('dof_pos', 29), ('dof_vel', 29), ('gravity', 3)))
        measured = commands.new_tensor(frame[None])
        rng = self._generator(seed)
        start = rollout.encode_command_start(*histories, commands[:1], **ego, generator=rng)
        self.layout.copy_to_(self._actor, theta)
        try:
            with _frozen_model(self.model), _frozen_model(self.policy.idm):
                tick_rng = rng.get_state()
                source, env, _, latent = rollout._imagine_step(start.latent, *histories, commands[:1], generator=rng)
                torch.testing.assert_close(env[0], expected_actions[0], atol=1e-6, rtol=1e-5)
                # Condition on this MuJoCo branch's body frame only (no extra odometry).
                # Use the same transition, recurrent belief and categorical draw as the prior.
                rng.set_state(tick_rng)
                posterior, _, _ = self.model.posterior(start.latent, env, measured, generator=rng)
                torch.testing.assert_close(posterior.belief, latent.belief)
                obs, actions, valid = rollout.advance_history(*histories, self.model.decode(latent),
                                                             source, commands[:1], next_source_phase=phase)
                def query():
                    return rollout.policy_step(obs, actions, valid, commands[1:2])[1]
                torch.testing.assert_close(query()[0], expected_actions[1], atol=1e-6, rtol=1e-5)
                latest = obs[:, -1]
                predicted = latest.clone()
                posterior_body = self.model.decode(posterior)
                latest[:, :64] = posterior_body[:, :64]
                posterior_action = query()
                latest.copy_(predicted)
                velocities = {}
                transmission = None
                swaps = {}
                offset = 0
                for name, width in groups:
                    field = slice(offset, offset + width)
                    offset += width
                    if name == 'dof_vel':
                        velocities = {'mujoco': measured[0, field], 'prior': predicted[0, field],
                                      'posterior': posterior_body[0, field]}
                        if velocity_from is not None:
                            transmission = _velocity_transmission(self.model, posterior.belief, measured,
                                measured.new_tensor(velocity_from[None]), field, rng, tick_rng, posterior)
                    if name != 'gait_phase':
                        latest[:, field] = measured[:, field]
                        swaps[name] = query()
                        latest[:, field] = predicted[:, field]
                latest[:, :64] = measured[:, :64]  # Legacy phase is external; official body is exactly 64D.
                swaps['all'] = query()
                return swaps, posterior_action, velocities, transmission
        finally:
            self.layout.copy_to_(self._actor, self.solver.theta)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def probe_matched_step(self, window: CommandWindow, theta_before: torch.Tensor,
                           theta_after: torch.Tensor, *, seed: int) -> dict[str, Any]:
        """Compare the anchored and freely imagined tangents of the same physical intervention."""
        self._require_pair()
        if not torch.equal(theta_before, window.theta_exec):
            raise ValueError("matched probe must start at the Planner that executed the recorded window")
        rollout = self.rollout
        args, kwargs = self._history(window)
        commands = torch.as_tensor(window.sequence['commands'], device=rollout.device, dtype=rollout.dtype)[None]
        if rollout.spec.family == 'legacy':
            kwargs['source_phases'] = commands.new_tensor(window.sequence['observations'][:-1, 64:66])[None]
        if not window.segments:
            raise ValueError("matched probe requires measured tracking segments")
        begin, end = torch.tensor(window.segments, device=rollout.device).T
        direction = (theta_after - theta_before).detach()

        def free_motion():
            body = rollout.run_command_window(*args, commands, **kwargs, generator=self._generator(seed)).body_delta
            return window_motion(body, begin[None], end[None])[0]

        try:
            self.layout.copy_to_(self._actor, theta_before)
            with _frozen_model(self.model), _frozen_model(self.policy.idm):
                anchored, jac = rollout.linearize_anchored_windows(
                    (window,), parameters=self._ordered_actor, generator=self._generator(seed))
                anchored = anchored.reshape(-1, 3)
                anchored_jd = (jac @ direction.to(jac)).reshape_as(anchored)
                del jac
                before, jac = _motion_jacobian(free_motion().flatten(), self._ordered_actor)
                before = before.reshape_as(anchored)
                free_jd = (jac @ direction.to(jac)).reshape_as(before)
                del jac
                self.layout.copy_to_(self._actor, theta_after)
                with torch.no_grad():
                    after = free_motion()
        finally:
            self.layout.copy_to_(self._actor, self.solver.theta)

        def compose(parts):
            # Compose in SE(2), including the derivative of each subsequent segment's heading.
            x, y, yaw = motion_prefix(parts)[-1].unbind()
            return torch.stack((x, y, torch.atan2(yaw.sin(), yaw.cos())))

        def row(anchored_jd, free_jd, before, after):
            return {'anchored_Jd': anchored_jd.tolist(), 'free_Jd': free_jd.tolist(),
                    'free_wm_before': before.tolist(), 'free_wm_after': after.tolist()}

        segments = [row(*values) for values in zip(anchored_jd, free_jd, before, after, strict=True)]
        if len(segments) == 1:
            full = segments[0]
        else:
            _, anchored_full = torch.func.jvp(compose, (anchored,), (anchored_jd,))
            old_full, free_full = torch.func.jvp(compose, (before,), (free_jd,))
            full = row(anchored_full, free_full, old_full, compose(after))
        return {**full, 'segments': segments}

    def probe_committed_step(self, window, diagnostics, after_env_actions, second_frames):
        """Compare the same physical and imagined policy change at every ENV action tick."""
        version, after = self.actor_snapshot()
        if version != diagnostics['new_version'] or version != window.actor_version + 1:
            raise ValueError('probe requires the just-committed synchronous window')
        before, seed = window.theta_exec, diagnostics['seed']
        linear_origin, j = self._forecast_at(window, before, seed, jacobian=True)
        old, wm_old = self._forecast_at(window, before, seed, jacobian=False)
        new, wm_new = self._forecast_at(window, after, seed, jacobian=False)
        ticks = _action_tick_comparison(wm_old, wm_new, window.sequence['actions'], after_env_actions)
        group_scores = {}
        decoder_pair = None
        transmission = None
        if second_frames is not None:
            old_swaps, post_old, vel_old, transmission = self._second_action_group_swaps(
                window, before, second_frames[0], seed, wm_old, velocity_from=second_frames[1])
            new_swaps, post_new, vel_new, _ = self._second_action_group_swaps(window, after, second_frames[1], seed, wm_new)
            post_score, = _action_tick_comparison(post_old, post_new, window.sequence['actions'][1:2],
                                                   after_env_actions[1:2])
            delta = {k: vel_new[k] - vel_old[k] for k in vel_old}
            truth = delta['mujoco']
            def rms(x):
                return x.square().mean().sqrt().item()
            delta_report = {'new_minus_old': {k: v.tolist() for k, v in delta.items()},
                            'mujoco_rms': rms(truth)}
            for k in ('prior', 'posterior'):
                v = delta[k]
                norm = v.norm() * truth.norm()
                delta_report[k] = {'rms': rms(v), 'error_rms': rms(v - truth),
                                   'cosine': (v.dot(truth) / norm).item() if norm > 0 else None}
            reconstruction = {branch: {k: rms(vel[k] - vel['mujoco']) for k in ('prior', 'posterior')}
                              for branch, vel in (('old', vel_old), ('new', vel_new))}
            decoder_pair = {'tick': 2, 'seed': seed, 'dof_vel_rmse_observation_units': reconstruction,
                            'dof_vel_delta_observation_units': delta_report,
                            'env_action': {'prior': ticks[1], 'posterior': {**post_score, 'tick': 2}}}
            for group, old_action in old_swaps.items():
                score, = _action_tick_comparison(old_action, new_swaps[group], window.sequence['actions'][1:2],
                                                 after_env_actions[1:2])
                group_scores[group] = {**score, 'tick': 2}
        swap = group_scores.pop('all', None)
        j = j.to(self.solver.theta)
        torch.testing.assert_close(old, linear_origin, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(linear_origin, linear_origin.new_tensor(diagnostics['prediction_exec']),
                                   atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(j @ (after - before), j.new_tensor(diagnostics['Jd']), atol=1e-7, rtol=1e-5)
        trial, norm, variance = self.solver.trial_from_prior(j, j.new_tensor(diagnostics['rebased_error']))
        change = new - old
        change[2] = wrap_to_pi(change[2])
        return {'wm_forward_before': old.tolist(), 'wm_forward_after': new.tolist(),
                'env_action_ticks': ticks, 'second_tick_measured_body': swap,
                'second_tick_measured_groups': group_scores,
                'second_tick_decoder_pair': decoder_pair,
                'second_tick_velocity_transmission': transmission,
                'wm_forward_change': change.tolist(), 'initial_P_Jd': trial.tolist(),
                'step_norm': diagnostics['step_norm'], 'initial_P_step_norm': norm,
                'sigma_sq': diagnostics['sigma_sq'], 'initial_P_sigma_sq': variance}

    @torch.no_grad()
    def probe_executed_actions(self, window, after_actions, seed):
        """Replay both ENV action sequences with one posterior and common prior draws."""
        self._require_pair()
        if self.published_version != window.actor_version + 1:
            raise ValueError('action replay requires the just-calibrated WM')
        old, new = (torch.as_tensor(a, device=self.rollout.device, dtype=self.rollout.dtype)
                    for a in (window.sequence['actions'], after_actions))
        if old.shape != new.shape or old.shape != (self.window_steps, self.rollout.spec.action_dim):
            raise ValueError('expected two complete windows of executed ENV actions')
        args, kwargs = self._history(window)
        rng = self._generator(seed)
        start = self.rollout.encode_command_start(*args, window.start.command, **kwargs, generator=rng)
        draws = rng.get_state()
        endpoints = []
        with _frozen_model(self.model):
            for actions in (old, new):
                latent = start.latent
                rng.set_state(draws)
                motions = []
                for action in actions[:, None, :].unbind():
                    motions.append(self.model.motion(latent, action))
                    latent, _ = self.model.prior(latent, action, generator=rng)
                endpoints.append(motion_prefix(torch.stack(motions, 1))[0, -1])
        change = endpoints[1] - endpoints[0]
        change[2] = wrap_to_pi(change[2])
        return {'wm_executed_actions_before': endpoints[0].tolist(), 'wm_executed_actions_after': endpoints[1].tolist(),
                'wm_executed_actions_change': change.tolist(), 'executed_action_delta_rms': (new-old).square().mean().sqrt().item()}

    def _identification_batch(self, window):
        batch = {name: torch.as_tensor(window.sequence[name], device=self.rollout.device,
                                       dtype=self.rollout.dtype)[None]
                 for name in ('observations', 'actions', 'source_actions', 'commands', 'window_delta')}
        batch.update({name: torch.as_tensor(window.sequence[name], device=self.rollout.device)[None]
                      for name in ('terminal', 'is_first', 'window_valid', 'window_start', 'window_end')})
        if self.config.algorithm == 'anchored':
            for name in ('path_delta', 'motion_valid'):
                batch[name] = torch.as_tensor(window.sequence[name], device=self.rollout.device)[None]
        return batch

    @torch.enable_grad()
    def fit_factual_window(self, window: CommandWindow, *, seed: int):
        """Fit the actual state/action/motion labels without admitting a Planner sample."""
        if self._frozen or torch.is_inference_mode_enabled():
            raise RuntimeError("factual identification requires a trainable learner")
        self._require_pair()
        key = (window.sequence_id, window.window_id)
        if self._last_window is not None and key <= self._last_window:
            raise ValueError("factual windows must arrive once in collection order")
        batch = self._identification_batch(window)
        if (batch['actions'].shape[1] != self.window_steps or bool(batch['terminal'].any())
                or not bool(batch['window_valid'].all()) or not torch.equal(
                    batch['window_delta'][0, 0], torch.as_tensor(window.measured_delta, device=self.rollout.device))):
            raise ValueError("factual identification requires a complete measured window")
        self.layout.copy_to_(self._actor, window.theta_exec)
        try:
            result = self._fit_wm(window, batch, seed)
            self._completed_wm_updates = self.wm_updates
            self._last_window = key
            return result
        finally:
            self.layout.copy_to_(self._actor, self.solver.theta)

    @torch.enable_grad()
    def update_window(self, window: CommandWindow) -> CommandUpdateResult:
        if self._frozen:
            raise RuntimeError("restored checkpoint is for frozen playback only")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("command learner must run outside inference_mode")
        self._require_pair()
        key = (window.sequence_id, window.window_id)
        if self._last_window is not None and key <= self._last_window:
            raise ValueError("command windows must be new and in collection order")
        version = self.solver.version
        if not 0 <= window.actor_version <= self.published_version:
            raise ValueError("command window references an unpublished actor")
        if window.actor_version == self.published_version and not torch.equal(window.theta_exec, self._snapshot[1]):
            raise ValueError("command window actor does not match its published version")
        start_s = self._clock()
        cuda = self.rollout.device.type == 'cuda'
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.rollout.device)
        # The collector already validated its one physical sequence. Borrow only
        # the columns consumed by identification; no replay assembly or padded batch.
        batch = self._identification_batch(window)
        if (batch['actions'].shape[1] != self.window_steps or batch['window_start'].shape != (1, 1)
                or int(batch['window_start'][0, 0]) != 0 or int(batch['window_end'][0, 0]) != self.window_steps
                or not bool(batch['window_valid'].all()) or bool(batch['terminal'].any())):
            raise ValueError("command identification requires exactly one complete, measured window")
        commands = batch['commands']
        phases = batch['observations'][:, :-1, 64:66] if self.rollout.spec.family == 'legacy' else None
        if not torch.equal(commands[:, 0], window.start.command) or not torch.equal(
                batch['observations'][:, 0], window.start.observation_history[:, -1]):
            raise ValueError("command window starts with different raw observations or commands")
        executed = window.theta_exec
        measured = torch.as_tensor(window.measured_delta, device=self.rollout.device, dtype=self.solver.theta.dtype)
        target = torch.as_tensor(window.command_delta, device=self.rollout.device, dtype=self.solver.theta.dtype)
        if (measured.shape != (3,) or target.shape != (3,) or not bool(target.isfinite().all())
                or not torch.equal(measured, batch['window_delta'][0, 0].to(measured))):
            raise ValueError("measured command residual and identification must use the same endpoint label")
        error = measured - target
        error[2] = wrap_to_pi(error[2])
        seed = (self.config.rollout_seed + self.wm_updates) % 2**63
        self.layout.copy_to_(self._actor, executed)
        try:
            values = self._fit_wm(window, batch, seed)
            wm_done_s = self._clock()
            if self.config.algorithm == 'anchored':
                diagnostics, step = self.solver.process(window, seed, self._ordered_actor, self.wm_updates,
                                                        prefit_x=values['wm_prefit_real_actions_delta'][0])
                self._last_window = key
                self._completed_wm_updates = self.wm_updates
                elapsed = self._clock() - start_s
                diagnostics.update(values, sequence_id=key[0], window_id=key[1], exec_version=window.actor_version,
                    old_version=version, new_version=self.solver.version, seed=seed, command_delta=target.tolist(),
                    measured_delta=measured.tolist(), measured_error=error.tolist(), step_norm=float(step.norm()),
                    wm_updates=self.wm_updates, wm_elapsed_s=wm_done_s-start_s, elapsed_s=elapsed)
                if cuda:
                    diagnostics['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(self.rollout.device)
                return CommandUpdateResult(values['wm_loss'], values['body_loss'], values['motion_loss'],
                                           values['action_loss'], elapsed, diagnostics, step)
            # No stale latent is carried from the WM objective across its optimizer step.
            prediction, jacobian = self._prediction(window, commands, seed, jacobian=True, source_phases=phases)
            jacobian = jacobian.to(self.solver.theta)
            jac_done_s = self._clock()
            old = self.solver.theta  # update publishes a new vector; only its dense P is updated in place
            diagnostics = self.solver.update(jacobian, error, executed)
            self._last_window = key
            self._completed_wm_updates = self.wm_updates
        finally:
            # Never leave a delayed theta_exec installed as the learner's current actor.
            self.layout.copy_to_(self._actor, self.solver.theta)
        solve_done_s = self._clock()
        step = self.solver.theta - old
        delta_motion = jacobian @ step
        rebased = error + jacobian @ (old - executed)
        def objective(residual):
            return float(.5 * (self._axis_weights * residual.square()).sum())
        diagnostics = {**diagnostics, **values, 'sequence_id': key[0], 'window_id': key[1],
            'exec_version': window.actor_version, 'old_version': version, 'new_version': self.solver.version,
            'seed': seed, 'command_delta': target.tolist(), 'measured_delta': measured.tolist(),
            'measured_error': error.tolist(), 'rebased_error': rebased.tolist(), 'Jd': delta_motion.tolist(),
            'prediction_exec': prediction.tolist(),
            'measured_loss': objective(error), 'linearized_loss_before': objective(rebased),
            'linearized_loss_after': objective(rebased + delta_motion),
            'wm_elapsed_s': wm_done_s - start_s, 'jacobian_elapsed_s': jac_done_s - wm_done_s,
            'solve_elapsed_s': solve_done_s - jac_done_s,
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(self.rollout.device) if cuda else None}
        if not cuda and sys.platform in ('linux', 'darwin'):
            # OS process high-water mark, not a per-window tensor-allocation counter.
            import resource
            diagnostics['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
                1 if sys.platform == 'darwin' else 1024)
        elapsed = self._clock() - start_s
        diagnostics['elapsed_s'] = elapsed
        return CommandUpdateResult(values['wm_loss'], values['body_loss'], values['motion_loss'],
                                   values['action_loss'], elapsed, diagnostics, step)

    @torch.no_grad()
    def publish(self) -> bool:
        """Called on a quiescent worker only at a control window boundary."""
        self._require_pair()
        actor_changed = self.published_version != self.solver.version
        if not actor_changed and self._published_wm_updates == self.wm_updates:
            return False
        if actor_changed:
            snapshot = self.solver.theta.detach().clone()
            self.layout.copy_to_(self._live_actor, snapshot)
            self._snapshot = self.solver.version, snapshot
        if self._published_wm_updates != self.wm_updates:
            if self.wm_ensemble is not None:
                self.wm_ensemble.publish_to(self.inference_model)
            else:
                for name, value in self._wm.items():
                    self._live_wm[name].copy_(value)
            self._published_wm_updates = self.wm_updates
        return True

    def begin_new_collection(self) -> None:
        """A new environment cannot finish a half-batch executed by an earlier one."""
        self._last_window = None
        if self.config.algorithm == 'anchored':
            self.solver._pending.clear()

    @staticmethod
    def _pack_pending(window, seed, error, prefit_error):
        # Tensor/primitive-only payload for weights_only=True. Never pickle collector or pose objects.
        def pose_state(pose):
            matrix = pose.navigation_from_pelvis
            return {**vars(pose), 'navigation_from_pelvis': None if matrix is None else torch.as_tensor(matrix)}

        arrays = ('command_delta', 'measured_delta', 'segment_measured', 'segment_targets')
        return {'seed': seed, 'error': error.detach().cpu(),
                **({'prefit_error': prefit_error} if prefit_error is not None else {}),
                'window': {**vars(window), **{k: torch.as_tensor(getattr(window, k)) for k in arrays},
                           'start': {k: None if v is None else v.detach().cpu() for k, v in vars(window.start).items()},
                           'sequence': {k: torch.as_tensor(v) for k, v in window.sequence.items()},
                           'theta_exec': window.theta_exec.detach().cpu(), 'references': window.references.detach().cpu(),
                           'start_pose': pose_state(window.start_pose), 'end_pose': pose_state(window.end_pose)}}

    def _restore_pending(self, entries, last):
        if (not isinstance(entries, list) or len(entries) >= self.config.planner_batch_windows
                or (last is not None and (not isinstance(last, tuple) or len(last) != 2
                                          or not all(type(v) is int and v >= 0 for v in last)))):
            raise ValueError("invalid pending command group")
        device = self.rollout.device
        def pose(values):
            matrix = values['navigation_from_pelvis']
            return TimedPelvisPose(**{**values, 'navigation_from_pelvis': None if matrix is None else matrix.numpy()})

        pending = []
        for entry in entries:
            row = entry['window']
            window = CommandWindow(**{**row,
                **{k: row[k].numpy() for k in ('command_delta', 'measured_delta', 'segment_measured', 'segment_targets')},
                'start': CommandStart(**{k: None if v is None else v.to(device) for k, v in row['start'].items()}),
                'sequence': {k: v.numpy() for k, v in row['sequence'].items()},
                'theta_exec': row['theta_exec'].to(device), 'references': row['references'].to(device),
                'start_pose': pose(row['start_pose']), 'end_pose': pose(row['end_pose'])})
            seed, error = entry['seed'], entry['error'].to(device)
            if (window.actor_version != self.solver.version or not torch.equal(window.theta_exec, self.solver.theta)
                    or type(seed) is not int or not 0 <= seed < 2**63 or not window.segments
                    or error.shape != (len(window.segments), 3) or not bool(error.isfinite().all())):
                raise ValueError("invalid pending command window")
            if pending:
                prior = pending[-1][0]
                if (window.sequence_id != prior.sequence_id or window.window_id != prior.window_id + 1
                        or window.start_pose.timestamp_ns != prior.end_pose.timestamp_ns
                        or window.start_pose.tracking_epoch != prior.end_pose.tracking_epoch):
                    raise ValueError("discontinuous pending command group")
            pending.append((window, seed, error, entry['prefit_error'] if self.config.wm_prefit_x_tolerance_m is not None else None))
        if pending and (pending[-1][0].sequence_id, pending[-1][0].window_id) != last:
            raise ValueError("pending command group differs from the last completed real window")
        self.solver._pending = pending
        self._last_window = last

    def save(self, path: str | Path) -> None:
        if self._legacy_playback:
            raise RuntimeError("cannot save a frozen legacy Planner as a new calibration")
        self._require_pair()
        if self.published_version != self.solver.version or self._published_wm_updates != self.wm_updates:
            raise RuntimeError("publish the completed command pair before saving")
        payload = {'format': 'sttt_command_wm_lora', 'contract': self.contract,
            'deployment_gait_frequency_hz': self.rollout.profile.gait_frequency,
            'tracker_sha256': self.tracker_sha256, 'wm_sha256': self.wm_sha256,
            'model_config': self.model.model_config, 'config': asdict(self.config),
            'wm_targets': list(self.wm_targets), 'planner_targets': list(self.planner_targets),
            'wm_updates': self.wm_updates, 'solver': self.solver.state_dict()}
        extended = any(getattr(self.config, key) != getattr(CommandOnlineConfig, key) for key in _SAMPLING_FIELDS)
        if not self.config.history_directional_yaw:
            del payload['config']['history_directional_yaw']
        if not self.config.forward_stall_guard:
            del payload['config']['forward_stall_guard']
        if not self.config.history_yaw_guard:
            del payload['config']['history_yaw_guard']
        prefit_schema = self.config.history_yaw_guard or self.config.wm_prefit_x_tolerance_m is not None
        if not prefit_schema:
            del payload['config']['wm_prefit_x_tolerance_m']
        guard_schema = prefit_schema or self.config.history_objective_mode != 'transport_replay' or self.config.history_nullspace_weight != 1.
        if not guard_schema:
            for key in ('history_objective_mode', 'history_nullspace_weight'):
                del payload['config'][key]
        batch_schema = guard_schema or self.config.on_target_check_batch_sum or self.config.trajectory_sampling == 'kernel_dopt'
        if not batch_schema:
            del payload['config']['on_target_check_batch_sum']
        if self.wm_pool is not None or batch_schema:
            extended = True
        else:
            for key in _KERNEL_FIELDS:
                del payload['config'][key]
        if not extended:
            for key in _SAMPLING_FIELDS:
                del payload['config'][key]
        if self.wm_ensemble is None:
            payload.update(schema_version=9 if extended else 7, wm_state=self.model.state_dict(), wm_optimizer=self.model_optimizer.state_dict())
            if not extended:
                for key in _ENSEMBLE_FIELDS:
                    del payload['config'][key]
            if self.wm_pool is not None:
                payload.update(schema_version=10, wm_pool=self.wm_pool.state_dict(),
                               wm_replay_rng=self.wm_replay_rng.getstate(),
                               pending=[self._pack_pending(*item) for item in self.solver._pending],
                               last_window=self._last_window)
        else:
            payload.update(schema_version=9 if extended else 8, wm_state=self._base_model.state_dict(), ensemble=self.wm_ensemble.state_dict(),
                           pending=[self._pack_pending(*item) for item in self.solver._pending], last_window=self._last_window)
        if batch_schema:
            payload['schema_version'] = 15 if self.config.forward_stall_guard else 14 if self.config.history_yaw_guard else 13 if prefit_schema else 12 if guard_schema else 11
        if self.config.history_directional_yaw:
            payload['schema_version'] = 16
        if self.config.planner_solver_mode == 'lexicographic':
            payload.update(schema_version=18 if self.config.lex_recovery != 'none' else 17,
                           config=asdict(self.config))
        else:
            for key in _LEX_FIELDS:
                del payload['config'][key]
        if payload['schema_version'] < 18:
            del payload['config']['lex_recovery']
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.', suffix='.tmp',
                                    delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(payload, handle)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def restore(cls, path: str | Path, rollout_factory, *, device: str = 'cpu',
                expected_contract: Mapping[str, Any], tracker_sha256: str, wm_sha256: str,
                frozen: bool = False) -> CommandLoRAUpdater:
        # Archived playback reads the deployed weights, not the retired memory or AdamW moments.
        payload = torch.load(path, map_location='cpu', weights_only=True, mmap=frozen)
        keys = {'format', 'schema_version', 'contract', 'tracker_sha256', 'wm_sha256', 'model_config', 'config',
                'wm_targets', 'planner_targets', 'wm_state', 'wm_optimizer', 'wm_updates', 'solver'}
        hz = checkpoint_gait_frequency(payload)
        if payload['schema_version'] >= 2:
            keys.add('deployment_gait_frequency_hz')
        config = CommandOnlineConfig.from_checkpoint(payload, frozen=frozen)
        if config.wm_replay_mode == 'kernel_dopt':
            keys.update(('wm_pool', 'wm_replay_rng', 'pending', 'last_window'))
        if config.wm_ensemble_size > 1:
            keys.remove('wm_optimizer')
            keys.update(('ensemble', 'pending', 'last_window'))
        if set(payload) != keys:
            raise ValueError("incomplete command Planner/WM checkpoint")
        contract = canonical_contract(payload['contract'])
        if (contract != canonical_contract(expected_contract) or payload['tracker_sha256'] != tracker_sha256
                or payload['wm_sha256'] != wm_sha256):
            raise ValueError("command checkpoint belongs to a different deployment, Tracker or WM")
        updates = payload['wm_updates']
        if type(updates) is not int or updates < 0:
            raise ValueError("invalid command WM update count")
        state = payload['wm_state']
        if (not isinstance(payload['model_config'], dict)
                or set(payload['model_config']) != {f.name for f in fields(WorldModelConfig)}):
            raise ValueError("incomplete command checkpoint model_config")
        model_config = WorldModelConfig.from_mapping(payload['model_config'])
        if (model_config.obs_dim != contract['data']['observation_dim'] or model_config.ctrl_dt != contract['data']['ctrl_dt']
                or not isinstance(state, dict) or not isinstance(state.get('action_scale'), torch.Tensor)):
            raise ValueError("command WM architecture differs from its deployment")
        dtype = state['action_scale'].dtype
        if dtype not in (torch.float32, torch.float64) or any(
            not isinstance(v, torch.Tensor) or not bool(v.isfinite().all()) or v.dtype != dtype for v in state.values()
        ):
            raise ValueError("invalid command WM checkpoint weights")
        model = LatentWorldModel(model_config).to(device=device, dtype=dtype)
        updater = cls(LoadedWorldModel(model, contract, {}), rollout_factory(model), config,
                      tracker_sha256=tracker_sha256, wm_sha256=wm_sha256)
        if updater.rollout.profile.gait_frequency != hz:
            raise ValueError("command checkpoint deployment gait frequency differs from rollout")
        if (list(updater.wm_targets) != payload['wm_targets'] or list(updater.planner_targets) != payload['planner_targets']):
            raise ValueError("saved command adapter targets differ from the architecture")
        if updater.wm_ensemble is None:
            updater.model.load_state_dict(state, strict=True)
            updater.inference_model.load_state_dict(state, strict=True)
        else:
            updater._base_model.load_state_dict(state, strict=True)
            updater.wm_ensemble.load_state_dict(payload['ensemble'])
            if updater.wm_ensemble.seen != updates or updater.wm_ensemble.prior_scale != config.wm_prior_scale:
                raise ValueError("saved WM ensemble differs from its configuration or real-window counter")
            updater._published_wm_updates = -1  # Even t=0 must publish the restored priors.
        updater._frozen = frozen
        updater._legacy_playback = payload['schema_version'] < 7 and config.algorithm == 'anchored'
        if updater._legacy_playback:
            updater.solver.load_frozen_state_dict(payload['solver'])
        else:
            updater.solver.load_state_dict(payload['solver'])
        if updater.solver.version > updates or config.algorithm == 'recursive_v5' and updater.solver.version != updates:
            raise ValueError("command WM and Planner update counts disagree")
        if updater.wm_ensemble is not None:
            updater._restore_pending(payload['pending'], payload['last_window'])
        elif not updater._legacy_playback:
            updater._load_optimizer(payload['wm_optimizer'], updates)
        if updater.wm_pool is not None:
            updater.wm_pool.load_state_dict(payload['wm_pool'])
            if len(updater.wm_pool) != min(updates, config.wm_replay_capacity):
                raise ValueError('WM replay coverage differs from completed window count')
            updater.wm_replay_rng.setstate(payload['wm_replay_rng'])
            updater._restore_pending(payload['pending'], payload['last_window'])
        updater._completed_wm_updates = updater.wm_updates = updates
        updater.layout.copy_to_(updater._actor, updater.solver.theta)
        updater._snapshot = (-1, updater.solver.theta)  # even v0 must restore its actual A matrices
        updater.publish()
        return updater

    def _load_optimizer(self, state: dict, updates: int) -> None:
        template = self.model_optimizer.state_dict()
        if (not isinstance(state, dict) or set(state) != set(template) or state['param_groups'] != template['param_groups']
                or not isinstance(state['state'], dict)):
            raise ValueError("saved WM AdamW groups differ from the command learner")
        expected = {i: p for saved, group in zip(template['param_groups'], self.model_optimizer.param_groups)
                    for i, p in zip(saved['params'], group['params'])}
        moments = state['state']
        if set(moments) != (set(expected) if updates else set()):
            raise ValueError("saved WM AdamW moments do not cover the adapter manifest")
        for index, row in moments.items():
            if (not isinstance(row, dict) or set(row) != {'exp_avg', 'exp_avg_sq', 'step'}
                    or not isinstance(row['step'], torch.Tensor) or row['step'].ndim != 0 or row['step'].item() != updates):
                raise ValueError("saved WM AdamW step differs from the processed window count")
            for name in ('exp_avg', 'exp_avg_sq'):
                v = row[name]
                if (not isinstance(v, torch.Tensor) or v.shape != expected[index].shape or v.dtype != expected[index].dtype
                        or not bool(v.isfinite().all()) or (name == 'exp_avg_sq' and bool((v < 0).any()))):
                    raise ValueError("invalid command WM AdamW moment")
        self.model_optimizer.load_state_dict(state)
