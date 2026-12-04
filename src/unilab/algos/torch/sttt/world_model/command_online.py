"""Single-window, measured-command WM identification and versioned Planner LoRA."""
from __future__ import annotations

import copy
import math
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.collection import CommandWindow
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout, _frozen_model
from unilab.algos.torch.sttt.path_following.planner_lora import (
    adapter_parameters, inject_planner_lora, inject_wm_lora,
)
from unilab.algos.torch.sttt.path_following.planner_losses import action_consistency_loss, identification_loss
from .checkpoint import LoadedWorldModel, canonical_contract
from .model import LatentWorldModel, WorldModelConfig
from .motion import motion_prefix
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

    def __post_init__(self) -> None:
        for value in (self.lora_rank, self.tile_size):
            if type(value) is not int or value <= 0:
                raise ValueError("command LoRA rank and covariance tile size must be positive integers")
        if type(self.rollout_seed) is not int or not 0 <= self.rollout_seed < 2**63:
            raise ValueError("command rollout seed must be a nonnegative int64")
        if not isinstance(self.axis_weights, (tuple, list)) or len(self.axis_weights) != 3:
            raise ValueError("command objective requires three axis weights")
        for value in (self.lora_alpha, self.wm_learning_rate, self.max_grad_norm, self.action_weight,
                      self.motion_xy_tolerance_m, self.motion_yaw_tolerance_rad, self.ridge,
                      self.max_step_norm, *self.axis_weights, self.sigma2):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("command scales, learning rates and objective weights must be finite and positive")
        object.__setattr__(self, "axis_weights", tuple(self.axis_weights))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> CommandOnlineConfig:
        return cls(**values)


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
    elif version == 2:
        hz = payload.get('deployment_gait_frequency_hz')
    else:
        raise ValueError("unsupported command Planner/WM checkpoint version")
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("invalid checkpoint deployment gait frequency")
    return float(hz)


class CommandLoRAUpdater:
    """A worker owns theta, P, and AdamW. Only publish() touches execution weights.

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
        self.wm_targets = inject_wm_lora(self.model, rank=config.lora_rank, alpha=config.lora_alpha)
        self.inference_model = copy.deepcopy(self.model).eval().requires_grad_(False)
        self._actor = adapter_parameters(self.policy)
        self._live_actor = adapter_parameters(self.live_policy)
        self._wm = adapter_parameters(self.model)
        self._live_wm = adapter_parameters(self.inference_model)
        self.layout = build_parameter_layout(self._actor)
        self._ordered_actor = tuple(self._actor[name] for name in self.layout.names)
        self.solver = RecursiveUpdate(self.layout, self.layout.flatten(self._actor), ridge=config.ridge,
            max_step_norm=config.max_step_norm, tile_size=config.tile_size, weights=config.axis_weights,
            sigma_sq=config.sigma2)
        if rollout.dtype == torch.float64:
            # theta is defined in FP32, even when the network computes in FP64.
            self.layout.copy_to_(self._live_actor, self.solver.theta)
            self.layout.copy_to_(self._actor, self.solver.theta)
        self._axis_weights = self.solver.theta.new_tensor(config.axis_weights)
        self.model_optimizer = torch.optim.AdamW([
            {'params': [p for name, p in self._wm.items() if name.startswith('prior_net.')],
             'lr': config.wm_learning_rate},
            {'params': [p for name, p in self._wm.items() if name.startswith('motion_head.')],
             'lr': .1 * config.wm_learning_rate},
        ], betas=(.9, .99), weight_decay=0.)
        self.wm_updates = 0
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
        if self.wm_updates != self.solver.version:
            raise RuntimeError("previous command window failed after WM identification; restore a completed pair")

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

    def _fit_wm(self, window: CommandWindow, batch: dict[str, torch.Tensor], seed: int) -> dict[str, Any]:
        args, kwargs = self._history(window)
        generator = self._generator(seed)
        start = self.rollout.encode_command_start(*args, batch['commands'][:, 0], **kwargs, generator=generator)
        losses = identification_loss(self.model, start.latent, batch,
            xy_tolerance_m=self.config.motion_xy_tolerance_m, yaw_tolerance_rad=self.config.motion_yaw_tolerance_rad,
            generator=generator)
        # action_consistency_loss freezes the execution-version policy while preserving the derivative w.r.t. body.
        action = action_consistency_loss(self.rollout, start, batch, losses, recorded_clock=True)
        loss = losses['loss'] + self.config.action_weight * action['action_loss']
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
        return {'wm_loss': float(loss.detach()), 'body_loss': float(losses['body_loss'].detach()),
                'wm_prefit_real_actions_delta': losses['motion_prediction'][0, 0].detach().tolist(),
                'motion_loss': float(losses['motion_loss'].detach()), 'action_loss': float(action['action_loss'].detach()),
                'action_count': int(action['action_count']), 'wm_grad_norm': float(norm)}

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

    @torch.enable_grad()
    def update_window(self, window: CommandWindow) -> CommandUpdateResult:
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
        batch = {name: torch.as_tensor(window.sequence[name], device=self.rollout.device,
                                       dtype=self.rollout.dtype)[None]
                 for name in ('observations', 'actions', 'source_actions', 'commands', 'window_delta')}
        batch.update({name: torch.as_tensor(window.sequence[name], device=self.rollout.device)[None]
                      for name in ('terminal', 'is_first', 'window_valid', 'window_start', 'window_end')})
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
        seed = (self.config.rollout_seed + version) % 2**63
        self.layout.copy_to_(self._actor, executed)
        try:
            values = self._fit_wm(window, batch, seed)
            wm_done_s = self._clock()
            # No stale latent is carried from the WM objective across its optimizer step.
            prediction, jacobian = self._prediction(window, commands, seed, jacobian=True, source_phases=phases)
            jacobian = jacobian.to(self.solver.theta)
            jac_done_s = self._clock()
            old = self.solver.theta  # update publishes a new vector; only its dense P is updated in place
            diagnostics = self.solver.update(jacobian, error, executed)
            self._last_window = key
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
        if self.published_version == self.solver.version:
            return False
        snapshot = self.solver.theta.detach().clone()
        self.layout.copy_to_(self._live_actor, snapshot)
        for name, value in self._wm.items():
            self._live_wm[name].copy_(value)
        self._snapshot = self.solver.version, snapshot
        return True

    def save(self, path: str | Path) -> None:
        self._require_pair()
        if self.published_version != self.solver.version:
            raise RuntimeError("publish the completed command pair before saving")
        payload = {'format': 'sttt_command_wm_lora', 'schema_version': 2, 'contract': self.contract,
            'deployment_gait_frequency_hz': self.rollout.profile.gait_frequency,
            'tracker_sha256': self.tracker_sha256, 'wm_sha256': self.wm_sha256,
            'model_config': self.model.model_config, 'config': asdict(self.config),
            'wm_targets': list(self.wm_targets), 'planner_targets': list(self.planner_targets),
            'wm_state': self.model.state_dict(), 'wm_optimizer': self.model_optimizer.state_dict(),
            'wm_updates': self.wm_updates, 'solver': self.solver.state_dict()}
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
                expected_contract: Mapping[str, Any], tracker_sha256: str, wm_sha256: str) -> CommandLoRAUpdater:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        keys = {'format', 'schema_version', 'contract', 'tracker_sha256', 'wm_sha256', 'model_config', 'config',
                'wm_targets', 'planner_targets', 'wm_state', 'wm_optimizer', 'wm_updates', 'solver'}
        hz = checkpoint_gait_frequency(payload)
        if payload['schema_version'] == 2:
            keys.add('deployment_gait_frequency_hz')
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
        for name, schema in (('config', CommandOnlineConfig), ('model_config', WorldModelConfig)):
            if not isinstance(payload[name], dict) or set(payload[name]) != {f.name for f in fields(schema)}:
                raise ValueError(f"incomplete command checkpoint {name}")
        config = CommandOnlineConfig.from_mapping(payload['config'])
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
        updater.model.load_state_dict(state, strict=True)
        updater.inference_model.load_state_dict(state, strict=True)
        updater.solver.load_state_dict(payload['solver'])
        if updater.solver.version != updates:
            raise ValueError("command WM and recursive Planner versions disagree")
        updater._load_optimizer(payload['wm_optimizer'], updates)
        updater.wm_updates = updates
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
