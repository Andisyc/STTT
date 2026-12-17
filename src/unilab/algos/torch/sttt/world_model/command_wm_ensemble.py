"""Streaming LoRA world models: one immutable physical base, independent bootstrap posteriors."""
from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters


class _PriorLoRALinear(nn.Module):
    """The frozen random function is additive, not a random initialization of the learner."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, rng: torch.Generator, prior_scale: float):
        super().__init__()
        self.base = base
        opts = dict(device=base.weight.device, dtype=base.weight.dtype, bias=False)
        # skip_init avoids consuming the collector's global RNG even transiently.
        self.lora_A = nn.utils.skip_init(nn.Linear, base.in_features, rank, **opts)
        self.lora_B = nn.utils.skip_init(nn.Linear, rank, base.out_features, **opts)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5), generator=rng)
        nn.init.zeros_(self.lora_B.weight)
        self.register_buffer('prior_A', torch.empty_like(self.lora_A.weight))
        self.register_buffer('prior_B', torch.empty_like(self.lora_B.weight))
        for factor in (self.prior_A, self.prior_B):
            nn.init.kaiming_uniform_(factor, a=math.sqrt(5), generator=rng)
        self.scaling, self.prior_scale = alpha / rank, prior_scale

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        learned = self.lora_B(self.lora_A(value))
        prior = F.linear(F.linear(value, self.prior_A), self.prior_B)
        return self.base(value) + self.scaling * (learned + self.prior_scale * prior)


def _positive(value: float) -> bool:
    return math.isfinite(value) and value > 0


def prior_in_band(ratios: list[float]) -> bool:
    """Three comparable axes: geometric mean in [0.5, 1], each ratio in [0.25, 2]."""
    return (len(ratios) == 3 and all(.25 <= r <= 2. for r in ratios)
            and .5**3 <= math.prod(ratios) <= 1.)


class CommandWMEnsemble:
    """Single-worker owner. Samples are immutable tensor/primitive dictionaries safe for weights_only.

    The caller owns the frozen base checkpoint and the window loss. Each callback's graph is
    consumed before the next sample, so the caller can reinstall that window's executed Planner.
    """

    def __init__(self, base: nn.Module, *, members: int = 4, rank: int = 8, alpha: float = 16.,
                 learning_rate: float = 1e-4, max_grad_norm: float = 1., replay_capacity: int = 32,
                 replay_draws: int = 2, seed: int = 0, prior_scale: float = 1.):
        if (type(members) is not int or members < 2 or type(rank) is not int or rank < 1
                or type(replay_capacity) is not int or replay_capacity < 1
                or type(replay_draws) is not int or replay_draws not in (1, 2)
                or not all(map(_positive, (alpha, prior_scale, learning_rate, max_grad_norm)))):
            raise ValueError('invalid command WM ensemble settings')
        if adapter_parameters(base):
            raise ValueError('ensemble requires an unadapted physical WM')
        self.targets = tuple(name for name, module in base.named_modules() if isinstance(module, nn.Linear)
                             and name.partition('.')[0] in ('prior_net', 'motion_head'))
        if {n.partition('.')[0] for n in self.targets} != {'prior_net', 'motion_head'}:
            raise ValueError('both dynamics and motion adaptation targets are required')
        self.base = base.eval().requires_grad_(False)
        self._shared = {id(t): t for tensors in (base.parameters(), base.buffers()) for t in tensors}
        self.device = base.get_submodule(self.targets[0]).weight.device
        self.prior_scale = prior_scale
        self.max_grad_norm, self.capacity, self.draws = max_grad_norm, replay_capacity, replay_draws
        self._spec = (members, rank, alpha, learning_rate, max_grad_norm, replay_capacity, replay_draws, self.targets)
        streams = random.Random(seed)
        self._reservoir_rng = random.Random(streams.getrandbits(64))
        self._member_rng = [random.Random(streams.getrandbits(64)) for _ in range(members)]
        models, self.optimizers = [], []
        for rng in self._member_rng:
            model = copy.deepcopy(base, self._shared.copy())
            init = torch.Generator(device=self.device).manual_seed(rng.getrandbits(63))
            for name in self.targets:
                parent, _, child = name.rpartition('.')
                layer = _PriorLoRALinear(model.get_submodule(name), rank, alpha, init, prior_scale)
                setattr(model.get_submodule(parent), child, layer)
            params = adapter_parameters(model)
            self.optimizers.append(torch.optim.AdamW([
                {'params': [p for n, p in params.items() if n.startswith('prior_net.')], 'lr': learning_rate},
                {'params': [p for n, p in params.items() if n.startswith('motion_head.')], 'lr': .1 * learning_rate},
            ], betas=(.9, .99), weight_decay=0.))
            models.append(model.eval())
        self.models = tuple(models)
        self._parameters = tuple(tuple(adapter_parameters(model).values()) for model in self.models)
        self.reservoir: list[dict] = []
        self.seen = 0
        self._incomplete = False

    def require_complete(self) -> None:
        if self._incomplete:
            raise RuntimeError('incomplete WM ensemble update; restore a completed checkpoint')

    def inference_copy(self, index: int = 0) -> nn.Module:
        """Create an isolated publication, without duplicating the base weights."""
        self.require_complete()
        return copy.deepcopy(self.models[index], self._shared.copy()).eval().requires_grad_(False)

    def _member_tensors(self, model: nn.Module) -> dict[str, torch.Tensor]:
        state = adapter_parameters(model)
        for name in self.targets:
            layer = model.get_submodule(name)
            state[name + '.prior_A'] = layer.prior_A
            state[name + '.prior_B'] = layer.prior_B
        return state

    @torch.no_grad()
    def publish_to(self, live_model: nn.Module, index: int = 0) -> None:
        self.require_complete()
        source = self._member_tensors(self.models[index])
        for name, dest in self._member_tensors(live_model).items():
            dest.copy_(source[name])
        for name in self.targets:
            live_model.get_submodule(name).prior_scale = self.prior_scale

    def set_prior_scale(self, scale: float) -> None:
        if not _positive(scale):
            raise ValueError('prior scale must be finite and positive')
        self._apply_scale(scale)

    def _apply_scale(self, scale: float) -> None:
        self.prior_scale = scale
        for model in self.models:
            for name in self.targets:
                model.get_submodule(name).prior_scale = scale

    @torch.no_grad()
    def calibrate(self, predict: Callable[[int], torch.Tensor], *, xy_tolerance_m: float = .01,
                  yaw_tolerance_rad: float = .02) -> dict:
        """Measure paired nominal 10-tick displacement, not spread of unpaired latent draws.

        Measure RMS across windows of member SD, then test the three normalized axes together.
        """
        self.require_complete()
        if self.seen or not all(map(_positive, (xy_tolerance_m, yaw_tolerance_rad))):
            raise ValueError('calibration needs positive tolerances and an untrained ensemble')
        original = scale = self.prior_scale

        def measure(s):
            self._apply_scale(s)
            stacked = torch.stack([predict(i) for i in range(len(self.models))])
            if stacked.shape[-1] != 3 or stacked.numel() == 0 or not bool(stacked.isfinite().all()):
                raise ValueError('expected finite nominal 10-tick motion [...,3]')
            return stacked.double().reshape(len(self.models), -1, 3).var(0, unbiased=False).mean(0).sqrt()

        best, best_score = None, math.inf
        try:
            if measure(0.).max().item() != 0.:
                raise ValueError('nominal calibration must pair identical inputs and random draws across members')
            low, high = None, None
            for _ in range(16):
                std = measure(scale)
                ratio = std / std.new_tensor([xy_tolerance_m, xy_tolerance_m, yaw_tolerance_rad])
                if ratio.min().item() <= 0.:
                    # A too-small scale can be unobservable at the precision of nominal motion.
                    if high is not None:
                        break
                    low, scale = scale, scale * 4.
                    continue
                ratios = ratio.tolist()
                mean = math.exp(sum(math.log(r) for r in ratios) / 3)
                lower = max(.5 / mean, .25 / min(ratios))
                upper = min(1. / mean, 2. / max(ratios))
                score = max(math.log(lower), -math.log(upper), 0.)
                in_band = prior_in_band(ratios)
                if in_band or score < best_score:
                    best_score = score
                    best = dict(prior_scale=scale, motion_std=std.tolist(), tolerance_ratio=ratio.tolist(),
                                in_band=in_band)
                if in_band:
                    break
                center = -.5 * (math.log(lower) + math.log(upper))
                if abs(center) < 1e-5:
                    break
                if center > 0:
                    high = scale
                else:
                    low = scale
                if low is not None and high is not None:
                    scale = math.sqrt(low * high)
                else:
                    scale *= math.exp(max(-math.log(8.), min(math.log(8.), -center)))
            if best is None:
                raise ValueError('no measurable nominal motion dispersion on all three physical axes')
        finally:
            self._apply_scale(original)
        self.set_prior_scale(best['prior_scale'])
        return best

    def fit(self, sample: dict, loss_fn: Callable[[int, dict, torch.Generator], tuple[torch.Tensor, dict]]) -> list[dict]:
        self.require_complete()
        self._incomplete = True
        diagnostics = []
        for index, (optimizer, params, rng) in enumerate(zip(self.optimizers, self._parameters, self._member_rng)):
            history = rng.choices(self.reservoir, k=min(self.draws, len(self.reservoir)))
            count = 1 + len(history)
            try:
                for j, window in enumerate((sample, *history)):
                    generator = torch.Generator(device=self.device).manual_seed(rng.getrandbits(63))
                    loss, metrics = loss_fn(index, window, generator)
                    if loss.ndim or not bool(loss.isfinite()):
                        raise ValueError('expected finite scalar WM identification loss')
                    (loss / count).backward()
                    if j == 0:
                        diagnostics.append(dict(metrics))
                if any(p.grad is None for p in params):
                    raise RuntimeError('missing gradient for a command WM adapter')
                norm = nn.utils.clip_grad_norm_(params, self.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                diagnostics[-1]['wm_grad_norm'] = float(norm)
            finally:
                optimizer.zero_grad(set_to_none=True)
        # Reservoir sampling (Algorithm R); no member can replay the just-arrived sample.
        self.seen += 1
        if self.seen <= self.capacity:
            self.reservoir.append(sample)
        else:
            slot = self._reservoir_rng.randrange(self.seen)
            if slot < self.capacity:
                self.reservoir[slot] = sample
        self._incomplete = False
        return diagnostics

    def state_dict(self) -> dict[str, Any]:
        """Like Module.state_dict(), tensor values are views; serialize before the next update."""
        self.require_complete()
        return dict(spec=self._spec, prior_scale=self.prior_scale, seen=self.seen, reservoir=list(self.reservoir),
                    reservoir_rng=self._reservoir_rng.getstate(), members=[
                        dict(weights={n: p.detach() for n, p in self._member_tensors(model).items()},
                             optimizer=opt.state_dict(), rng=rng.getstate())
                        for model, opt, rng in zip(self.models, self.optimizers, self._member_rng)])

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        self._incomplete = True
        if (state['spec'] != self._spec or len(state['members']) != len(self.models)
                or type(state['seen']) is not int or state['seen'] < 0
                or len(state['reservoir']) != min(state['seen'], self.capacity)):
            raise ValueError('incompatible WM ensemble checkpoint')
        for row, model, opt, rng in zip(state['members'], self.models, self.optimizers, self._member_rng):
            tensors = self._member_tensors(model)
            if tensors.keys() != row['weights'].keys():
                raise ValueError('saved WM ensemble target manifest differs from this model')
            for n, dest in tensors.items():
                weight = row['weights'][n]
                if dest.shape != weight.shape or dest.dtype != weight.dtype or not bool(weight.isfinite().all()):
                    raise ValueError(f'invalid member tensor {n}')
                dest.copy_(weight)
            saved = row['optimizer']
            if saved['param_groups'] != opt.state_dict()['param_groups']:
                raise ValueError('saved member optimizer settings differ from this model')
            expected = {idx: p for sg, group in zip(saved['param_groups'], opt.param_groups)
                        for idx, p in zip(sg['params'], group['params'])}
            if set(saved['state']) != (set(expected) if state['seen'] else set()):
                raise ValueError('incomplete saved member optimizer state')
            for idx, moments in saved['state'].items():
                if (set(moments) != {'step', 'exp_avg', 'exp_avg_sq'} or moments['step'].item() != state['seen']
                        or any(t.shape != expected[idx].shape or t.dtype != expected[idx].dtype
                               or not bool(t.isfinite().all()) for t in (moments['exp_avg'], moments['exp_avg_sq']))
                        or bool((moments['exp_avg_sq'] < 0).any())):
                    raise ValueError('invalid member AdamW moments')
            opt.load_state_dict(saved)
            rng.setstate(row['rng'])
        self.set_prior_scale(state['prior_scale'])
        self._reservoir_rng.setstate(state['reservoir_rng'])
        self.seen, self.reservoir = state['seen'], list(state['reservoir'])
        self._incomplete = False
