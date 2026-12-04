"""Rank-three information updates in the published Planner Q/V LoRA coordinates."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ParameterLayout:
    names: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]

    @property
    def numel(self) -> int:
        return sum(math.prod(shape) for shape in self.shapes)

    def _check(self, values: Mapping[str, torch.Tensor]) -> None:
        if values.keys() != set(self.names) or any(values[name].shape != shape
                                                   for name, shape in zip(self.names, self.shapes)):
            raise ValueError("Planner tensors differ from the ordered Q/V parameter manifest")

    @torch.no_grad()
    def flatten(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._check(values)
        return torch.cat([values[name].reshape(-1) for name in self.names]).float()

    @torch.no_grad()
    def copy_to_(self, values: Mapping[str, torch.Tensor], vector: torch.Tensor) -> None:
        self._check(values)
        if vector.shape != (self.numel,) or not bool(torch.isfinite(vector).all()):
            raise ValueError("invalid flat Planner vector")
        offset = 0
        for name in self.names:
            param = values[name]
            param.copy_(vector.narrow(0, offset, param.numel()).view_as(param))
            offset += param.numel()


def build_parameter_layout(parameters: Mapping[str, torch.Tensor]) -> ParameterLayout:
    """Name order, not the module/dict traversal order, defines the Jacobian columns."""
    names = tuple(sorted(parameters))
    factors = {f"lora_{projection}_{factor}" for projection in ("q", "v") for factor in ("A", "B")}
    groups: dict[str, set[str]] = {}
    for name in names:
        path = name.rsplit(".", 2)
        param = parameters[name]
        if (len(path) != 3 or path[1] not in factors or path[2] != "weight" or param.ndim != 2
                or param.numel() == 0 or not param.is_floating_point()):
            raise ValueError(f"invalid Planner Q/V adapter parameter: {name}")
        groups.setdefault(path[0], set()).add(path[1])
    if not groups or any(group != factors for group in groups.values()):
        raise ValueError("each Planner attention target requires A and B for both Q and V")
    return ParameterLayout(names, tuple(tuple(parameters[name].shape) for name in names))


def _fp32_input(value: torch.Tensor, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.shape != shape or not value.is_floating_point():
        raise ValueError(f"expected a floating point tensor with shape {shape}")
    value = value.detach().to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise ValueError("non-finite recursive update input")
    return value


def _commit_downdate(p: torch.Tensor, v: torch.Tensor, tile_size: int) -> None:
    """Compute each upper block row once. Mirror it, including its diagonal tile.

    All scratch is allocated before the first write. Peak scratch is O(tile_size*n),
    not an additional dense covariance or a full V.T @ V temporary.
    """
    n = p.shape[0]
    b = min(tile_size, n)
    row = p.new_empty((b, n))
    strict_upper = p.new_empty((b, b))
    for i in range(0, n, b):
        end = min(i + b, n)
        h = end - i
        block = row[:h, :n-i]
        torch.addmm(p[i:end, i:], v[:, i:end].T, v[:, i:], alpha=-1, out=block)
        p[i:end, end:].copy_(block[:, h:])
        p[end:, i:end].copy_(block[:, h:].T)
        diagonal = p[i:end, i:end]
        torch.triu(block[:, :h], diagonal=1, out=strict_upper[:h, :h])
        torch.triu(block[:, :h], out=diagonal)
        diagonal.add_(strict_upper[:h, :h].T)


class RecursiveUpdate:
    """One learner owns theta and P. Execution snapshots and publication belong to its caller."""

    def __init__(self, layout: ParameterLayout, theta0: torch.Tensor, *, ridge: float,
                 max_step_norm: float, weights: tuple[float, float, float] = (1., 1., 1.),
                 sigma_sq: float = 1., tile_size: int = 256):
        self.layout = layout
        self.ridge = float(ridge)
        self.weights = tuple(float(w) for w in weights)
        self.sigma_sq = float(sigma_sq)
        self.max_step_norm = float(max_step_norm)
        if (len(self.weights) != 3 or not all(math.isfinite(x) and x > 0 for x in
                (self.ridge, self.sigma_sq, self.max_step_norm, *self.weights))):
            raise ValueError("ridge, variance, step limit and three axis weights must be positive and finite")
        if type(tile_size) is not int or tile_size < 1:
            raise ValueError("tile_size must be a positive integer")
        self.tile_size = tile_size
        n = layout.numel
        self.theta = _fp32_input(theta0, (n,), theta0.device).clone()
        prior = 1. / self.ridge
        if not 0 < prior <= torch.finfo(torch.float32).max:
            raise ValueError("initial inverse information is outside FP32 range")
        self.P = self.theta.new_zeros((n, n))
        self.P.diagonal().fill_(prior)
        if not float(self.P[0, 0]) > 0:
            raise ValueError("initial inverse information underflows FP32")
        self._p_bound = float(self.P[0, 0])
        self.version = 0

    def _bounded_step(self, j, rebased, u):
        """Shared step solve for U = P Jᵀ; leaves the information matrix untouched."""
        with torch.autocast(device_type=j.device.type, enabled=False):
            ju = j @ u
            ju = .5 * ju + .5 * ju.T
            gram = u.T @ u
            if not all(bool(torch.isfinite(t).all()) for t in (rebased, ju, gram)):
                raise ValueError("non-finite recursive update projection")
            sigma_sq = self.sigma_sq
            while True:
                noise = j.new_tensor([sigma_sq / w for w in self.weights])
                if not bool((torch.isfinite(noise) & (noise > 0)).all()):
                    raise ValueError("recursive observation variance is outside FP32 range")
                s = ju + torch.diag(noise)
                l, info = torch.linalg.cholesky_ex(s)
                if int(info) != 0 or not bool(torch.isfinite(l).all()):
                    raise ValueError("recursive innovation system is not finite positive definite")
                q = torch.linalg.solve_triangular(l, rebased[:, None], upper=False)
                z = torch.linalg.solve_triangular(l.T, q, upper=True).flatten()
                # Trial norms need only a 3x3 Gram matrix, even when many trials are required.
                norm_sq = float(z @ gram @ z)
                if not math.isfinite(norm_sq):
                    raise ValueError("non-finite recursive trial step")
                if math.sqrt(max(0., norm_sq)) <= self.max_step_norm:
                    v = torch.linalg.solve_triangular(l, u.T, upper=False)
                    step = -(v.T @ q).flatten()
                    step_norm = float(torch.linalg.vector_norm(step))
                    if not math.isfinite(step_norm):
                        raise ValueError("non-finite recursive step")
                    if step_norm <= self.max_step_norm:
                        break
                sigma_sq *= 2.
        return step, step_norm, sigma_sq, v

    @torch.no_grad()
    def trial_from_prior(self, jacobian: torch.Tensor, residual: torch.Tensor):
        """Repeat the solve with initial P = I/ridge without allocating P or publishing a step."""
        j = _fp32_input(jacobian, (3, self.layout.numel), self.theta.device)
        e = _fp32_input(residual, (3,), self.theta.device)
        step, norm, sigma_sq, _ = self._bounded_step(j, e, j.T / self.ridge)
        return j @ step, norm, sigma_sq

    @torch.no_grad()
    def update(self, jacobian: torch.Tensor, residual: torch.Tensor, theta_exec: torch.Tensor) -> dict[str, float]:
        """Assimilate the measured (real minus command) error at its actual execution point."""
        n, device = self.layout.numel, self.theta.device
        j = _fp32_input(jacobian, (3, n), device)
        e = _fp32_input(residual, (3,), device)
        executed = _fp32_input(theta_exec, (n,), device)
        with torch.autocast(device_type=device.type, enabled=False):
            rebased = e + j @ (self.theta - executed)
            step, step_norm, sigma_sq, v = self._bounded_step(j, rebased, self.P @ j.T)

            new_theta = self.theta + step
            drop = v.square().sum(dim=0)
            diagonal = self.P.diagonal() - drop
            if not bool(torch.isfinite(new_theta).all() & (diagonal > 0).all()):
                raise ValueError("recursive update lost finite parameters or positive covariance diagonal")
            # Cauchy-Schwarz bounds every rank-three entry by max(drop). Check FP32
            # headroom *before* the in-place commit, without scanning or cloning P.
            # The rounding slack bounds three products and the final accumulation.
            bound = (self._p_bound + float(drop.max())) * (1. + 8. * torch.finfo(torch.float32).eps)
            if bound >= torch.finfo(torch.float32).max:
                raise ValueError("recursive covariance update exceeds FP32 headroom")
            diagnostics = {"sigma_sq": sigma_sq, "step_norm": step_norm,
                           "residual_norm": math.hypot(*e.tolist()),
                           "rebased_residual_norm": math.hypot(*rebased.tolist())}
            _commit_downdate(self.P, v, self.tile_size)
            # Use the checked diagonal even if GEMM contracts or reduces its three terms differently.
            self.P.diagonal().copy_(diagonal)
            self.theta = new_theta
            self.version += 1
            self._p_bound = bound
            return diagnostics

    def _identity(self) -> dict[str, Any]:
        return {"format": "planner_command_recursive_v1", "names": self.layout.names,
                "shapes": self.layout.shapes, "ridge": self.ridge, "sigma_sq": self.sigma_sq,
                "weights": self.weights, "max_step_norm": self.max_step_norm}

    def state_dict(self) -> dict[str, Any]:
        # A checkpoint is a snapshot even on a CPU learner; P is mutated in place.
        return {**self._identity(), "version": self.version,
                "theta": self.theta.detach().to("cpu", copy=True), "P": self.P.detach().to("cpu", copy=True)}

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if any(state.get(key) != wanted for key, wanted in self._identity().items()):
            raise ValueError("recursive checkpoint parameter layout or solver settings differ")
        version = state.get("version")
        if type(version) is not int or version < 0:
            raise ValueError("invalid recursive checkpoint version")
        theta, p = state.get("theta"), state.get("P")
        if (not isinstance(theta, torch.Tensor) or theta.shape != self.theta.shape or theta.dtype != torch.float32
                or not bool(torch.isfinite(theta).all()) or not isinstance(p, torch.Tensor)
                or p.shape != self.P.shape or p.dtype != torch.float32 or p.layout != torch.strided):
            raise ValueError("invalid recursive checkpoint tensors")
        # No dense validation temporary (and no cubic inverse/factorization of P).
        if not bool((p.diagonal() > 0).all()):
            raise ValueError("recursive checkpoint covariance diagonal must be positive")
        lo, hi = torch.aminmax(p)
        bound = max(abs(float(lo)), abs(float(hi)))
        if not math.isfinite(bound) or any(
                not torch.equal(p[i:i+self.tile_size], p[:, i:i+self.tile_size].T)
                for i in range(0, p.shape[0], self.tile_size)):
            raise ValueError("recursive checkpoint covariance is non-finite or asymmetric")
        self.P.copy_(p)
        self.theta.copy_(theta)
        self.version = version
        self._p_bound = bound
