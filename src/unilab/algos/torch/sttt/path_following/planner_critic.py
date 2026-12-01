"""Pretrained twin cost-to-go heads and their learner-owned online LoRA state."""
from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from unilab.algos.torch.distill.fada.adaptation import FADALoRALinear
from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, _safe_training_state, canonical_contract

from .actor_checkpoint import physical_model_identity
from .planner_lora import adapter_parameters, adapter_state, load_adapter_state
from .trajectory import PathState


def critic_geometry(path: PathState) -> torch.Tensor:
    return torch.cat((path.errors(), path.preview().flatten(1)), -1)


def tracking_step_cost(path: PathState, next_pose: torch.Tensor, ctrl_dt: float,
                       position_tolerance_m: float, heading_tolerance_rad: float) -> torch.Tensor:
    """Per-robot end error, in the same units and three-axis mean as the Planner."""
    if next_pose.shape != path.pose.shape or next_pose.ndim != 2 or next_pose.shape[-1] != 3:
        raise ValueError("tracking step requires the next [batch,3] pose in the reference frame")
    reference, _ = path.reference.local_segment(path.progress, 1, ctrl_dt)
    end = reference[:, 1].detach()
    xy = (next_pose[:, :2] - end[:, :2]) / position_tolerance_m
    yaw = wrap_to_pi(next_pose[:, 2] - end[:, 2]) / heading_tolerance_rad
    return (xy.square().sum(-1) + yaw.square()) / 3


class TwinCostCritic(nn.Module):
    def __init__(self, latent_dim: int, geometry_dim: int, action_dim: int = 29, hidden_dim: int = 128):
        super().__init__()
        self.architecture = dict(latent_dim=latent_dim, geometry_dim=geometry_dim,
                                 action_dim=action_dim, hidden_dim=hidden_dim)
        if any(type(d) is not int or d < 1 for d in self.architecture.values()):
            raise ValueError("critic dimensions must be positive integers")
        def head() -> nn.Sequential:
            return nn.Sequential(nn.Linear(latent_dim + geometry_dim + action_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.q1, self.q2 = head(), head()

    def forward(self, z_feature: torch.Tensor, geometry: torch.Tensor, env_action: torch.Tensor) -> torch.Tensor:
        for x, name in ((z_feature, "latent_dim"), (geometry, "geometry_dim"), (env_action, "action_dim")):
            if x.ndim < 1 or x.shape[:-1] != z_feature.shape[:-1] or x.shape[-1] != self.architecture[name]:
                raise ValueError(f"invalid critic input: {name}")
        x = torch.cat((z_feature, geometry, env_action), -1)
        return torch.cat((self.q1(x), self.q2(x)), -1)


def _number(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


@dataclass(frozen=True)
class _CostSettings:
    gamma: float
    position_tolerance_m: float
    heading_tolerance_rad: float
    preview_points: int
    preview_spacing_m: float

    def __post_init__(self) -> None:
        if not _number(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError("critic gamma must be in [0,1]")
        if type(self.preview_points) is not int or self.preview_points < 2:
            raise ValueError("critic requires at least two path preview points")
        if any(not _number(v) or v <= 0 for v in
               (self.position_tolerance_m, self.heading_tolerance_rad, self.preview_spacing_m)):
            raise ValueError("critic tolerances and preview spacing must be positive and finite")


def _wm_sha256(loaded: LoadedWorldModel) -> str:
    """Hash the exact dense physical model, not its policy ID, filename, or pickle representation."""
    model = loaded.model
    if adapter_parameters(model):
        raise ValueError("critic identity requires the original pretrained dense WM")
    return physical_model_identity(model, loaded.contract)


def _validation_evidence(value: Mapping[str, Any]) -> dict[str, Any]:
    evidence = json.loads(json.dumps(dict(value), allow_nan=False))
    rates = evidence.get("ranking_accuracy")
    if (evidence.get("eligible") is not True or any(type(evidence.get(k)) is not int or evidence[k] < 1
            for k in ("validation_examples", "ranking_pairs")) or not isinstance(rates, list) or len(rates) != 2
            or any(not _number(r) or not .5 < r <= 1 for r in rates)):
        raise ValueError("pretrained critic requires eligible held-out ranking evidence for both heads")
    return evidence


@dataclass(frozen=True)
class _BaseIdentity:
    wm_sha256: str
    contract: dict[str, Any]
    settings: _CostSettings
    validation: dict[str, Any]

    def validate_base(self, critic: TwinCostCritic, loaded_wm: LoadedWorldModel, **settings: Any) -> None:
        if self.settings != _CostSettings(**settings):
            raise ValueError("critic discount, physical tolerances or preview settings differ from deployment")
        if self.contract != canonical_contract(loaded_wm.contract):
            raise ValueError("critic source/data contract differs from deployment")
        if self.wm_sha256 != _wm_sha256(loaded_wm):
            raise ValueError("critic pretrained WM identity differs from deployment")
        arch = critic.architecture
        if (arch["latent_dim"] != loaded_wm.model.feature_dim or arch["action_dim"] != loaded_wm.model.config.action_dim
                or next(critic.parameters()).dtype != loaded_wm.model.action_scale.dtype):
            raise ValueError("critic dimensions/dtype differ from pretrained WM")

@dataclass(frozen=True)
class PretrainedCostCritic:
    critic: TwinCostCritic
    identity: _BaseIdentity


_FORMAT = "sttt_pretrained_twin_cost_critic"


def _payload(critic: TwinCostCritic, identity: _BaseIdentity, state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    return {"format": _FORMAT, "schema_version": 1, "architecture": dict(critic.architecture),
            "state_dict": _safe_training_state(state), **asdict(identity)}


def _load_dense(model: TwinCostCritic, state: Mapping[str, torch.Tensor]) -> None:
    expected = model.state_dict()
    if not isinstance(state, Mapping) or set(state) != set(expected):
        raise ValueError("invalid dense critic parameter manifest")
    for name, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError(f"invalid dense critic tensor: {name}")
    model.load_state_dict(state, strict=True)


def _unpack(payload: Mapping[str, Any]) -> PretrainedCostCritic:
    keys = {"format", "schema_version", "architecture", "state_dict", "wm_sha256", "contract", "settings", "validation"}
    if (not isinstance(payload, Mapping) or set(payload) != keys or payload["format"] != _FORMAT
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1):
        raise ValueError("expected a pretrained twin cost critic artifact")
    wm_hash = payload["wm_sha256"]
    if not isinstance(wm_hash, str) or len(wm_hash) != 64 or any(c not in '0123456789abcdef' for c in wm_hash):
        raise ValueError("missing pretrained WM identity")
    settings = _CostSettings(**payload["settings"])
    contract = canonical_contract(payload["contract"])
    validation = _validation_evidence(payload["validation"])
    arch = payload["architecture"]
    if (set(arch) != {"latent_dim", "geometry_dim", "action_dim", "hidden_dim"}
            or arch["geometry_dim"] != 2 + 5 * settings.preview_points or arch["action_dim"] != contract["data"]["action_dim"]):
        raise ValueError("critic architecture differs from the geometry/action contract")
    state = payload["state_dict"]
    first = state.get("q1.0.weight") if isinstance(state, Mapping) else None
    if not isinstance(first, torch.Tensor) or first.dtype not in (torch.float32, torch.float64):
        raise ValueError("invalid pretrained critic weights/dtype")
    # The initialization is immediately overwritten. Don't consume the caller's stochastic policy draws.
    with torch.random.fork_rng(devices=[]):
        model = TwinCostCritic(**arch).to(dtype=first.dtype)
    _load_dense(model, state)
    return PretrainedCostCritic(model.eval().requires_grad_(False), _BaseIdentity(wm_hash, contract, settings, validation))


def save_pretrained_critic(path: str | Path, critic: TwinCostCritic, loaded_wm: LoadedWorldModel, *,
                           gamma: float, position_tolerance_m: float, heading_tolerance_rad: float,
                           preview_points: int, preview_spacing_m: float, validation: Mapping[str, Any]) -> Path:
    if adapter_parameters(critic):
        raise ValueError("export requires fully pretrained dense critic heads, not online adapters")
    settings = _CostSettings(gamma, position_tolerance_m, heading_tolerance_rad, preview_points, preview_spacing_m)
    identity = _BaseIdentity(_wm_sha256(loaded_wm), canonical_contract(loaded_wm.contract),
                             settings, _validation_evidence(validation))
    if (critic.architecture["geometry_dim"] != 2 + 5 * preview_points
            or critic.architecture["action_dim"] != identity.contract["data"]["action_dim"]
            or critic.architecture["latent_dim"] != loaded_wm.model.feature_dim
            or any(p.dtype != loaded_wm.model.action_scale.dtype for p in critic.parameters())):
        raise ValueError("critic architecture/dtype differs from WM and geometry settings")
    payload = _payload(critic, identity, critic.state_dict())
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        torch.save(payload, handle)
    return destination


def load_pretrained_critic(path: str | Path, loaded_wm: LoadedWorldModel, *, gamma: float,
                           position_tolerance_m: float, heading_tolerance_rad: float,
                           preview_points: int, preview_spacing_m: float) -> PretrainedCostCritic:
    base = _unpack(torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True))
    base.identity.validate_base(base.critic, loaded_wm, gamma=gamma, position_tolerance_m=position_tolerance_m,
                                heading_tolerance_rad=heading_tolerance_rad, preview_points=preview_points,
                                preview_spacing_m=preview_spacing_m)
    return base


@dataclass(frozen=True)
class CriticBatch:
    """Aligned ENV transitions; valid selects labels, bootstrap selects usable next inputs."""
    z_feature: torch.Tensor
    geometry: torch.Tensor
    env_action: torch.Tensor
    cost: torch.Tensor
    next_z_feature: torch.Tensor
    next_geometry: torch.Tensor
    next_env_action: torch.Tensor
    valid: torch.Tensor
    bootstrap: torch.Tensor

    def __post_init__(self) -> None:
        if self.cost.ndim != 1 or self.valid.shape != self.cost.shape or self.bootstrap.shape != self.cost.shape:
            raise ValueError("critic costs and masks require [N]")
        if self.valid.dtype != torch.bool or self.bootstrap.dtype != torch.bool:
            raise ValueError("critic masks require boolean tensors")
        for now, nxt in ((self.z_feature, self.next_z_feature), (self.geometry, self.next_geometry),
                         (self.env_action, self.next_env_action)):
            if now.ndim != 2 or now.shape != nxt.shape or now.shape[:1] != self.cost.shape:
                raise ValueError("critic inputs require matched current and next [N,D] tensors")


class OnlineCostCritic:
    """One background learner owns the adapters; all critic parameters are frozen during Planner BPTT."""
    def __init__(self, pretrained: PretrainedCostCritic, *, rank: int, alpha: float, lr: float, tau: float,
                 dyna_weight: float, max_grad_norm: float, device: str | torch.device = "cpu"):
        if (type(rank) is not int or rank < 1 or any(not _number(x) or x <= 0 for x in (alpha, lr, tau, max_grad_norm))
                or tau > 1 or not _number(dyna_weight) or dyna_weight < 0):
            raise ValueError("invalid online critic adaptation configuration")
        self.config = dict(rank=rank, alpha=alpha, lr=lr, tau=tau, dyna_weight=dyna_weight, max_grad_norm=max_grad_norm)
        self.identity = pretrained.identity
        self.gamma = self.identity.settings.gamma
        self.online = copy.deepcopy(pretrained.critic).to(device).eval().requires_grad_(False)
        self.target = copy.deepcopy(self.online)
        self.targets = tuple(name for name, layer in self.online.named_modules() if isinstance(layer, nn.Linear))
        for name in self.targets:
            parent, _, child = name.rpartition(".")
            owner = self.online.get_submodule(parent)
            setattr(owner, child, FADALoRALinear(self.online.get_submodule(name), rank=rank, alpha=alpha, dropout=0.).eval())
        self.parameters = tuple(adapter_parameters(self.online).values())
        self.online.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.parameters, lr=lr, betas=(.9, .99), weight_decay=0.)
        self.updates = 0

    def validate_base(self, loaded_wm: LoadedWorldModel, **settings: Any) -> None:
        self.identity.validate_base(self.online, loaded_wm, **settings)

    def _base_state(self) -> dict[str, torch.Tensor]:
        return {f"{name}.{key}": value for name in self.targets
                for key, value in self.online.get_submodule(name).base.state_dict().items()}

    def validate_pretrained(self, pretrained: PretrainedCostCritic) -> None:
        """Reject a separately configured critic artifact if it differs from the embedded base."""
        if self.identity != pretrained.identity or self.online.architecture != pretrained.critic.architecture:
            raise ValueError("saved and configured pretrained critic identities differ")
        expected = pretrained.critic.state_dict()
        for name, value in self._base_state().items():
            other = expected[name]
            if value.dtype != other.dtype or not torch.equal(value.cpu(), other.cpu()):
                raise ValueError("saved and configured pretrained critic weights differ")

    def planner_value(self, z_feature: torch.Tensor, geometry: torch.Tensor, env_action: torch.Tensor) -> torch.Tensor:
        return self.online(z_feature, geometry, env_action).mean(-1)

    def _td_loss(self, batch: CriticBatch) -> torch.Tensor:
        valid = batch.valid
        with torch.no_grad():
            target = batch.cost[valid].detach()
            use_next = valid & batch.bootstrap
            if bool(use_next.any()):
                next_q = self.target(batch.next_z_feature[use_next], batch.next_geometry[use_next],
                                     batch.next_env_action[use_next]).amax(-1)
                target[batch.bootstrap[valid]] += self.gamma * next_q
        prediction = self.online(batch.z_feature.detach()[valid], batch.geometry.detach()[valid],
                                 batch.env_action.detach()[valid])
        return F.smooth_l1_loss(prediction, target.unsqueeze(-1).expand_as(prediction))

    @torch.no_grad()
    def _advance_target(self) -> None:
        for name in self.targets:
            # Dense slow weights track W + scale * B @ A, not the product of averaged factors.
            layer = self.online.get_submodule(name)
            self.target.get_submodule(name).weight.lerp_(layer.weight, self.config["tau"])
            # Bias has no adapter, so it stays equal to the shared initial value.

    def update(self, real: CriticBatch, synthetic: CriticBatch | None = None) -> dict[str, Any]:
        real_count = int(real.valid.sum())
        diagnostics = dict(updates=self.updates, real_count=real_count, synthetic_count=0,
                           loss=None, real_loss=None, synthetic_loss=None, grad_norm=None)
        if not real_count:
            return diagnostics
        for parameter in self.parameters:
            parameter.requires_grad_(True)
        try:
            real_loss = self._td_loss(real)
            loss = real_loss
            if synthetic is not None and self.config["dyna_weight"] > 0:
                diagnostics["synthetic_count"] = int(synthetic.valid.sum())
                if diagnostics["synthetic_count"]:
                    synthetic_loss = self._td_loss(synthetic)
                    loss = loss + self.config["dyna_weight"] * synthetic_loss
                    diagnostics["synthetic_loss"] = float(synthetic_loss.detach())
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite critic TD loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.parameters, self.config["max_grad_norm"], error_if_nonfinite=True)
            self.optimizer.step()
            self._advance_target()
            self.updates += 1
            diagnostics.update(updates=self.updates, loss=float(loss.detach()), real_loss=float(real_loss.detach()),
                               grad_norm=float(norm))
            return diagnostics
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            for parameter in self.parameters:
                parameter.requires_grad_(False)

    def checkpoint_state(self) -> dict[str, Any]:
        return {"format": "sttt_online_twin_cost_critic", "schema_version": 1,
                "base": _payload(self.online, self.identity, self._base_state()),
                "config": dict(self.config), "adapters": adapter_state(self.online),
                "target": _safe_training_state(self.target.state_dict()),
                "optimizer": _safe_training_state(self.optimizer.state_dict()), "updates": self.updates}

    @classmethod
    def from_checkpoint(cls, state: Mapping[str, Any], *, device: str | torch.device = "cpu") -> OnlineCostCritic:
        keys = {"format", "schema_version", "base", "config", "adapters", "target", "optimizer", "updates"}
        if (not isinstance(state, Mapping) or set(state) != keys or state["format"] != "sttt_online_twin_cost_critic"
                or type(state["schema_version"]) is not int or state["schema_version"] != 1):
            raise ValueError("expected complete online twin cost critic checkpoint")
        updates = state["updates"]
        if type(updates) is not int or updates < 0:
            raise ValueError("invalid online critic update count")
        learner = cls(_unpack(state["base"]), **state["config"], device=device)
        load_adapter_state(learner.online, state["adapters"])
        _load_dense(learner.target, state["target"])
        optimizer = _safe_training_state(state["optimizer"])
        groups = optimizer["param_groups"]
        slots = optimizer["state"]
        if (len(groups) != 1 or groups[0]["lr"] != learner.config["lr"]
                or (set(slots) != set(groups[0]["params"]) if updates else bool(slots))
                or any(float(slot["step"]) != updates for slot in slots.values())):
            raise ValueError("critic optimizer state disagrees with configuration or update count")
        learner.optimizer.load_state_dict(optimizer)
        learner.updates = updates
        return learner
