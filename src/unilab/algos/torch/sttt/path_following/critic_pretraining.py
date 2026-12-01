"""Offline full-head regression on complete, observed closed-loop cost windows."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from unilab.algos.torch.distill.contracts.workflow import file_sha256

from ..world_model.checkpoint import LoadedWorldModel, load_world_model
from .critic_data import CriticEpisode, load_critic_episode
from .planner_critic import TwinCostCritic, critic_geometry, save_pretrained_critic, tracking_step_cost


@dataclass(frozen=True)
class ReturnTask:
    gamma: float
    return_horizon_steps: int
    position_tolerance_m: float
    heading_tolerance_rad: float
    preview_points: int
    preview_spacing_m: float

    def __post_init__(self):
        if not 0 < self.gamma < 1 or type(self.return_horizon_steps) is not int or self.return_horizon_steps < 1:
            raise ValueError("require 0 < gamma < 1 and an explicit positive measured return horizon")
        scales = (self.position_tolerance_m, self.heading_tolerance_rad, self.preview_spacing_m)
        if not all(math.isfinite(v) and v > 0 for v in scales) or type(self.preview_points) is not int or self.preview_points < 2:
            raise ValueError("invalid critic physical scales or preview dimensions")


@dataclass(frozen=True)
class RankingConfig:
    near_line_m: float
    crossing_deadband_m: float
    settled_lateral_m: float
    settled_heading_rad: float
    dwell_steps: int
    minimum_dwell_progress_m: float
    lateral_match_m: float
    minimum_pairs: int
    minimum_accuracy: float

    def __post_init__(self):
        if not (0 < self.crossing_deadband_m <= self.settled_lateral_m < self.near_line_m < math.inf):
            raise ValueError("invalid deadband, settlement or near-line threshold")
        if not all(0 < v < math.inf for v in (self.settled_heading_rad, self.minimum_dwell_progress_m, self.lateral_match_m)):
            raise ValueError("invalid heading, progress or lateral matching threshold")
        if not all(type(v) is int and v >= 1 for v in (self.dwell_steps, self.minimum_pairs)) or not .5 < self.minimum_accuracy <= 1:
            raise ValueError("require positive dwell and pair count and above-chance per-head accuracy")


def discounted_returns(cost: torch.Tensor, *, gamma: float, horizon: int) -> torch.Tensor:
    """One contiguous episode fragment. Return no label at all for incomplete suffixes."""
    if cost.ndim != 1 or not cost.is_floating_point() or not torch.isfinite(cost).all():
        raise ValueError("returns require finite one-dimensional observed step costs")
    if not 0 < gamma < 1 or type(horizon) is not int or horizon < 1:
        raise ValueError("invalid discount or measured return horizon")
    if len(cost) < horizon:
        return cost[:0]
    weights = gamma ** torch.arange(horizon, device=cost.device, dtype=cost.dtype)
    return torch.einsum("ij,j->i", cost.unfold(0, horizon, 1), weights)


# These describe an observed finite window, never the success or failure of an episode.
OTHER, SETTLED, CROSSED = 0, 1, 2


def _approaching(start: torch.Tensor, cfg: RankingConfig) -> torch.Tensor:
    approaching = (start.abs() > cfg.crossing_deadband_m) & (start.abs() <= cfg.near_line_m)
    approaching[0] = False  # no preceding aligned measurement in this fragment
    approaching[1:] &= (start[:-1] * start[1:] > 0) & (start[1:].abs() < start[:-1].abs())
    return approaching


def _crossings(lateral: torch.Tensor, deadband: float) -> int:
    # Count physical events once, not once for each overlapping return window before the event.
    side = lateral[lateral.abs() > deadband] > 0
    return int((side[1:] != side[:-1]).sum())


def approach_outcomes(errors: torch.Tensor, progress: torch.Tensor, horizon: int, cfg: RankingConfig) -> torch.Tensor:
    """Require a measured approach before the decision and a measured subsequent outcome."""
    n = len(errors) - horizon
    if not 1 <= cfg.dwell_steps <= horizon or n <= 0 or errors.shape != (len(progress), 2):
        raise ValueError("classification needs contiguous endpoints covering the return horizon and dwell")
    lateral, heading = errors.unbind(-1)
    start = lateral[:n]
    approaching = _approaching(start, cfg)
    future = lateral[1:].unfold(0, horizon, 1)
    crossed = torch.where(start > 0, future.amin(1) < -cfg.crossing_deadband_m,
                          future.amax(1) > cfg.crossing_deadband_m)
    inside = (lateral.abs() <= cfg.settled_lateral_m) & (heading.abs() <= cfg.settled_heading_rad)
    dwell_start = horizon - cfg.dwell_steps
    settled = inside[dwell_start:].unfold(0, cfg.dwell_steps + 1, 1).all(1)
    settled &= progress[horizon:] - progress[dwell_start:dwell_start + n] >= cfg.minimum_dwell_progress_m
    return torch.where(approaching & crossed, CROSSED, torch.where(approaching & settled, SETTLED, OTHER))


@dataclass(frozen=True)
class EpisodeSamples:
    # Only the first three arrays enter Q. No outcome, episode id or future pose is a feature.
    latent: torch.Tensor
    geometry: torch.Tensor
    action: torch.Tensor
    target: torch.Tensor
    outcome: torch.Tensor
    evidence: dict[str, Any]


def _fragments(episode: CriticEpisode, dt_ns: int):
    """Never infer any of the ticks hidden by a missing pose, reset, or localization break."""
    run = []
    for row in episode.samples:
        if abs((row.end_ns - row.start_ns) - dt_ns) > 1:
            if run:
                yield run
                run = []
            continue
        if run:
            prev = run[-1]
            if (row.sequence_id, row.tracking_epoch, row.frame_id, row.transition_id, row.start_ns) != (
                    prev.sequence_id, prev.tracking_epoch, prev.frame_id, prev.transition_id + 1, prev.end_ns):
                yield run
                run = []
            elif not (torch.equal(row.path.pose, prev.next_path.pose) and torch.equal(row.path.progress, prev.next_path.progress)):
                raise ValueError("adjacent aligned labels disagree about their shared measured endpoint")
        run.append(row)
    if run:
        yield run


@torch.no_grad()
def build_critic_samples(episode: CriticEpisode, loaded_wm: LoadedWorldModel, *, wm_checkpoint_sha256: str,
                         task: ReturnTask, ranking: RankingConfig, batch_size: int) -> EpisodeSamples:
    wm = loaded_wm.model
    if episode.pose_source != "simulation" or episode.planner_updates != 0 or episode.wm_updates != 0:
        raise ValueError("critic pretraining requires frozen deployment Planner–Tracker simulation episodes")
    if episode.wm_checkpoint_sha256 != wm_checkpoint_sha256 or episode.policy_checkpoint_sha256 != loaded_wm.contract["source"]["checkpoint_sha256"]:
        raise ValueError("episode WM or Planner–Tracker source identity mismatch")
    if episode.outcome not in {"recording_cut", "terminated", "timeout", "done_unknown", "localization_failure", "reset"}:
        raise ValueError("unsupported episode ending; never assume a zero terminal continuation")
    if not episode.episode_id or type(batch_size) is not int or batch_size < 1 or ranking.dwell_steps > task.return_horizon_steps:
        raise ValueError("invalid episode id, encoding batch size, or dwell longer than return horizon")
    dt = wm.config.ctrl_dt
    device, dtype = wm.action_scale.device, wm.action_scale.dtype
    encoded, geometry, action, targets, outcomes, decision_ids = [], [], [], [], [], []
    covered_approaches = observed_crossings = 0
    for run in _fragments(episode, round(dt * 1e9)):
        n = len(run) - task.return_horizon_steps + 1
        if n < 1:
            errors = torch.cat([row.path.errors() for row in run] + [run[-1].next_path.errors()])
            observed_crossings += _crossings(errors[:, 0], ranking.crossing_deadband_m)
            continue
        for row in run:
            ref = row.path.reference.config
            if ref.preview_points != task.preview_points or ref.preview_spacing_m != task.preview_spacing_m:
                raise ValueError("capture reference preview layout differs from requested critic input")
        costs = torch.cat([tracking_step_cost(row.path, row.next_path.pose, dt, task.position_tolerance_m,
                                              task.heading_tolerance_rad).reshape(1) for row in run])
        targets.append(discounted_returns(costs, gamma=task.gamma, horizon=task.return_horizon_steps))
        geom = torch.cat([critic_geometry(row.path) for row in run])
        geometry.append(geom[:n].clone())
        errors = torch.cat((geom[:, :2], run[-1].next_path.errors()))
        covered_approaches += int(_approaching(errors[:n, 0], ranking).sum())
        observed_crossings += _crossings(errors[:, 0], ranking.crossing_deadband_m)
        progress = torch.cat([row.path.progress for row in run] + [run[-1].next_path.progress])
        outcomes.append(approach_outcomes(errors, progress, task.return_horizon_steps, ranking))
        action.append(torch.cat([row.env_action for row in run[:n]]))
        decision_ids.extend(row.transition_id for row in run[:n])
        for offset in range(0, n, batch_size):
            queries = [s.current for s in run[offset:min(offset + batch_size, n)]]
            def batch(field, tensor_dtype=dtype):
                return torch.cat([getattr(q, field) for q in queries]).to(device=device, dtype=tensor_dtype)
            obs = batch("observation_history")
            if obs.shape[1] != loaded_wm.contract["data"]["history_length"]:
                raise ValueError("captured history length differs from the WM source contract")
            valid = torch.cat([q.history_valid_mask for q in queries]).to(device)
            if valid.dtype != torch.bool or valid.shape != obs.shape[:2] or not valid[:, -1].all() or (valid[:, :-1] & ~valid[:, 1:]).any():
                raise ValueError("invalid causal observation history at supervised decision")
            encoded.append(wm.encode_history(obs, batch("previous_env_actions"), valid,
                                             ego_motion=batch("ego_motion"), ego_valid=batch("ego_valid", torch.bool),
                                             ego_age_s=batch("ego_age_s")).feature().cpu())
    # Payload coverage is measured at supervised decisions, not inferred from a configured schedule.
    events = episode.provenance["payload_events"]
    loads = set()
    if decision_ids and events:
        which = np.searchsorted([e["transition_id"] for e in events], decision_ids, side="right") - 1
        for k in np.unique(which[which >= 0]):
            event = events[k]
            mass = float(event["added_mass_kg"]) if event["active"] else 0.
            if not math.isfinite(mass) or mass < 0:
                raise ValueError("invalid observed payload mass")
            loads.add(mass)
    width = 2 + 5 * task.preview_points
    def join(parts, shape, dt=dtype):
        return torch.cat(parts).to(dtype=dt) if parts else torch.empty(shape, dtype=dt)
    labels = join(outcomes, (0,), torch.long)
    evidence = {"episode_id": episode.episode_id, "ending": episode.outcome, "aligned_steps": len(episode.samples),
                "covered_approach_decisions": covered_approaches, "observed_crossing_events": observed_crossings,
                "examples": len(labels), "settled_approaches": int((labels == SETTLED).sum()),
                "crossing_approaches": int((labels == CROSSED).sum()), "observed_loads_kg": sorted(loads)}
    return EpisodeSamples(join(encoded, (0, wm.feature_dim)), join(geometry, (0, width)), join(action, (0, 29)),
                          join(targets, (0,)), labels, evidence)


def ranking_evidence(episodes: Sequence[EpisodeSamples], scores: Sequence[torch.Tensor], cfg: RankingConfig) -> dict[str, Any]:
    """One closest signed-offset comparison per distinct ordered episode pair, chosen without Q or cost."""
    if len(scores) != len(episodes) or any(q.shape != (len(e.target), 2) or not q.isfinite().all()
                                            for q, e in zip(scores, episodes)):
        raise ValueError("ranking requires two finite held-out predictions for every measured return")
    crossing, settled = [], []
    for ep in episodes:
        lateral = ep.geometry[:, 0].numpy()
        def ordered(label):
            rows = np.flatnonzero(ep.outcome.numpy() == label)
            return rows[np.argsort(lateral[rows], kind="stable")]
        crossing.append(ordered(CROSSED))
        settled.append(ordered(SETTLED))
    correct = torch.zeros(2, dtype=torch.int64)
    matched = qualified = 0
    for i, cross in enumerate(crossing):
        x = episodes[i].geometry[cross, 0].numpy()
        if not len(x):
            continue
        for j, hold in enumerate(settled):
            if i == j or not len(hold):
                continue
            y = episodes[j].geometry[hold, 0].numpy()
            idx = np.searchsorted(y, x)
            lo, hi = np.maximum(idx - 1, 0), np.minimum(idx, len(y) - 1)
            nearest = np.where(abs(x - y[lo]) <= abs(x - y[hi]), lo, hi)
            dist = abs(x - y[nearest])
            k = int(np.argmin(dist))
            if dist[k] > cfg.lateral_match_m:
                continue
            a, b = int(cross[k]), int(hold[nearest[k]])
            matched += 1
            if episodes[i].target[a] > episodes[j].target[b]:
                qualified += 1
                correct += (scores[i][a] > scores[j][b]).long()
    accuracy = (correct.double() / qualified).tolist() if qualified else [0., 0.]
    return {"matched_episode_pairs": matched, "ranking_pairs": qualified, "ranking_accuracy": accuracy,
            "eligible": qualified >= cfg.minimum_pairs and min(accuracy) >= cfg.minimum_accuracy}


def train_planner_critics(cfg: DictConfig | Mapping[str, Any], *, root_dir: str | Path) -> dict[str, Any]:
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True) if OmegaConf.is_config(cfg) else dict(cfg)
    task, ranking = ReturnTask(**cfg["task"]), RankingConfig(**cfg["ranking"])
    train = cfg["training"]
    if not all(type(train[k]) is int and train[k] > 0 for k in ("batch_size", "updates", "hidden_dim")) or not 0 < train["learning_rate"] < math.inf:
        raise ValueError("invalid critic optimizer, width or update budget")
    def resolve(path):
        return (Path(root_dir) / Path(path).expanduser()).resolve()
    target, wm_path = resolve(cfg["output_checkpoint_path"]), resolve(cfg["wm_checkpoint_path"])
    if target.exists():
        raise FileExistsError(f"refusing to replace existing critic artifact: {target}")
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    loaded = load_world_model(wm_path, device=device)
    loaded.model.requires_grad_(False)
    digest = file_sha256(wm_path)
    seen = set()
    def split(key):
        files = cfg["data"][key]
        if not isinstance(files, (list, tuple)) or not files:
            raise ValueError(f"{key} requires a nonempty explicit list of closed-loop episode files")
        result = []
        for filename in files:
            episode = load_critic_episode(resolve(filename))
            if episode.episode_id in seen:
                raise ValueError(f"duplicate episode identity within or across data splits: {episode.episode_id}")
            seen.add(episode.episode_id)
            result.append(build_critic_samples(episode, loaded, wm_checkpoint_sha256=digest, task=task,
                                               ranking=ranking, batch_size=train["batch_size"]))
        if not any(len(ep.target) for ep in result):
            raise ValueError(f"{key} has no contiguous complete return windows of {task.return_horizon_steps} steps")
        return result
    training, validation = split("train_files"), split("validation_files")
    loads = {m for ep in training for m in ep.evidence["observed_loads_kg"]}
    if len(loads) < 2 or not all(any(ep.evidence[field] for ep in training) for field in ("settled_approaches", "crossing_approaches")):
        raise ValueError("training requires observed multiple loads and both settled and crossing approaches")
    critic = TwinCostCritic(loaded.model.feature_dim, 2 + 5 * task.preview_points, hidden_dim=train["hidden_dim"]).to(loaded.model.action_scale)
    optimizer = torch.optim.Adam(critic.parameters(), lr=train["learning_rate"])
    evidence = [ep.evidence for ep in training]
    latent, geometry, action, returns = (torch.cat([getattr(ep, k) for ep in training]) for k in ("latent", "geometry", "action", "target"))
    del training
    critic.train()
    for _ in range(train["updates"]):
        idx = torch.randint(len(returns), (train["batch_size"],))
        prediction = critic(latent[idx].to(device), geometry[idx].to(device), action[idx].to(device))
        loss = (prediction - returns[idx, None].to(device)).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite full-head regression loss; refusing export")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    critic.eval()
    scores = []
    with torch.no_grad():
        for ep in validation:
            chunks = []
            for i in range(0, len(ep.target), train["batch_size"]):
                s = slice(i, i + train["batch_size"])
                chunks.append(critic(ep.latent[s].to(device), ep.geometry[s].to(device), ep.action[s].to(device)).cpu())
            scores.append(torch.cat(chunks) if chunks else ep.target.new_empty((0, 2)))
    report = ranking_evidence(validation, scores, ranking)
    errors = torch.cat([(q - ep.target[:, None]).double() for ep, q in zip(validation, scores)])
    report.update({"return_horizon_steps": task.return_horizon_steps, "omitted_discount_multiplier": task.gamma ** task.return_horizon_steps,
                   "validation_examples": len(errors), "validation_rmse": errors.square().mean(0).sqrt().tolist(),
                   "training_examples": len(returns), "training_updates": train["updates"], "seed": cfg["seed"],
                   "eligibility_thresholds": asdict(ranking), "training_episodes": evidence,
                   "validation_episodes": [ep.evidence for ep in validation]})
    if report["eligible"]:
        save_pretrained_critic(target, critic, loaded, gamma=task.gamma, position_tolerance_m=task.position_tolerance_m,
                               heading_tolerance_rad=task.heading_tolerance_rad, preview_points=task.preview_points,
                               preview_spacing_m=task.preview_spacing_m, validation=report)
    return {**report, "checkpoint": str(target) if report["eligible"] else None}
