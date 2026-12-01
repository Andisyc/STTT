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
from .critic_data import CriticEpisode, episode_family_id, load_critic_episode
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
    minimum_pairs: int
    minimum_accuracy: float

    def __post_init__(self):
        if not (0 < self.crossing_deadband_m <= self.settled_lateral_m < self.near_line_m < math.inf):
            raise ValueError("invalid deadband, settlement or near-line threshold")
        if not all(0 < v < math.inf for v in (self.settled_heading_rad, self.minimum_dwell_progress_m)):
            raise ValueError("invalid heading or progress threshold")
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
    transition_ids: torch.Tensor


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
    if "critic_branch" in episode.provenance:
        evidence["critic_branch"] = episode.provenance["critic_branch"]
    return EpisodeSamples(join(encoded, (0, wm.feature_dim)), join(geometry, (0, width)), join(action, (0, 29)),
                          join(targets, (0,)), labels, evidence, torch.tensor(decision_ids, dtype=torch.long))


def _fork_row(ep: EpisodeSamples, decision: int) -> int | None:
    index = int(torch.searchsorted(ep.transition_ids, decision))
    return index if index < len(ep.target) and ep.transition_ids[index] == decision else None


def _share_fork_latents(episodes: Sequence[EpisodeSamples]) -> None:
    """The WM posterior is sampled even in eval mode. Vary only the executed action at a verified fork."""
    draws: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for ep in episodes:
        receipt = ep.evidence.get("critic_branch")
        if receipt is None:
            continue
        decision = receipt["decision_transition_id"]
        index = _fork_row(ep, decision)
        if index is None:
            continue
        key = (receipt["origin_id"], decision)
        if key not in draws:
            draws[key] = (ep.latent[index], ep.geometry[index])
        else:
            latent, geometry = draws[key]
            if not torch.equal(geometry, ep.geometry[index]):
                raise ValueError("same physical fork has inconsistent measured critic geometry")
            ep.latent[index].copy_(latent)


def qualified_fork_pairs(episodes: Sequence[EpisodeSamples]):
    """Indices of measured continue/reduce alternatives; independent of any Critic prediction."""
    origins: dict[str, list[int]] = {}
    unpaired = 0
    for i, ep in enumerate(episodes):
        if not ep.target.isfinite().all():
            raise ValueError("fork evidence requires finite measured returns")
        receipt = ep.evidence.get("critic_branch")
        if receipt is None:
            unpaired += 1
        else:
            origins.setdefault(receipt["origin_id"], []).append(i)

    excluded = dict(missing_branch=0, ambiguous_branch=0, decision_mismatch=0,
                    incomplete_window=0, same_env_action=0, indistinguishable_return=0)
    matched = 0
    pairs = []
    for indices in origins.values():
        if len(indices) == 1:
            excluded["missing_branch"] += 1
            continue
        branches = {episodes[i].evidence["critic_branch"]["branch"]: i for i in indices}
        if len(indices) != 2 or branches.keys() != {"continue_turn", "reduce_turn"}:
            # Never choose between repeated realizations using the targets or predictions.
            excluded["ambiguous_branch"] += 1
            continue
        i, j = branches["continue_turn"], branches["reduce_turn"]
        a, b = episodes[i], episodes[j]
        decision = a.evidence["critic_branch"]["decision_transition_id"]
        if decision != b.evidence["critic_branch"]["decision_transition_id"]:
            excluded["decision_mismatch"] += 1
            continue
        matched += 1
        ia, ib = _fork_row(a, decision), _fork_row(b, decision)
        if ia is None or ib is None:
            excluded["incomplete_window"] += 1
            continue
        if not (torch.equal(a.latent[ia], b.latent[ib]) and torch.equal(a.geometry[ia], b.geometry[ib])):
            raise ValueError("fork predictions must use the same WM draw and measured critic geometry")
        if torch.allclose(a.action[ia], b.action[ib]):
            excluded["same_env_action"] += 1
            continue
        ca, cb = float(a.target[ia]), float(b.target[ib])
        if math.isclose(ca, cb, rel_tol=1e-5, abs_tol=1e-8):
            excluded["indistinguishable_return"] += 1
            continue
        pairs.append((i, ia, j, ib, "continue_turn" if ca < cb else "reduce_turn"))
    return pairs, {"matched_episode_pairs": matched, "ranking_pairs": len(pairs),
                   "ranking_exclusions": excluded, "unpaired_episodes": unpaired}


def ranking_evidence(episodes: Sequence[EpisodeSamples], scores: Sequence[torch.Tensor], cfg: RankingConfig) -> dict[str, Any]:
    """One vote per physical fork, comparing both heads with the measured cost ordering."""
    if len(scores) != len(episodes) or any(q.shape != (len(e.target), 2) or not q.isfinite().all()
                                            for q, e in zip(scores, episodes)):
        raise ValueError("ranking requires two finite held-out predictions for every finite measured return")
    pairs, report = qualified_fork_pairs(episodes)
    correct = {b: torch.zeros(2, dtype=torch.int64) for b in ("continue_turn", "reduce_turn")}
    counts = dict.fromkeys(correct, 0)
    for i, ia, j, ib, winner in pairs:
        a, b = scores[i][ia], scores[j][ib]
        correct[winner] += (a < b if winner == "continue_turn" else b < a).long().cpu()
        counts[winner] += 1
    n = len(pairs)
    accuracy = (sum(correct.values()).double() / n).tolist() if n else [0., 0.]
    return {**report, "ranking_protocol": "same_origin_decision_env_action_measured_return_v1",
            "ranking_accuracy": accuracy,
            "by_lower_cost_action": {b: {"pairs": count, "correct_by_head": correct[b].tolist(),
                                          "always_choose_accuracy": count / n if n else None}
                                     for b, count in counts.items()},
            "eligible": n >= cfg.minimum_pairs and min(accuracy) >= cfg.minimum_accuracy}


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
    group_splits: dict[tuple[str, str], str] = {}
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
            groups = [("episode family", episode_family_id(episode))]
            receipt = episode.provenance.get("critic_branch")
            if receipt is not None:
                groups.append(("physical origin", receipt["origin_id"]))
            for kind, identity in groups:
                if group_splits.setdefault((kind, identity), key) != key:
                    raise ValueError(f"{kind} shared across data splits: {identity}")
            result.append(build_critic_samples(episode, loaded, wm_checkpoint_sha256=digest, task=task,
                                               ranking=ranking, batch_size=train["batch_size"]))
        if key == "train_files" and not any(len(ep.target) for ep in result):
            raise ValueError(f"{key} has no contiguous complete return windows of {task.return_horizon_steps} steps")
        _share_fork_latents(result)
        return result
    training, validation = split("train_files"), split("validation_files")
    if not all(any(ep.evidence[field] for ep in training) for field in ("settled_approaches", "crossing_approaches")):
        raise ValueError("training requires both measured settled and crossing approaches")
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
                   "validation_examples": len(errors), "validation_rmse": errors.square().mean(0).sqrt().tolist() if len(errors) else None,
                   "training_examples": len(returns), "training_updates": train["updates"], "seed": cfg["seed"],
                   "eligibility_thresholds": asdict(ranking), "training_episodes": evidence,
                   "validation_episodes": [ep.evidence for ep in validation]})
    if report["eligible"]:
        save_pretrained_critic(target, critic, loaded, gamma=task.gamma, position_tolerance_m=task.position_tolerance_m,
                               heading_tolerance_rad=task.heading_tolerance_rad, preview_points=task.preview_points,
                               preview_spacing_m=task.preview_spacing_m, validation=report)
    return {**report, "checkpoint": str(target) if report["eligible"] else None}
