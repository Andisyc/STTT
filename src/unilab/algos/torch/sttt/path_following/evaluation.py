"""Finite same-condition evaluation; truth is a score channel, never an estimator input."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from unilab.algos.torch.sttt.geometry import quat_to_mat
from unilab.algos.torch.sttt.path_following.contract import _integer
from unilab.algos.torch.sttt.path_following.critic_capture import validate_trigger
from unilab.algos.torch.sttt.path_following.critic_capture_coverage import measure_fork_approach
from unilab.algos.torch.sttt.path_following.critic_data import load_critic_episode
from unilab.algos.torch.sttt.path_following.critic_pretraining import _fragments
from unilab.algos.torch.sttt.path_following.critic_replenishment import classify_approach
from unilab.algos.torch.sttt.path_following.evaluation_metrics import PathFollowingMetrics, PathFollowingThresholds
from unilab.algos.torch.sttt.path_following.horizon_scoring import score_horizon_prefixes
from unilab.algos.torch.sttt.path_following.reference import FixedStraightPath
from unilab.algos.torch.sttt.path_following.runtime import PathFollowingController
from unilab.algos.torch.sttt.pose_data import TimedPelvisPose
from unilab.visualization.playback_distill_sessions import create_fada_playback_session
from unilab.visualization.playback_sessions import RslRlPlaybackConfig

_LATENT_MODES = {"latent_wm", "latent_wm_frozen"}
_PLANNER_MODES = {"planner_wm_frozen", "planner_wm_only", "planner_wm_online", "planner_wm_action", "planner_wm_critic"}
_WM_MODES = _LATENT_MODES | _PLANNER_MODES
_MODES = {"nominal", "oat", "oat_path"} | _WM_MODES
_CONDITIONS = {"clean", "delayed_payload"}
_HEADER = (
    "timestamp_ns", "elapsed_s", "completed_step", "valid", "x_m", "y_m", "z_m",
    "ey_m", "epsi_rad", "forward_position_m", "payload_active", "payload_attached_this_step",
    "payload_event_start_ns", "payload_added_mass_kg",
)
_BRANCHES = ("continue_turn", "reduce_turn")
_APPROACH = ("yaw_rate_rad_s", "approach_start_step", "decision_step")
_GEOMETRY = ("initial_lateral_m", "initial_heading_rad")


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True, enum_to_str=True)
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _publish(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_plain(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _file_identity(path: str | Path) -> dict[str, str]:
    path = Path(path).expanduser().resolve()
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _truth(env: Any) -> TimedPelvisPose:
    timestamp = _integer(env.get_sim_time_ns(), "evaluation physical timestamp")
    position = np.asarray(env.get_base_pos(), dtype=np.float64)
    quaternion = np.asarray(env.get_base_quat(), dtype=np.float64)
    if position.shape != (1, 3) or quaternion.shape != (1, 4) or not np.isfinite(position).all() or not np.isfinite(quaternion).all() or not np.allclose(np.linalg.norm(quaternion, axis=1), 1., atol=1e-5, rtol=0):
        raise ValueError("evaluation requires finite single-env truth and unit wxyz quaternions")
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_mat(torch.from_numpy(quaternion))[0].numpy()
    matrix[:3, 3] = position[0]
    # This identity belongs only to the non-reset evaluation episode, not SLAM.
    return TimedPelvisPose(0, 0, timestamp, matrix, True, (timestamp, timestamp), "evaluation_world")


def _payload(info: Mapping[str, Any]) -> tuple[bool, bool, float]:
    names = ("runtime_payload_active", "runtime_payload_attached_this_step", "runtime_payload_added_mass_kg")
    if any(name not in info for name in names):
        raise ValueError("evaluation requires actual runtime payload truth fields, even when disabled")
    active, event, mass = (np.asarray(info[name]) for name in names)
    if active.shape != (1,) or event.shape != (1,) or mass.shape != (1,) or active.dtype != np.bool_ or event.dtype != np.bool_ or not np.isfinite(mass).all() or mass[0] < 0:
        raise ValueError("invalid per-environment payload truth")
    if bool(event[0]) and (not bool(active[0]) or mass[0] <= 0):
        raise ValueError("payload attachment event lacks active positive added mass")
    return bool(active[0]), bool(event[0]), float(mass[0])


class _RuntimeEvidence:
    """Keep arrivals, but count each represented measurement only once."""
    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.last_timestamp: dict[int, int] = {}
        self.records = self.steps = self.covered_steps = self.unique = 0
        self.age_sum = self.age_max = 0
        self.latest: dict[str, Any] = {}
        self.update_count = self.saturation_count = 0
        self.update_seconds = self.update_max_seconds = 0.
        self.saturation_sum = self.saturation_max = 0.

    def drain(self, controller: Any, arrival_ns: int | None) -> None:
        if not isinstance(controller, PathFollowingController):
            return
        for record in controller.drain_trace():
            row = dict(record)
            row["arrival_timestamp_ns"] = arrival_ns
            new_measurement = False
            if record["event"] == "step":
                self.steps += 1
                timestamp, sequence = record["measurement_timestamp_ns"], record["sequence_id"]
                if timestamp is not None:
                    self.covered_steps += 1
                    if timestamp > self.last_timestamp.get(sequence, -1):
                        self.last_timestamp[sequence] = timestamp
                        self.unique += 1
                        age = int(record["observation_age_ns"])
                        self.age_sum += age
                        self.age_max = max(self.age_max, age)
                        new_measurement = True
                self.latest.update(record)
                elapsed = record.get("online_update_elapsed_s")
                if elapsed is not None:
                    self.update_count += 1
                    self.update_seconds += elapsed
                    self.update_max_seconds = max(self.update_max_seconds, elapsed)
                saturation = record.get("residual_saturation_fraction")
                if saturation is not None:
                    self.saturation_count += 1
                    self.saturation_sum += saturation
                    self.saturation_max = max(self.saturation_max, saturation)
            elif record["event"] == "learning_complete":
                self.latest.update({key: record[key] for key in ("a_updates", "context_updates", "b_updates", "wm_updates", "planner_updates", "critic_updates") if key in record})
            row["new_measurement"] = new_measurement
            self.handle.write(json.dumps(_plain(row), allow_nan=False) + "\n")
            self.records += 1

    def summary(self, enabled: bool) -> dict[str, Any]:
        result = {
            "enabled": enabled, "records": self.records, "control_records": self.steps,
            "paired_control_fraction": self.covered_steps / self.steps if self.steps else None,
            "unique_measurements": self.unique,
            "unique_mean_age_s": self.age_sum / self.unique / 1e9 if self.unique else None,
            "unique_max_age_s": self.age_max / 1e9 if self.unique else None,
            "a_updates": self.latest.get("a_updates"), "b_updates": self.latest.get("b_updates"),
            "context_updates": self.latest.get("context_updates"),
            "wm_updates": self.latest.get("wm_updates"), "planner_updates": self.latest.get("planner_updates"),
            "critic_updates": self.latest.get("critic_updates"),
            "dropped_windows": self.latest.get("dropped_windows", {}),
            "expired_queries": self.latest.get("expired_queries"),
        }
        if self.update_count:
            result["online_walltime"] = {
                "update_count": self.update_count, "total_s": self.update_seconds,
                "mean_s": self.update_seconds / self.update_count, "max_s": self.update_max_seconds,
            }
        if self.saturation_count:
            result["residual_saturation"] = {
                "control_records": self.saturation_count,
                "mean_fraction": self.saturation_sum / self.saturation_count, "max_fraction": self.saturation_max,
            }
        return result


def _capture_variants(program: Any) -> list[tuple[str, dict, dict | None]]:
    if program is None:
        return [("", {}, None)]
    if (not isinstance(program, dict) or set(program) - {"source_command_bounds", "trigger"} !=
            {"cases", "near_line_m", "return_horizon_steps"}):
        raise ValueError("critic_capture requires cases, near_line_m and return_horizon_steps")
    cases, radius, horizon = program["cases"], program["near_line_m"], program["return_horizon_steps"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("critic_capture.cases must be a nonempty list")
    if type(radius) not in (int, float) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("critic_capture.near_line_m must be positive and finite")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("critic_capture.return_horizon_steps must be a positive integer")
    variants = []
    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) != set(_APPROACH + _GEOMETRY):
            raise ValueError(f"critic_capture case {index} requires exactly {_APPROACH + _GEOMETRY}")
        if any(type(case[k]) not in (int, float) or not math.isfinite(case[k]) for k in ("yaw_rate_rad_s", *_GEOMETRY)):
            raise ValueError("critic_capture case yaw and initial geometry must be finite")
        if not case["yaw_rate_rad_s"] or _integer(case["approach_start_step"], "approach_start_step") >= _integer(case["decision_step"], "decision_step"):
            raise ValueError("critic_capture requires nonzero signed yaw and an approach before the decision")
        identity = tuple(case[k] for k in _APPROACH + _GEOMETRY)
        if identity in seen:
            raise ValueError("critic_capture cases must be unique")
        seen.add(identity)
        shared = {k: case[k] for k in _APPROACH}
        if "trigger" in program:
            trigger = program["trigger"]
            validate_trigger(trigger, case["approach_start_step"], case["decision_step"], radius, case["yaw_rate_rad_s"])
            shared["trigger"] = trigger
        if "source_command_bounds" in program:
            shared["source_command_bounds"] = program["source_command_bounds"]
        geometry = {k: case[k] for k in _GEOMETRY}
        for branch in _BRANCHES:
            variants.append((f"__case_{index}__{branch}", geometry, dict(shared, branch=branch, near_line_m=radius)))
    return variants


def _receipt_decision(runtime: DictConfig, receipt: Any) -> int:
    trigger = runtime.get("trigger")
    first, last = (trigger.first_step, trigger.last_step) if trigger is not None else (runtime.decision_step,) * 2
    if (not isinstance(receipt, dict) or set(receipt) != {"branch", "decision_transition_id", "origin_id"}
            or receipt["branch"] != runtime.branch or type(receipt["decision_transition_id"]) is not int
            or not first <= receipt["decision_transition_id"] <= last or not isinstance(receipt["origin_id"], str)
            or len(receipt["origin_id"]) != 64 or any(c not in "0123456789abcdef" for c in receipt["origin_id"])):
        raise ValueError("missing or invalid physical critic branch receipt")
    return receipt["decision_transition_id"]


def _capture_evidence(path: Path, runtime: DictConfig, receipt: Any, horizon: int) -> dict:
    """Use only rows sealed by the actual session, not the injected command or expected origin."""
    decision = _receipt_decision(runtime, receipt)
    episode = load_critic_episode(path)
    if episode.provenance.get("critic_branch") != receipt or episode.outcome != "recording_cut":
        raise ValueError("archived critic branch receipt or recording outcome differs from the session")
    if any(event["active"] for event in episode.provenance["payload_events"]):
        raise ValueError("critic branch capture observed an active payload")
    # Each archived interval already has a real successor query. Require a full contiguous return.
    rows = [r for r in episode.samples if decision <= r.transition_id < decision + horizon]
    dt_ns = round(episode.provenance["ctrl_dt"] * 1e9)
    trigger = runtime.get("trigger")
    if trigger is not None:
        dt = episode.provenance["ctrl_dt"]
        lag = max(1, round(.1 / dt))
        for fragment in _fragments(episode, dt_ns):
            index = decision - fragment[0].transition_id
            if lag <= index < len(fragment):
                errors = torch.cat([row.path.errors() for row in fragment[index - lag:index + 1]])
                approach = measure_fork_approach(errors, lag, dt)
                if classify_approach(approach["lateral_m"], approach["inward_m_s"], trigger) == trigger.scenario:
                    break
        else:
            raise ValueError("archived pre-action measurements do not support the critic trigger")
    if (len(rows) != horizon or any(r.transition_id != decision + i or abs(r.end_ns - r.start_ns - dt_ns) > 1
                                    or i and r.start_ns != rows[i - 1].end_ns for i, r in enumerate(rows))):
        raise ValueError("critic fork lacks a contiguous measured return and real successor")
    action = rows[0].env_action
    if action.shape != (1, 29) or not torch.isfinite(action).all():
        raise ValueError("invalid physical ENV action at the critic fork")
    return {"critic_branch": receipt, "decision_env_action": action[0].tolist()}


def _validate_pair(first: dict, second: dict, origins: set[str]) -> None:
    a, b = first["critic_branch"], second["critic_branch"]
    if ((a["branch"], b["branch"]) != _BRANCHES or a["decision_transition_id"] != b["decision_transition_id"]
            or a["origin_id"] != b["origin_id"]):
        raise ValueError("critic branches do not share one measured predecision origin")
    if first["decision_env_action"] == second["decision_env_action"]:
        raise ValueError("critic branches executed the same physical ENV action")
    if a["origin_id"] in origins:
        raise ValueError("critic capture repeated a physical origin across scenarios or seeds")
    origins.add(a["origin_id"])


def _run_episode(
    playback_cfg: DictConfig, *, mode: str, condition: str, seed: int, duration_s: float,
    thresholds: PathFollowingThresholds, output: Path, root: Path, device: str,
    playback_deps: Mapping[str, Any] | None, return_horizon_steps: int | None = None,
) -> dict[str, Any]:
    output.mkdir()
    source: dict[str, Any] = {
        "format": "sttt_path_following_evaluation", "schema_version": 1,
        "mode": mode, "condition": condition, "seed": seed, "requested_duration_s": duration_s,
        "thresholds": asdict(thresholds), "playback_config": _plain(playback_cfg),
        "evaluation_pose_source": "simulation_ground_truth_score_only",
        "controller_pose_source": OmegaConf.select(playback_cfg, "path_following.pose.odometry_source", default=None),
        "policy": _file_identity(playback_cfg.training.play_checkpoint_path),
        "profile": (_file_identity(playback_cfg.official_playback.profile_path)
                    if playback_cfg.official_playback.profile_path else {"source": "checkpoint.runtime_config.source_profile"}),
        "response": _file_identity(playback_cfg.path_following.checkpoint_path) if mode == "oat_path" else None,
        "world_model": _file_identity(playback_cfg.path_following.checkpoint_path) if mode in _WM_MODES else None,
        "actor_critic": (_file_identity(playback_cfg.path_following.pretrained_actor_checkpoint)
                         if mode in _LATENT_MODES and playback_cfg.path_following.pretrained_actor_checkpoint else None),
        "planner_critic": (_file_identity(playback_cfg.path_following.critic_checkpoint_path)
                           if mode == "planner_wm_critic" else None),
    }
    _publish(output / "source.json", source)
    metrics = PathFollowingMetrics(thresholds)
    post_payload: PathFollowingMetrics | None = None
    session = None
    reference = None
    initial_timestamp: int | None = None
    previous_timestamp: int | None = None
    previous_errors: np.ndarray | None = None
    previous_progress: float | None = None
    attach_time_ns: int | None = None
    completed_steps = 0
    receipt = None
    capture = playback_cfg.path_following.critic_capture if return_horizon_steps is not None else None
    trigger = capture.get("trigger") if capture is not None else None
    reason, failure, close_failure = "error", None, None
    evidence = None
    with (output / "trajectory.csv").open("w", newline="", buffering=1) as trajectory, (output / "runtime.jsonl").open("w", buffering=1) as runtime_file:
        writer = csv.DictWriter(trajectory, fieldnames=_HEADER)
        writer.writeheader()
        evidence = _RuntimeEvidence(runtime_file)

        def observe_truth(*, completed: bool, interval_start_ns: int | None = None) -> None:
            nonlocal previous_timestamp, previous_errors, previous_progress, attach_time_ns, post_payload
            assert session is not None and reference is not None and initial_timestamp is not None
            try:
                pose = _truth(session.env)
            except Exception:
                timestamp = _integer(session.env.get_sim_time_ns(), "missing-truth timestamp")
                if previous_timestamp is not None and timestamp > previous_timestamp:
                    metrics.observe(timestamp, None, None)
                    if post_payload is not None:
                        post_payload.observe(timestamp, None, None)
                    writer.writerow({"timestamp_ns": timestamp, "elapsed_s": (timestamp - initial_timestamp) / 1e9,
                                     "completed_step": completed, "valid": False})
                    previous_timestamp, previous_errors, previous_progress = timestamp, None, None
                raise
            if previous_timestamp is not None and pose.timestamp_ns <= previous_timestamp:
                raise ValueError("evaluation physical time failed to advance; resetting cannot extend an episode")
            errors = reference.errors(pose)
            assert pose.navigation_from_pelvis is not None
            dx, dy = pose.navigation_from_pelvis[:2, 3] - np.asarray(reference.origin_xy)
            progress = float(math.cos(reference.heading_rad) * dx + math.sin(reference.heading_rad) * dy)
            active, attached, mass = _payload(session.info)
            if trigger is not None and (active or attached):
                raise ValueError("critic branch capture observed an active payload")
            event_time = None
            if attached:
                if interval_start_ns is None or attach_time_ns is not None:
                    raise ValueError("payload event must belong to exactly one executed interval")
                event_time = interval_start_ns
                attach_time_ns = event_time
                post_payload = PathFollowingMetrics(thresholds)
                assert previous_errors is not None and previous_progress is not None
                post_payload.observe(event_time, previous_errors, previous_progress)
            metrics.observe(pose.timestamp_ns, errors, progress)
            if post_payload is not None:
                post_payload.observe(pose.timestamp_ns, errors, progress)
            writer.writerow({
                "timestamp_ns": pose.timestamp_ns, "elapsed_s": (pose.timestamp_ns - initial_timestamp) / 1e9,
                "completed_step": completed, "valid": True,
                "x_m": float(pose.navigation_from_pelvis[0, 3]), "y_m": float(pose.navigation_from_pelvis[1, 3]), "z_m": float(pose.navigation_from_pelvis[2, 3]),
                "ey_m": float(errors[0]), "epsi_rad": float(errors[1]), "forward_position_m": progress,
                "payload_active": active, "payload_attached_this_step": attached,
                "payload_event_start_ns": event_time, "payload_added_mass_kg": mass,
            })
            previous_timestamp, previous_errors, previous_progress = pose.timestamp_ns, errors, progress
            evidence.drain(session.controller, pose.timestamp_ns)

        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            playback = RslRlPlaybackConfig(
                task="G1WalkFlat", load_run="-1", checkpoint=None, action_mode="policy", policy_obs_mode="actor",
                algo_log_name="distill", log_root=None, num_envs=1,
                checkpoint_path=str(playback_cfg.training.play_checkpoint_path), keyboard=False,
            )
            session, _, resolved = create_fada_playback_session(
                playback_cfg=playback, cfg=playback_cfg, root_dir=root, device=device,
                deps=playback_deps, log=lambda message: None,
            )
            session.set_autoreset(False)
            session.reset()
            initial = _truth(session.env)
            reference = FixedStraightPath.from_initial_pose(initial)
            if mode in _PLANNER_MODES:
                trajectory = session.controller.updater.config.trajectory
                yaw, offset = reference.heading_rad, trajectory.initial_lateral_m
                reference = replace(reference,
                    origin_xy=(reference.origin_xy[0] + offset * math.sin(yaw),
                               reference.origin_xy[1] - offset * math.cos(yaw)),
                    heading_rad=yaw + trajectory.initial_heading_rad)
            initial_timestamp = initial.timestamp_ns
            dt = float(session.env.cfg.ctrl_dt)
            steps = round(duration_s / dt)
            if not math.isfinite(dt) or dt <= 0 or steps < 1 or not math.isclose(steps * dt, duration_s, rel_tol=0, abs_tol=1e-9):
                raise ValueError("evaluation duration must be a positive integer number of actual control periods")
            if capture is not None and steps < (trigger.last_step if trigger is not None else capture.decision_step) + return_horizon_steps + 1:
                raise ValueError("duration must leave a complete critic return and real successor after the fork")
            if resolved is None:
                raise ValueError("evaluation requires the actual resolved policy checkpoint")
            source["actual_policy"] = _file_identity(resolved)
            if source["actual_policy"]["sha256"] != source["policy"]["sha256"]:
                raise ValueError("resolved policy differs from the requested evaluation checkpoint")
            source["reference"] = asdict(reference)
            source["ctrl_dt"] = dt
            source["effective_conditions"] = {
                name: _plain(getattr(session.env.cfg, name))
                for name in ("commands", "runtime_payload", "domain_rand", "noise_config")
            }
            _publish(output / "source.json", source)
            observe_truth(completed=False)
            for _ in range(steps):
                start_ns = previous_timestamp
                session.step_once()
                completed_steps += 1
                observe_truth(completed=True, interval_start_ns=start_ns)
                state = session.env.state
                if bool(np.any(state.terminated)):
                    reason = "terminated"
                    break
                if bool(np.any(state.truncated)):
                    reason = "truncated"
                    break
                if capture is not None:
                    current = session.controller.critic_branch_receipt
                    if receipt is None and current is not None:
                        if _receipt_decision(capture, current) != completed_steps - 1:
                            raise ValueError("mistimed physical critic branch receipt")
                        receipt = dict(current)
                    elif receipt is not None and current != receipt:
                        raise ValueError("physical critic branch receipt changed after the fork")
                    if trigger is not None and receipt is None and completed_steps == trigger.last_step + 1:
                        reason = "trigger_missed"
                        break
            else:
                reason = "horizon"
        except (Exception, KeyboardInterrupt) as error:
            failure = {"type": type(error).__name__, "message": str(error)}
            reason = "error"
            if session is not None:
                # A post-step adaptation failure may still have advanced physics.
                # Preserve that final truth separately from a completed control step.
                try:
                    now = session.env.get_sim_time_ns()
                    if previous_timestamp is not None and now > previous_timestamp:
                        observe_truth(completed=False, interval_start_ns=previous_timestamp)
                    evidence.drain(session.controller, int(now))
                except Exception as evidence_error:
                    failure["final_evidence_error"] = str(evidence_error)
        finally:
            if session is not None:
                try:
                    session.close()
                    evidence.drain(session.controller, previous_timestamp)
                except Exception as error:
                    close_failure = {"type": type(error).__name__, "message": str(error)}
                    reason = "error"
    metric_summary = metrics.summary()
    post_summary = post_payload.summary() if post_payload is not None else None
    condition_observed = attach_time_ns is not None if condition == "delayed_payload" else attach_time_ns is None
    complete = reason == "horizon" and failure is None and close_failure is None and condition_observed
    branch_evidence = {}
    if complete and return_horizon_steps is not None:
        try:
            branch_evidence = _capture_evidence(Path(playback_cfg.path_following.critic_episode_path),
                playback_cfg.path_following.critic_capture, receipt, return_horizon_steps)
        except Exception as error:
            complete, reason = False, "error"
            failure = {"type": type(error).__name__, "message": str(error)}
    tracking_ok = metric_summary["tracking_state"] in ("maintained", "recovered")
    if condition == "delayed_payload":
        tracking_ok = tracking_ok and post_summary is not None and post_summary["tracking_state"] in ("maintained", "recovered")
    summary = {
        "mode": mode, "condition": condition, "seed": seed, "complete": complete,
        "horizon_reached": reason == "horizon",
        "stop_reason": reason, "error": failure, "close_error": close_failure,
        "completed_steps": completed_steps, "metrics": metric_summary, "post_payload_metrics": post_summary,
        "actual_payload_event_start_ns": attach_time_ns,
        "condition_observed": condition_observed,
        "tracking_success": complete and condition_observed and tracking_ok and metric_summary["progress_pass"],
        "runtime": evidence.summary(mode == "oat_path" or mode in _WM_MODES),
        **branch_evidence,
    }
    if mode in _LATENT_MODES:
        summary["risk_diagnostics"] = session.controller.risk_diagnostics() if session is not None else None
    _publish(output / "summary.json", summary)
    return summary


def run_path_following_evaluation(
    cfg: DictConfig, *, root_dir: str | Path | None = None, playback_deps: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run only the explicitly listed modes/conditions/seeds. Never called by smoke unless I/O is injected."""
    if not isinstance(cfg, DictConfig):
        raise TypeError("evaluation requires the independent Hydra configuration")
    expected = {"output_dir", "policy_checkpoint", "profile_path", "response_checkpoint", "pose_source", "device", "modes", "conditions", "seeds", "duration_s", "source_overrides", "thresholds"}
    latent_keys = {"world_model_checkpoint", "pretrained_actor_checkpoint", "latent_learning"}
    planner_keys = {"world_model_checkpoint", "planner_learning"}
    planner_options = {"critic_checkpoint_path", "capture_critic_episodes", "critic_capture", "horizon_scan_steps"}
    if (set(cfg) - planner_options) not in (expected, expected | latent_keys, expected | planner_keys, expected | latent_keys | planner_keys):
        raise ValueError("use an explicit response, latent or planner_wm evaluation configuration")
    raw_thresholds = OmegaConf.to_container(cfg.thresholds, resolve=True)
    if not isinstance(raw_thresholds, dict) or set(raw_thresholds) != set(PathFollowingThresholds.__dataclass_fields__):
        raise ValueError("provide all five explicit physical evaluation thresholds")
    thresholds = PathFollowingThresholds(
        lateral_tolerance_m=raw_thresholds["lateral_tolerance_m"], heading_tolerance_rad=raw_thresholds["heading_tolerance_rad"],
        dwell_s=raw_thresholds["dwell_s"], crossing_deadband_m=raw_thresholds["crossing_deadband_m"],
        minimum_forward_progress_m=raw_thresholds["minimum_forward_progress_m"],
    )
    duration = cfg.duration_s
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_s must be an explicit positive finite physical horizon")
    modes, conditions, seeds = list(cfg.modes), list(cfg.conditions), list(cfg.seeds)
    if not modes or not conditions or not seeds or len(set(modes)) != len(modes) or len(set(conditions)) != len(conditions) or len(set(seeds)) != len(seeds) or not set(modes) <= _MODES or not set(conditions) <= _CONDITIONS:
        raise ValueError("provide explicit unique modes, conditions and seeds; no automatic sweep is selected")
    program = _plain(cfg.get("critic_capture"))
    if program is not None and (cfg.get("capture_critic_episodes") is not True or modes != ["planner_wm_frozen"]
                                or conditions != ["clean"] or cfg.pose_source != "simulation"):
        raise ValueError("paired critic_capture requires clean frozen Planner/WM training capture with simulation truth")
    variants = _capture_variants(program)
    latent_learning = None
    if set(modes) & _LATENT_MODES:
        if not latent_keys <= set(cfg):
            raise ValueError("latent modes require world_model_checkpoint and latent_learning")
        latent_learning = _plain(cfg.latent_learning)
        if not isinstance(latent_learning, dict) or set(latent_learning) != {"online"} or not isinstance(latent_learning["online"], dict):
            raise ValueError("latent_learning requires online WM/context overrides")
        from unilab.algos.torch.sttt.world_model.online import LatentOnlineConfig
        LatentOnlineConfig.from_mapping(latent_learning["online"])
    planner_learning = None
    if set(modes) & _PLANNER_MODES:
        if not planner_keys <= set(cfg):
            raise ValueError("Planner modes require world_model_checkpoint and planner_learning")
        planner_learning = _plain(cfg.planner_learning)
        if not isinstance(planner_learning, dict) or set(planner_learning) != {"online"}:
            raise ValueError("planner_learning requires online dual LoRA overrides")
        from unilab.algos.torch.sttt.world_model.planner_online import PlannerOnlineConfig
        planner_config = PlannerOnlineConfig.from_mapping(planner_learning["online"])
        if planner_config.trajectory.kind != "straight":
            raise ValueError("this evaluator scores a straight path; select a straight reference")
    scan = tuple(cfg.get("horizon_scan_steps", ()))
    if any(type(h) is not int or h < 1 for h in scan) or len(set(scan)) != len(scan):
        raise ValueError("horizon_scan_steps must contain unique positive control-step counts")
    capture = cfg.get("capture_critic_episodes", False)
    if type(capture) is not bool or (capture and modes != ["planner_wm_frozen"]):
        raise ValueError("Critic training capture requires explicitly frozen Planner/WM episodes")
    for seed in seeds:
        if _integer(seed, "seed") >= 2**32:
            raise ValueError("evaluation seed must be less than 2**32")
    if cfg.pose_source not in ("simulation", "cuvslam"):
        raise ValueError("pose_source must explicitly select simulation or cuvslam")
    root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[6]
    def resolve(value: Any) -> Path:
        if not value:
            raise ValueError("output, policy and source-profile paths must be explicit; oat_path requires B and latent modes require WM")
        path = Path(str(value)).expanduser()
        return (path if path.is_absolute() else root / path).resolve()
    policy = resolve(cfg.policy_checkpoint)
    profile = resolve(cfg.profile_path) if cfg.profile_path else None
    _file_identity(policy)
    if profile is not None:
        _file_identity(profile)
    else:
        from unilab.algos.torch.distill.fada.legacy_deployment import legacy_profile_from_checkpoint
        legacy_profile_from_checkpoint(torch.load(policy, map_location="meta", weights_only=True))
        if "oat_path" in modes:
            raise ValueError("legacy embedded-profile evaluation supports nominal/oat/latent modes, not the official-only response model")
    response = resolve(cfg.response_checkpoint) if "oat_path" in modes else None
    if response is not None:
        _file_identity(response)
    world_model = resolve(cfg.world_model_checkpoint) if set(modes) & _WM_MODES else None
    if world_model is not None:
        _file_identity(world_model)
    critic_checkpoint = resolve(cfg.get("critic_checkpoint_path")) if "planner_wm_critic" in modes else None
    pretrained_actor = resolve(cfg.pretrained_actor_checkpoint) if set(modes) & _LATENT_MODES and cfg.pretrained_actor_checkpoint else None
    if pretrained_actor is not None:
        _file_identity(pretrained_actor)
    output = resolve(cfg.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"evaluation output must be empty: {output}")
    cases = []
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "conf/distill")):
        base_overrides = ["task=g1_walk_flat/mujoco", "recording_profile=straight_payload"]
        nominal = compose(config_name="config", overrides=base_overrides) if program is not None else None
        for condition in conditions:
            for mode in modes:
                overrides = [*base_overrides, *list(cfg.source_overrides)]
                if mode in _PLANNER_MODES:
                    overrides.append("path_following=planner_wm_lora")
                elif mode in _LATENT_MODES:
                    overrides.append("path_following=latent_wm")
                else:
                    overrides.append("path_following=online" if mode == "oat_path" else "~path_following")
                playback_cfg = compose(config_name="config", overrides=overrides)
                if nominal is not None and any(OmegaConf.select(playback_cfg, key) != OmegaConf.select(nominal, key)
                                               for key in ("env", "reward", "play_profile", "training.play_only")):
                    raise ValueError("paired critic_capture requires the nominal environment without custom physics, DR or payload overrides")
                if OmegaConf.select(playback_cfg, "path_following.critic_capture") is not None:
                    raise ValueError("define critic_capture only on the evaluation configuration")
                OmegaConf.update(playback_cfg, "training.play_checkpoint_path", str(policy))
                OmegaConf.update(playback_cfg, "official_playback.profile_path", str(profile) if profile is not None else None)
                OmegaConf.update(playback_cfg, "training.play_use_checkpoint_profile", profile is None, force_add=True)
                OmegaConf.update(playback_cfg, "online_adaptation.enabled", mode in ("oat", "oat_path"))
                OmegaConf.update(playback_cfg, "env.runtime_payload.enabled", condition == "delayed_payload")
                if mode == "oat_path":
                    OmegaConf.update(playback_cfg, "path_following.checkpoint_path", str(response))
                    OmegaConf.update(playback_cfg, "path_following.pose.odometry_source", cfg.pose_source)
                elif mode in _LATENT_MODES:
                    OmegaConf.update(playback_cfg, "path_following.checkpoint_path", str(world_model))
                    OmegaConf.update(playback_cfg, "path_following.pretrained_actor_checkpoint",
                                     str(pretrained_actor) if pretrained_actor is not None else None)
                    OmegaConf.update(playback_cfg, "path_following.learning", latent_learning, merge=True, force_add=True)
                    OmegaConf.update(playback_cfg, "path_following.pose.odometry_source", cfg.pose_source)
                    if mode == "latent_wm_frozen":
                        OmegaConf.update(playback_cfg, "path_following.learning.online.adapt_world_model", False, force_add=True)
                elif mode in _PLANNER_MODES:
                    OmegaConf.update(playback_cfg, "path_following.checkpoint_path", str(world_model))
                    OmegaConf.update(playback_cfg, "path_following.learning", planner_learning, merge=True, force_add=True)
                    OmegaConf.update(playback_cfg, "path_following.pose.odometry_source", cfg.pose_source)
                    OmegaConf.update(playback_cfg, "path_following.learning.online.adapt_world_model",
                                     mode != "planner_wm_frozen", force_add=True)
                    OmegaConf.update(playback_cfg, "path_following.learning.online.adapt_planner",
                                     mode in ("planner_wm_online", "planner_wm_action", "planner_wm_critic"), force_add=True)
                    if mode in ("planner_wm_online", "planner_wm_frozen"):
                        OmegaConf.update(playback_cfg, "path_following.learning.online.action_weight", 0., force_add=True)
                    elif mode in ("planner_wm_action", "planner_wm_critic") and planner_config.action_weight <= 0:
                        raise ValueError("action-supervised comparison requires positive action_weight")
                    OmegaConf.update(playback_cfg, "path_following.critic_checkpoint_path",
                                     str(critic_checkpoint) if mode == "planner_wm_critic" else None, force_add=True)
                if playback_cfg.training.task_name != "G1WalkFlat" or playback_cfg.training.sim_backend != "mujoco":
                    raise ValueError("evaluation is limited to g1_walk_flat/mujoco")
                if OmegaConf.select(playback_cfg, "interactive.keyboard") or OmegaConf.select(playback_cfg, "demo.figure_eight.enabled") or OmegaConf.select(playback_cfg, "env.commands.heading_command") or OmegaConf.select(playback_cfg, "env.commands.resampling_time") != 0:
                    raise ValueError("all evaluation modes require fixed-command playback without heading/keyboard/demo control")
                limit = np.asarray(playback_cfg.env.commands.vel_limit, dtype=float)
                if limit.shape != (2, 3) or not np.isfinite(limit).all() or not np.array_equal(limit[0], limit[1]) or limit[0, 0] <= 0 or not np.array_equal(limit[0, 1:], [0., 0.]):
                    raise ValueError("all evaluation modes require the same deterministic forward velocity limits")
                for seed in seeds:
                    for suffix, geometry, runtime in variants:
                        seeded_cfg = OmegaConf.create(OmegaConf.to_container(playback_cfg, resolve=True))
                        OmegaConf.update(seeded_cfg, "algo.seed", seed)
                        if runtime is not None:
                            OmegaConf.update(seeded_cfg, "training.seed", seed, force_add=True)
                            OmegaConf.update(seeded_cfg, "path_following.learning.online.trajectory", geometry, merge=True)
                            OmegaConf.update(seeded_cfg, "path_following.critic_capture", runtime, force_add=True)
                        cases.append((mode, condition, seed, seeded_cfg, suffix))
    output.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, Any] = {"format": "sttt_path_following_evaluation", "schema_version": 1,
                                 "complete": False, "requested_cases": len(cases), "runs": [], "evaluation_config": _plain(cfg)}
    if program is not None:
        aggregate.update(valid_pairs=0, missed_pairs=0)
    _publish(output / "summary.json", aggregate)
    origins: set[str] = set()
    pending: list[Path] = []
    for mode, condition, seed, playback_cfg, suffix in cases:
        name = f"{mode}__{condition}__seed_{seed}{suffix}"
        if capture:
            archive = output / name / "episode.pt"
            if program is not None:
                archive = archive.with_suffix(".pending")
                pending.append(archive)
            OmegaConf.update(playback_cfg, "path_following.critic_episode_path", str(archive))
        result = _run_episode(playback_cfg, mode=mode, condition=condition, seed=seed, duration_s=float(duration),
                              thresholds=thresholds, output=output / name, root=root, device=str(cfg.device), playback_deps=playback_deps,
                              return_horizon_steps=program["return_horizon_steps"] if program is not None else None)
        missed = result["stop_reason"] == "trigger_missed"
        if program is not None and (result["complete"] or missed) and playback_cfg.path_following.critic_capture.branch == "reduce_turn":
            first = aggregate["runs"][-1]
            try:
                if missed != (first["stop_reason"] == "trigger_missed"):
                    raise ValueError("critic branches disagree on whether the measured trigger was reached")
                if missed:
                    for path in pending[-2:]:
                        path.unlink(missing_ok=True)
                    del pending[-2:]
                    aggregate["missed_pairs"] += 1
                else:
                    _validate_pair(first, result, origins)
                    aggregate["valid_pairs"] += 1
            except ValueError as error:
                result.update(complete=False, tracking_success=False, stop_reason="error",
                              error={"type": type(error).__name__, "message": str(error)})
                _publish(output / name / "summary.json", result)
        if scan and mode in ("planner_wm_online", "planner_wm_action", "planner_wm_critic") and result["complete"]:
            result["horizon_scan"] = score_horizon_prefixes(output / name, scan, thresholds.lateral_tolerance_m)
            _publish(output / name / "summary.json", result)
        aggregate["runs"].append({"directory": name, **result})
        _publish(output / "summary.json", aggregate)
        if result["stop_reason"] == "error" or (program is not None and not result["complete"] and not missed):
            break  # No automatic retry or parameter search after a failed case.
    aggregate["complete"] = len(aggregate["runs"]) == len(cases) and all(
        run["complete"] or run["stop_reason"] == "trigger_missed" for run in aggregate["runs"])
    for archive in pending:
        if aggregate["complete"]:
            archive.rename(archive.with_suffix(".pt"))
        else:
            archive.unlink(missing_ok=True)
    _publish(output / "summary.json", aggregate)
    return aggregate
