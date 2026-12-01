"""Assemble online critic supervision from newly aligned, nonterminal control intervals."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from unilab.algos.torch.sttt.path_following.critic_data import CriticQuery, RealCriticSample
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_critic import (
    CriticBatch, OnlineCostCritic, critic_geometry, tracking_step_cost,
)
from unilab.algos.torch.sttt.path_following.trajectory import PathState
from unilab.algos.torch.sttt.world_model.types import RolloutStart

if TYPE_CHECKING:
    from unilab.algos.torch.sttt.world_model.planner_online import PlannerOnlineConfig


def _rows(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return tensors[0] if len(tensors) == 1 else torch.cat(tensors)


def _path_pair(samples: Sequence[RealCriticSample]) -> tuple[PathState, PathState]:
    reference = samples[0].path.reference
    if any(s.path.reference is not reference or s.next_path.reference is not reference for s in samples):
        raise ValueError("one online critic update requires intervals from the same measured reference")
    if len(samples) == 1:
        return samples[0].path, samples[0].next_path
    batched = replace(reference, xy=reference.xy.expand(len(samples), -1, -1),
                      speed=reference.speed.expand(len(samples), -1))
    return (PathState(batched, torch.cat([s.path.pose for s in samples]), torch.cat([s.path.progress for s in samples])),
            PathState(batched, torch.cat([s.next_path.pose for s in samples]), torch.cat([s.next_path.progress for s in samples])))


def _encode(rollout: PlannerTrackerRollout, queries: Sequence[CriticQuery], path: PathState) -> RolloutStart:
    obs = _rows([q.observation_history for q in queries])
    valid = _rows([q.history_valid_mask for q in queries])
    motion, ego_valid, ages = (_rows([q.ego_motion for q in queries]), _rows([q.ego_valid for q in queries]),
                               _rows([q.ego_age_s for q in queries]))
    latent = rollout.model.encode_history(obs, _rows([q.previous_env_actions for q in queries]), valid,
                                          ego_motion=motion, ego_valid=ego_valid, ego_age_s=ages)
    return RolloutStart(latent=latent, observation_history=obs, action_history=_rows([q.action_history for q in queries]),
                        history_valid_mask=valid, errors=path.errors(), command=_rows([q.command for q in queries]),
                        previous_residual=obs.new_zeros(len(queries), 29), ego_motion=motion, ego_valid=ego_valid,
                        ego_age_s=ages, path_state=path)


def _near_line(path: PathState, reference_pose: torch.Tensor, offset: torch.Tensor) -> PathState:
    # Positive lateral is left of the directed tangent; positive yaw error is body minus tangent.
    heading = reference_pose[:, 2]
    normal = torch.stack((-heading.sin(), heading.cos()), -1)
    pose = torch.cat((reference_pose[:, :2] + normal * offset[:, :1], (heading + offset[:, 1])[:, None]), -1)
    return PathState(path.reference, pose, path.progress)


@torch.no_grad()
def _batches(rollout: PlannerTrackerRollout, samples: Sequence[RealCriticSample], config: PlannerOnlineConfig
             ) -> tuple[CriticBatch, CriticBatch | None]:
    path, next_path = _path_pair(samples)
    start = _encode(rollout, [s.current for s in samples], path)
    following = _encode(rollout, [s.next for s in samples], next_path)
    next_action = rollout.policy_step(following.observation_history, following.action_history,
                                      following.history_valid_mask, following.command)[1]
    dt = rollout.profile.ctrl_dt
    tolerances = (config.position_tolerance_m, config.heading_tolerance_rad)
    # RealCriticSample is emitted only when both measured queries and their intervening action
    # are aligned. A timeout, fall, or localization cut does not supply a zero-cost successor.
    valid = torch.ones(len(samples), dtype=torch.bool, device=path.pose.device)
    feature = start.latent.feature()
    real = CriticBatch(feature, critic_geometry(path), _rows([s.env_action.detach() for s in samples]),
                       tracking_step_cost(path, next_path.pose, dt, *tolerances), following.latent.feature(),
                       critic_geometry(next_path), next_action, valid, valid)
    if not config.critic_dyna_weight:
        return real, None

    # Move the measured body rigidly relative to its own reference, not to a newly generated
    # path. Proprioception, velocity, gait phase, SOURCE action history, and posterior are real.
    poses, velocities = path.reference.local_segment(path.progress, 1, dt)
    offset = torch.empty_like(path.pose[:, :2]).uniform_(-1., 1.)
    offset *= offset.new_tensor((config.critic_near_line_m, config.critic_near_heading_rad))
    near = _near_line(path, poses[:, 0], offset)
    imagined = rollout.run(replace(start, path_state=near, errors=near.errors()), None, window_steps=1,
                           horizon_windows=1, update_reference_commands=False, velocity_commands=velocities,
                           terminal_query=True)
    end, end_action = imagined.terminal_path, imagined.terminal_action
    assert end is not None and end_action is not None
    synthetic = CriticBatch(feature, critic_geometry(near), imagined.actions[:, 0],
                            tracking_step_cost(near, end.pose, dt, *tolerances), imagined.final_latent.feature(),
                            critic_geometry(end), end_action, valid, valid)
    return real, synthetic


def train_critic_step(critic: OnlineCostCritic, rollout: PlannerTrackerRollout, samples: Sequence[RealCriticSample],
                      config: PlannerOnlineConfig) -> dict | None:
    """Fit once after WM identification; no real anchor means no imagined-only update."""
    if not samples:
        return None
    real, synthetic = _batches(rollout, samples, config)
    return critic.update(real, synthetic)
