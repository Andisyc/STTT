"""Choose historical clips whose Planner references a current-only step would change."""
from typing import NamedTuple

import torch

from .command_planner_step import reference_scale_sq, select_step


class _StartQueries(NamedTuple):
    observation_history: torch.Tensor
    action_history: torch.Tensor
    history_valid_mask: torch.Tensor
    command: torch.Tensor


def _start_queries(clips):
    def histories(key):
        return torch.cat([clip.history[key] for clip in clips])
    commands = torch.cat([c.commands[::len(c.commands) // len(c.history['observation_history'])] for c in clips])
    return _StartQueries(histories('observation_history'), histories('action_history'),
                         histories('history_valid_mask'), commands)


@torch.no_grad()
def select_mir_history(memory, clip, seed, theta, error, jacobian, current, reference, cfg):
    def fallback():
        return memory.sample(clip, seed), []

    clips = memory.clips  # The current execution is considered for insertion only after the solve.
    if clip is None or len(clips) <= 2:
        return fallback()
    trial = select_step(theta, error, jacobian, current, reference, window_count=cfg.planner_batch_windows,
                        axis_weights=cfg.axis_weights, gamma=cfg.step_ridge, cg_iters=cfg.cg_iters,
                        current_limit=cfg.reference_limit, max_backtracks=cfg.max_backtracks, keep_weight=0.)
    if not trial.accepted:
        return fallback()

    batch = _start_queries(clips)
    baseline = reference(theta, batch)
    delta = reference(theta + trial.step, batch) - baseline
    scores = (delta.flatten(1).square().mean(1) / reference_scale_sq(baseline)).reshape(len(clips), -1).mean(1)
    points = torch.stack([c.normalized_command for c in clips])

    def novelty(center):
        return -torch.expm1((points - center).square().sum(1) * (-.5 / cfg.wm_replay_kernel_sigma**2))

    distance = novelty(clip.normalized_command)
    selected = []
    for _ in range(2):
        gains = scores * distance
        slot = int(gains.argmax())
        if not (torch.isfinite(gains[slot]) and gains[slot] > 0):
            return fallback()
        selected.append(slot)
        if len(selected) == 1:
            distance = distance.minimum(novelty(points[slot]))
    return tuple((i, clips[i]) for i in selected), scores[selected].tolist()
