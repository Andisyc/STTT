"""Executed Planner inputs and absolute reference outputs, aligned per decision."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from .collection import CommandWindow


class PlannerSamples(NamedTuple):
    observation_history: torch.Tensor  # [batch, history, obs]; includes this decision
    action_history: torch.Tensor       # preceding executed SOURCE action for each observation
    history_valid_mask: torch.Tensor
    command: torch.Tensor              # complete policy command, including official phase
    reference: torch.Tensor            # observed (not recomputed) absolute Planner future

    def row(self, i: int) -> PlannerSamples:
        if not 0 <= i < len(self.command):
            raise IndexError(i)
        return PlannerSamples(*(field[i:i + 1] for field in self))

    @classmethod
    def cat(cls, batches) -> PlannerSamples:
        return cls(*(torch.cat(fields) for fields in zip(*batches, strict=True)))


def window_samples(window: CommandWindow) -> PlannerSamples:
    """Reconstruct the H real decision queries; the terminal H+1 observation has no query."""
    start, seq = window.start, window.sequence
    obs, source, mask = start.observation_history[0], start.action_history[0], start.history_valid_mask[0]

    def tensor(x):
        return torch.as_tensor(x, dtype=obs.dtype, device=obs.device).detach()

    commands = tensor(seq['commands'])
    steps = len(commands)
    references = tensor(window.references)
    if not steps or len(seq['observations']) != steps + 1 or len(seq['source_actions']) != steps or len(references) != steps:
        raise ValueError('command window requires one executed reference per decision')

    def histories(start_history, following):
        # A sliding view, not a fresh copy of every overlapping history.
        timeline = torch.cat((start_history.detach(), following))
        return timeline.unfold(0, len(start_history), 1).movedim(-1, 1)

    return PlannerSamples(histories(obs, tensor(seq['observations'][1:-1])),
                          histories(source, tensor(seq['source_actions'][:-1])),
                          histories(mask, mask.new_ones(steps - 1)), commands, references)

