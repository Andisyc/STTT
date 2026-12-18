"""The same legacy Planner edit in physical playback, imagination and fitting."""
from __future__ import annotations

import torch


def film_features(command: torch.Tensor) -> torch.Tensor:
    """Six smooth velocity features; a standing command is always unmodified."""
    velocity = command[..., ::2] / command.new_tensor((.34, .8))
    u, w = velocity.tanh().unbind(-1)
    basis = torch.stack((torch.ones_like(u), u, w, u.square(), u * w, w.square()), -1)
    return basis * (velocity.norm(dim=-1, keepdim=True) / .25).tanh()
