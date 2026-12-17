"""The same legacy Planner edit in physical playback, imagination and fitting."""
from __future__ import annotations

from contextlib import contextmanager

import torch


def film_features(command: torch.Tensor) -> torch.Tensor:
    """Six smooth velocity features; a standing command is always unmodified."""
    velocity = command[..., ::2] / command.new_tensor((.34, .8))
    u, w = velocity.tanh().unbind(-1)
    basis = torch.stack((torch.ones_like(u), u, w, u.square(), u * w, w.square()), -1)
    return basis * (velocity.norm(dim=-1, keepdim=True) / .25).tanh()


@contextmanager
def apply_film(policy, commands: torch.Tensor, weights: torch.Tensor, layers: torch.Tensor):
    """Add beta(c) at one encoder layer per row. Never mutate the source weights."""
    batch, ticks, width = commands.shape
    if (width != 3 or weights.shape != (batch, 6, 128) or layers.shape != (batch,)
            or layers.dtype != torch.long or not bool(((layers == 0) | (layers == 1)).all())):
        raise ValueError('expected legacy velocities, 6x128 FiLM weights and layer 0 or 1 per example')
    shifts = torch.bmm(film_features(commands), weights)
    handles = []
    counts = {}

    def install(index):
        selected = layers == index
        if not bool(selected.any()):
            return
        values = shifts if bool(selected.all()) else shifts * selected[:, None, None]
        counts[index] = 0

        def add_beta(_module, _inputs, hidden):
            tick = counts[index]
            if tick >= ticks or hidden.shape != (batch, 30, 128):
                raise ValueError('unexpected number or shape of legacy Planner queries')
            counts[index] += 1
            return hidden + values[:, tick:tick + 1]

        handles.append(policy.planner.encoder.layers[index].register_forward_hook(add_beta))

    try:
        install(0)
        install(1)
        yield
        if any(count != ticks for count in counts.values()):
            raise RuntimeError('Planner did not consume the supplied FiLM schedule')
    finally:
        for handle in handles:
            handle.remove()
