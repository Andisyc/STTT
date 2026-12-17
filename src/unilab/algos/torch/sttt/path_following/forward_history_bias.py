"""Causal, horizon-matched bias estimate for absolute forward travel."""
from collections import deque

import torch

from unilab.algos.torch.sttt.world_model.motion import motion_prefix


class ForwardHistoryBias:
    """Readout only: never modifies the online model or a candidate ranking."""

    def __init__(self, factory_model, draws=32):
        self.model = factory_model.eval().requires_grad_(False)
        self.draws = draws
        self.errors = deque(maxlen=3)

    @torch.inference_mode()
    def observe(self, updater, window):
        start = window.start
        n = self.draws
        g = updater._generator(10886)
        history_actions = updater.rollout.source_to_env(start.action_history)
        z = self.model.encode_history(
            start.observation_history.expand(n, -1, -1), history_actions.expand(n, -1, -1),
            start.history_valid_mask.expand(n, -1), ego_motion=start.ego_motion.expand(n, -1, -1),
            ego_valid=start.ego_valid.expand(n, -1, -1), ego_age_s=start.ego_age_s.expand(n, -1, -1), generator=g,
        )
        actions = torch.as_tensor(window.sequence['actions'], device=updater.rollout.device, dtype=updater.rollout.dtype)
        increments = []
        for a in actions.unbind():
            a = a.expand(n, -1)
            increments.append(self.model.motion(z, a))
            z, _ = self.model.prior(z, a, generator=g)
        predicted = float(motion_prefix(torch.stack(increments, 1).double())[:, -1, 0].mean())
        correction = sum(self.errors) / len(self.errors) if self.errors else 0.
        measured = float(window.measured_delta[0])
        self.errors.append(measured - predicted)
        return {'factory_forward_m': predicted, 'history_correction_m': correction,
                'corrected_forward_m': predicted + correction, 'measured_forward_m': measured}
