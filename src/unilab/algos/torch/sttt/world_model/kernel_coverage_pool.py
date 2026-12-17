"""Bounded D-optimal coverage of normalized command vectors, independent of payload type."""
import math
import random

import torch


class KernelCoveragePool:
    def __init__(self, capacity: int, sigma: float):
        if capacity < 1 or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('invalid kernel coverage settings')
        self.capacity, self.sigma = capacity, sigma
        self._u = torch.empty((capacity, 3), dtype=torch.float64, device='cpu')
        self._rows = []  # Admission order; first tied maximum is the oldest.

    def __len__(self):
        return len(self._rows)

    @property
    def samples(self):
        return self._rows  # Admission order; mutations belong to the coverage pool.

    def consider(self, u, payload):
        u = u.detach().to(self._u).reshape(3)
        if len(self) == self.capacity:
            points = torch.cat((self._u, u[None]))
            gram = torch.cdist(points, points).square_().mul_(-.5 / self.sigma**2).exp_()
            gram.diagonal().add_(1e-3)
            redundancy = torch.cholesky_inverse(torch.linalg.cholesky(gram)).diagonal()
            slot = int(torch.nonzero(redundancy >= .99 * redundancy.max())[0, 0])
            if slot == self.capacity:
                return False
            self._rows.pop(slot)
            self._u[slot:-1].copy_(points[slot+1:-1])
        self._u[len(self)].copy_(u)
        self._rows.append(payload)
        return True

    def refresh(self, slot, u, payload):
        """Replace a known representative and preserve oldest-first tie breaking."""
        self._rows.pop(slot)
        for i in range(slot, len(self._rows)):
            self._u[i].copy_(self._u[i + 1])
        self._u[len(self._rows)].copy_(u.detach().to(self._u).reshape(3))
        self._rows.append(payload)

    def sample_mixed(self, u, rng: random.Random):
        return [self._rows[i] for i in self.sample_slots(u, rng)]

    def sample_slots(self, u, rng, slots=None):
        slots = range(len(self)) if slots is None else slots
        n = len(slots)
        if n < 2:
            return list(slots)
        if u is None:
            return rng.sample(slots, 2)
        points = self._u[:n] if n == len(self) else self._u[slots]
        dist2 = (points - u.detach().to(self._u).reshape(3)).square().sum(1)
        scores = (-torch.expm1(-dist2 / self.sigma**2)).tolist()
        gap = rng.choices(range(n), weights=scores, k=1)[0] if sum(scores) > 1e-6 else rng.randrange(n)
        other = rng.randrange(n - 1)
        return [slots[gap], slots[other + (other >= gap)]]

    def state_dict(self):
        return {'features': self._u[:len(self)].clone(), 'samples': self._rows.copy()}

    def load_state_dict(self, state):
        features, rows = state['features'], state['samples']
        if (not isinstance(rows, list) or len(rows) > self.capacity or features.shape != (len(rows), 3)
                or not features.isfinite().all()):
            raise ValueError('invalid kernel coverage checkpoint')
        self._u[:len(rows)].copy_(features)
        self._rows = rows.copy()
