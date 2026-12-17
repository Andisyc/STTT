"""Bounded measured Planner examples for the lexicographic reference objective. No WM replay."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..geometry import wrap_to_pi
from ..path_following.planner_samples import PlannerSamples


def _snapshot(x):
    return x.detach().clone()


def _reference_shape(x):
    return x.ndim in (2, 3) and x.shape[0] == 40 and x.shape[-1] == 66 and x.numel() > 0


def _error(measured, target, tolerances):
    delta = measured - target
    yaw = delta[:, 2]
    delta[:, 2] = torch.where(yaw.abs() > math.pi, wrap_to_pi(yaw), yaw)
    return delta.abs() / tolerances


@dataclass(frozen=True, eq=False)
class _Slot:
    feature: torch.Tensor
    inputs: PlannerSamples
    best: torch.Tensor
    error: torch.Tensor | None  # Absolute, tolerance-normalized, four physical windows x three axes.
    achieved: bool


class LexMemory:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError('lex memory capacity must be positive')
        self.capacity = capacity
        self._slots: list[_Slot] = []  # Oldest admission first.

    def __len__(self):
        return len(self._slots)

    def _match(self, feature):
        if not self._slots:
            return None
        # Same near-duplicate convention as TrajectoryMemory.refresh_slot, on ordered commands only.
        profiles = torch.stack([s.feature for s in self._slots]).reshape(len(self), -1, 3)
        query = feature.view(-1, 3)
        distance = (profiles - query).norm(dim=-1).amax(dim=-1)
        a, b = profiles.diff(dim=1), query.diff(dim=0)
        opposite = ((a * b < 0) & (a.abs() > 1e-3) & (b.abs() > 1e-3)).any(dim=(1, 2))
        distance.masked_fill_(opposite, torch.inf)
        i = int(distance.argmin())
        return i if distance[i] <= .02 else None

    @torch.no_grad()
    def prepare(self, feature, inputs, executed, nominal, measured, target, tolerances):
        """Record a valid execution before solving. The current command slot is always soft.

        On a losing revisit, a saved output is meaningful only on its saved query. When
        histories differ, return two soft examples: the current nominal prior on the live
        inputs, and the earned reference on the original inputs. Never transplant an output.
        """
        if (feature.ndim != 1 or not feature.numel() or feature.numel() % 3 or not feature.isfinite().all()
                or (self._slots and feature.shape != self._slots[0].feature.shape)):
            raise ValueError('lex memory requires a fixed ordered three-axis command profile')
        if (not isinstance(inputs, PlannerSamples) or any(len(x) != 40 for x in inputs)
                or inputs.command.ndim != 2 or inputs.command.shape[1] < 3
                or not _reference_shape(nominal) or executed.shape != nominal.shape or not nominal.isfinite().all()
                or (self._slots and self._slots[0].best.shape != nominal.shape)):
            raise ValueError('lex memory requires 40 Planner inputs and 66-dimensional references')
        tolerances = torch.as_tensor(tolerances, device=nominal.device, dtype=nominal.dtype)
        if tolerances.shape != (3,) or not (tolerances.isfinite() & (tolerances > 0)).all():
            raise ValueError('lex memory requires three positive finite window tolerances')
        if any(x is not None and x.shape != (4, 3) for x in (measured, target)):
            raise ValueError('lex memory requires four measured/target three-axis windows')

        index = self._match(feature)
        old = None if index is None else self._slots[index]
        valid = (measured is not None and target is not None and bool(measured.isfinite().all()
                 & target.isfinite().all() & executed.isfinite().all()))
        error, retreat, achieved = None, False, False
        if valid:
            error = _error(measured, target, tolerances)
            positive = (inputs.command[:, 0].reshape(4, 10) > 0).any(1) | (target[:, 0] > 0)
            retreat = bool((positive & (measured[:, 0] < 0)).any())
            achieved = not retreat and bool((error <= 1).all())
        earns = valid and (old is None or old.error is None or (
            not retreat and (not old.achieved or achieved)
            and bool((error[:, 0] <= old.error[:, 0].clamp_min(1)).all())
            and bool(error.square().sum() < old.error.square().sum())))

        # Prefer an unmeasured prior to an earned example. A failing visit can
        # never displace an achieved example; a prior cannot displace any measurement.
        destination = index
        if old is None and len(self) == self.capacity:
            destination = next((i for i, s in enumerate(self._slots) if s.error is None), None)
            if destination is None and earns:
                destination = next((i for i, s in enumerate(self._slots) if not s.achieved), 0 if achieved else None)
        admit = old is not None or len(self) < self.capacity or destination is not None
        current_best = executed if earns else nominal
        keep_history = old is not None and not earns
        if keep_history and all(torch.equal(a, b) for a, b in zip(inputs[:-1], old.inputs[:-1], strict=True)):
            current_best, keep_history = old.best, False  # reference is an output, not a query field.
        batches, best, hard = [inputs], [current_best], [False]
        for i, s in enumerate(self._slots):
            if i != index or keep_history:
                batches.append(s.inputs)
                best.append(s.best)
                hard.append(i != index and s.achieved)

        written = bool(earns and admit)
        if admit and (old is None or earns):
            saved = PlannerSamples(*map(_snapshot, inputs))
            output = saved.reference if current_best is inputs.reference else _snapshot(current_best)
            s = _Slot(_snapshot(feature), saved, output, error, achieved)
            if old is None:
                if destination is not None:
                    self._slots.pop(destination)
                self._slots.append(s)
            else:
                self._slots[index] = s
        diag = {'lex_best_written': written, 'lex_memory_size': len(self),
                'lex_achieved_slots': sum(s.achieved for s in self._slots), 'lex_protected_slots': sum(hard),
                'lex_measurement_valid': valid, 'lex_measured_retreat': retreat,
                'lex_revisit_separate_history': keep_history}
        return tuple(batches), torch.stack(best), torch.tensor(hard, device=nominal.device, dtype=torch.bool), diag

    def state_dict(self):
        return {'version': 1, 'capacity': self.capacity, 'slots': [
            {'feature': s.feature.cpu(), 'inputs': {k: v.cpu() for k, v in s.inputs._asdict().items()},
             'best': s.best.cpu(), 'error': None if s.error is None else s.error.cpu(), 'achieved': s.achieved}
            for s in self._slots]}

    def load_state_dict(self, state, *, device=None):
        if state['version'] != 1 or state['capacity'] != self.capacity or len(state['slots']) > self.capacity:
            raise ValueError('incompatible lex memory checkpoint')
        restored = []
        for row in state['slots']:
            feature, best = (row[k].detach().to(device=device) for k in ('feature', 'best'))
            inputs = PlannerSamples(**{k: v.detach().to(device=device) for k, v in row['inputs'].items()})
            error, achieved = row['error'], row['achieved']
            if error is not None:
                error = error.detach().to(device=device)
            if (feature.ndim != 1 or not feature.numel() or feature.numel() % 3 or not feature.isfinite().all()
                    or (restored and (feature.shape != restored[0].feature.shape or best.shape != restored[0].best.shape))
                    or not _reference_shape(best) or not best.isfinite().all() or any(len(x) != 40 for x in inputs)
                    or inputs.command.ndim != 2 or inputs.command.shape[1] < 3
                    or type(achieved) is not bool
                    or (error is not None and (error.shape != (4, 3) or not (error.isfinite() & (error >= 0)).all()))
                    or (achieved and (error is None or not (error <= 1).all()))):
                raise ValueError('invalid lex memory slot')
            restored.append(_Slot(feature, inputs, best, error, achieved))
        self._slots = restored
