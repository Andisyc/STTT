"""Score matched physical responses without using the final test set for selection."""
from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from .motion import motion_prefix
from .paired_data import take
from .paired_response import paired_predictions

HORIZONS = (10, 20, 40)
TOLERANCE = (.01, .01, .02)


def _scores(predicted, truth, shuffled):
    scale = predicted.new_tensor(TOLERANCE)
    y, p = truth / scale, predicted / scale
    signal = y.square().sum()
    valid = y.norm(dim=-1) > 1e-6
    if not bool(valid.any()):
        raise ValueError('no measurable physical response')
    ratio = p[valid].norm(dim=-1) / y[valid].norm(dim=-1)
    return {
        'count': len(y), 'direction_count': int(valid.sum()),
        'median_cosine': float(F.cosine_similarity(p[valid], y[valid]).median()),
        'median_norm_ratio': float(ratio.median()),
        'relative_sse': float((p - y).square().sum() / signal),
        'shuffled_relative_sse': float((shuffled / scale - y).square().sum() / signal),
        'rmse_m_m_rad': (predicted - truth).square().mean(0).sqrt().tolist(),
    }


def _group_scores(predicted, truth, origin, kind, persistent):
    # A shuffle must swap alternatives, never the starting state or intervention family.
    order = origin.argsort().reshape(-1, 3)
    for label in (origin, kind, persistent):
        if not torch.equal(label[order], label[order[:, :1]].expand_as(order)):
            raise ValueError('shuffle requires three matched alternatives per start and interface')
    shuffle = torch.empty_like(origin)
    shuffle[order] = order.roll(1, 1)
    control = predicted[shuffle]

    def metrics(mask) -> dict[str, Any]:
        result: dict[str, Any] = {str(h): _scores(predicted[mask, i], truth[mask, i], control[mask, i])
                                  for i, h in enumerate(HORIZONS)}
        final = result['40']
        result['passes_40'] = (final['median_cosine'] >= .6 and .6 <= final['median_norm_ratio'] <= 1.4
                               and final['relative_sse'] < .6 and final['relative_sse'] < final['shuffled_relative_sse'])
        return result

    report = metrics(slice(None))
    groups = {}
    selection = []
    for name, interface in (('film', kind < 2), ('lora', kind == 3), ('command', kind == 2)):
        groups[name] = {}
        for label, start in (('original', ~persistent), ('persistent', persistent)):
            mask = interface & start
            if name == 'command' and not mask.any():
                continue
            if not mask.any():
                raise ValueError(f'missing paired evaluation group: {name}/{label}')
            group = metrics(mask)
            groups[name][label] = group
            if name != 'command':
                selection.append(group['40']['relative_sse'])
    # Give equal weight to both interfaces and both start types, irrespective of dataset mix.
    report.update(groups=groups, selection_score=sum(selection) / len(selection))
    return report, shuffle


@torch.no_grad()
def evaluate_forks(rollout, holdout, *, draws, seed, path=None, batch_size=64):
    """Evaluate a fixed split. Save example-level labels only for the final comparison."""
    origins = holdout['origin']
    estimates = []
    for start in range(0, len(origins), batch_size):
        part = take(holdout, slice(start, start + batch_size))
        inputs = {key: part[key].to(rollout.device) for key in
                  ('obs', 'source', 'valid', 'ego', 'ego_valid', 'ego_age', 'commands', 'edits')}
        poses, _, _ = paired_predictions(rollout, inputs, seed=seed + start, draws=draws, train_wm=False)
        estimates.append((poses[:, 1] - poses[:, 0]).cpu())
    predicted = torch.cat(estimates)
    measured = motion_prefix(holdout['delta'])[:, :, HORIZONS, :]
    truth = measured[:, 1] - measured[:, 0]
    kind, persistent = holdout['kind'], holdout['persistent']
    report, shuffle = _group_scores(predicted, truth, origins, kind, persistent)
    if path is not None:
        torch.save(dict(physical=truth, predicted=predicted, shuffle=shuffle, origin=origins,
                        kind=kind, persistent=persistent, horizons=HORIZONS, seed=seed, draws=draws), path)
    return report
