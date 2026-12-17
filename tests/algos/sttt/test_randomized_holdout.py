"""Matched response scores use physical residuals and wrapped local yaw."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from unilab.algos.torch.sttt.path_following import randomized_holdout as holdout
from unilab.algos.torch.sttt.path_following.collection import CommandStart, CommandWindow
from unilab.algos.torch.sttt.pose_data import TimedPelvisPose
from unilab.algos.torch.sttt.world_model.recursive_update import ParameterLayout


def test_score_holdout_separates_real_motion_direction_from_tracking_cost(monkeypatch):
    base, candidate = torch.tensor([0.]), torch.tensor([1.])
    old = np.array([[1., 0., 0.], [0., 0., np.pi - .05], [0., 0., 0.], [0., 0., np.pi]])
    new = np.array([[0., 1., 0.], [0., 0., -np.pi + .05], [0., 0., 0.], [0., 0., -np.pi]])
    target = np.zeros_like(old)
    target[1, 2] = -np.pi + .10
    target[3, 2] = np.pi
    start = CommandStart(torch.zeros(1, 1, 64), torch.zeros(1, 1, 29), torch.ones(1, 1, dtype=torch.bool),
                         torch.zeros(1, 7), torch.zeros(1, 1, 3), torch.zeros(1, 1, 1, dtype=torch.bool),
                         torch.zeros(1, 1, 1))
    poses = [TimedPelvisPose(0, 0, i * 200_000_000, np.eye(4)) for i in range(5)]
    windows = tuple(CommandWindow(0, i, start, {'commands': np.zeros((10, 7))}, target[i], old[i], 0, base,
                                  poses[i], poses[i + 1], (), np.empty((0, 3)), np.empty((0, 3)),
                                  torch.zeros(10, 1, 64)) for i in range(4))
    held = holdout.RandomizedHoldout(windows, old, new, target, tuple(str(i) for i in range(4)), 23)
    player = nn.Parameter(torch.tensor([7.]))
    layout = ParameterLayout(('theta',), ((1,),))
    actor = {'theta': player}
    jac = torch.tensor([[-1., 0., 0.], [0., 0., .1], [0., .5, 0.], [0., 0., 0.]], dtype=torch.float64)

    def linearize(rows, *, parameters, generator):
        assert all(row.segments == ((0, 10),) for row in rows)
        assert generator.initial_seed() == 17
        return torch.from_numpy(old).flatten(), jac.reshape(-1, 1) * (1 + parameters[0].detach())

    updater = SimpleNamespace(layout=layout, _actor=actor, _ordered_actor=(player,),
                              _generator=lambda seed: torch.Generator().manual_seed(seed),
                              config=SimpleNamespace(axis_weights=(1., 4., 2.)),
                              rollout=SimpleNamespace(linearize_anchored_windows=linearize,
                                                      model=nn.Linear(1, 1), policy=SimpleNamespace(idm=nn.Linear(1, 1))))
    # Nominal free forecast is badly biased; only its intervention delta is correct on the first two rows.
    predictions = torch.tensor([[[10., -10., 0.], [0., 0., np.pi - .05], [0., 0., 0.], [0., 0., 0.]],
                                [[9., -9., 0.], [0., 0., -np.pi + .05], [0., 0., 0.], [.25, 0., 0.]]],
                               dtype=torch.float64)

    def free(u, rows, theta, seed):
        assert seed == 17
        u.layout.copy_to_(u._actor, theta)
        return predictions[int(theta.item())]

    monkeypatch.setattr(holdout, 'closed_loop_segments', free)
    report = holdout.score_holdout(updater, held, base, candidate, 17)
    json.dumps(report, allow_nan=False)
    xy, yaw, tie, _ = report['segments']
    assert xy['direction_sign_agreement'] == {'anchored': [True, False, None], 'free': [True, True, None]}
    assert xy['tracking_cost'] == {'real_before': .5, 'real_after': 2., 'real_change': 1.5,
                                   'anchored_change': -.5, 'free_change': 1.5,
                                   'anchored_sign_agreement': False, 'free_sign_agreement': True}
    assert yaw['real_direction'] == pytest.approx([0., 0., .1])
    assert yaw['free_direction'] == pytest.approx([0., 0., .1])
    assert yaw['tracking_cost']['real_change'] == pytest.approx(-.02)
    assert yaw['tracking_cost']['anchored_sign_agreement'] is True
    assert tie['tracking_cost']['anchored_sign_agreement'] is None
    assert tie['direction_sign_agreement']['anchored'] == [None, None, None]
    assert report['tracking_cost']['real_change'] == pytest.approx((1.5 - .02) / 4)
    assert report['delta_mae']['anchored'] == pytest.approx([0., .375, 0.], abs=1e-12)
    assert report['delta_mae']['free'] == pytest.approx([.0625, 0., 0.], abs=1e-12)
    assert player.item() == 7.


@pytest.mark.parametrize('commands', [np.zeros((39, 3)), np.zeros((40, 4)), np.full((40, 3), np.nan)])
def test_measure_holdout_rejects_an_incomplete_or_nonphysical_command_table(commands):
    with pytest.raises(ValueError, match='40 finite'):
        holdout.measure_holdout(None, None, None, commands, seed=0)
