"""Reversals do not split v26 endpoint errors; its slow guard uses one paired 40-tick rollout."""
from dataclasses import replace

import pytest
import torch

from test_command_online import learner_case  # noqa: F401
from test_latent_world_model import pose, sequence
from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.algos.torch.sttt.world_model.lex_online import _slow_forward_check, whole_window


@pytest.mark.parametrize('learner_case', ['anchored'], indirect=True)
def test_four_endpoints_and_paired_wm_on_real_reversal_inputs(learner_case):
    learner, base, *_ = learner_case
    windows = []
    for i in range(4):
        seq = sequence(17 + i, steps=10)
        seq['commands'][:5, 2], seq['commands'][5:, 2] = .3, -.3
        seq['timestamps_ns'] += i * 200_000_000
        w = whole_window(replace(base, sequence=seq, window_id=i, start_pose=pose(i * 10),
            end_pose=pose((i + 1) * 10), command_delta=integrate_command_window(seq['commands'], seq['timestamps_ns']),
            measured_delta=seq['window_delta'][0], segments=(), segment_targets=base.segment_targets[:0],
            segment_measured=base.segment_measured[:0]))
        windows.append(w)
        torch.testing.assert_close(torch.as_tensor(w.segment_measured), torch.as_tensor(seq['window_delta']))
    rows, jac = learner.rollout.linearize_anchored_windows(windows, parameters=learner._ordered_actor,
                                                           generator=learner._generator(41))
    assert rows.shape == (12,) and jac.shape == (12, learner.solver.theta.numel())
    for mode in ('speed', 'speed_pitch'):
        vals, extended = learner.rollout.linearize_anchored_windows(
            windows, parameters=learner._ordered_actor, generator=learner._generator(41), recovery=mode)
        torch.testing.assert_close(vals[:12], rows)
        torch.testing.assert_close(extended[:12], jac)
        assert bool(extended[12:].isfinite().all()) and bool((extended[12:].norm(dim=1) > 0).all())
        if mode == 'speed_pitch':
            obs = torch.cat([torch.as_tensor(w.sequence['observations'][1:]) for w in windows])
            g = obs[:, 3:6] if obs.shape[-1] == 66 else obs[:, -3:]
            beta = torch.atan2(-g[:, 0], g[:, 1:].norm(dim=1))
            torch.testing.assert_close(vals[-2:], torch.stack((beta[:7].mean(), beta[-7:].mean())))
    before = learner.solver.theta
    step = .02 * torch.randn(before.shape, generator=torch.Generator().manual_seed(35))
    diag = {}
    slow = torch.tensor([False, True, False, False])
    check = _slow_forward_check(learner.solver, windows, learner._ordered_actor, 41, slow, diag)
    assert check(torch.zeros_like(step))
    assert diag['lex_wm_dx_change_last_trial'] == [[0.] * 4]
    keep = check(step)
    changes = torch.tensor(diag['lex_wm_dx_change_last_trial'])
    assert changes.shape == (1, 4) and bool(changes.abs().max() > 0)
    assert keep == bool(changes[0, 1] >= 0)
    torch.testing.assert_close(learner.layout.flatten(learner._actor), before, atol=0, rtol=0)
    assert _slow_forward_check(learner.solver, windows, learner._ordered_actor, 41, ~torch.ones_like(slow), {}) is None
    reverse_diag = {}
    opposite = -torch.as_tensor(diag['lex_wm_dx_before'])[0]
    paused = _slow_forward_check(learner.solver, windows, learner._ordered_actor, 41, slow,
                                 reverse_diag, opposite)
    assert paused(step) and reverse_diag['lex_guard_paused_sign_mismatch']
