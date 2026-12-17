"""Independent finite-response, provenance and gradient checks; no simulator."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from test_command_online import learner_case
from test_latent_world_model import pose, sequence
from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.algos.torch.sttt.world_model.randomized_response import closed_loop_segments, fit_response_group


def _clip(template, theta, clip_id, baseline, residual):
    windows = []
    for j in range(4):
        data = sequence(seed=20 + j, steps=10)
        tick = 40 * clip_id + 10 * j
        data['timestamps_ns'] += tick * 20_000_000
        data['commands'] = template.start.command.repeat(10, 1).numpy()
        data['commands'][:, :3] = [baseline + .1 * j, 0., 0.]
        data['commands'][:, 3] = j / 10
        target = integrate_command_window(data['commands'], data['timestamps_ns'])
        measured = target + np.asarray(residual, dtype=np.float32) * (j + 1)
        data['window_delta'] = measured[None]
        start = replace(template.start, command=torch.from_numpy(data['commands'][:1]))
        windows.append(replace(template, window_id=4 * clip_id + j, start=start, sequence=data,
                               theta_exec=theta, command_delta=target, measured_delta=measured,
                               start_pose=pose(tick), end_pose=pose(tick + 10), segments=((0, 10),),
                               segment_measured=measured[None], segment_targets=target[None]))
    return tuple(windows)


def _group(template):
    base = template.theta_exec
    direction = torch.ones_like(base)
    amplitude = .075
    signs = [1, -1, -1, 1]
    residuals = [[-.013, .02, .03], [-.013, -.02, .01], [-.013, .06, .02], [-.013, .04, -.01]]
    clips = [_clip(template, base + (z * amplitude) * direction, j, .2 + j, residual)
             for j, (z, residual) in enumerate(zip(signs, residuals, strict=True))]
    return base, direction, amplitude, clips, signs, torch.tensor(residuals)


def test_group_mean_contrast_cancels_common_deficit_and_fits_only_wm(learner_case):
    u, template, _, _ = learner_case
    base, direction, amplitude, clips, signs, residuals = _group(template)
    # Distinct installed actor catches restoration to solver.theta instead of the exact entry weights.
    installed = base + .12
    u.layout.copy_to_(u._actor, installed)
    untrained = {name: param.detach().clone() for name, param in u.model.named_parameters()}
    counters = u.update_counters()
    rng = torch.random.get_rng_state()

    result = fit_response_group(u, base, direction, amplitude, clips, signs, seed=91)

    multiples = torch.arange(1, 5)[:, None]
    # Common x deficit disappears; y and yaw have known between-arm response.
    expected = multiples * torch.tensor([0., .01, -.005])
    stderr = multiples * ((residuals[[0, 3]].var(0) + residuals[[1, 2]].var(0)) / 2).sqrt()
    torch.testing.assert_close(torch.tensor(result['target_response']), expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(torch.tensor(result['standard_error']), stderr, atol=1e-7, rtol=0)
    assert (result['plus_count'], result['minus_count'], result['standard_error_clip_count']) == (2, 2, 4)
    assert result['two_signs_observed'] and result['response_steps'] == 1
    scale = expected.new_tensor([u.config.motion_xy_tolerance_m] * 2 + [u.config.motion_yaw_tolerance_rad])
    assert result['response_loss'] == pytest.approx(((torch.tensor(result['prefit_response']) - expected) / scale)
                                                    .square().mean().item(), rel=1e-5)
    json.dumps(result, allow_nan=False)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert u.update_counters() == counters
    assert torch.equal(u.layout.flatten(u._actor), installed)
    assert all(param.grad is None for param in u.policy.parameters())
    changed = {name for name, param in u.model.named_parameters() if not torch.equal(param, untrained[name])}
    assert changed <= u._wm.keys()
    assert {name.split('.')[0] for name in changed} == {'prior_net', 'motion_head'}


@pytest.mark.parametrize('corruption, message', [('theta', 'theta_exec'), ('gap', 'contiguous'),
                                                  ('partial', 'complete'), ('target', 'provenance')])
def test_response_rejects_inconsistent_physical_records(learner_case, corruption, message):
    u, template, _, _ = learner_case
    base, direction, amplitude, clips, signs, _ = _group(template)
    *prefix, window = clips[-1]
    if corruption == 'theta':
        window = replace(window, theta_exec=torch.nextafter(window.theta_exec, torch.full_like(base, torch.inf)))
    elif corruption == 'gap':
        window = replace(window, window_id=window.window_id + 1)
    elif corruption == 'partial':
        window = replace(window, sequence={**window.sequence, 'window_valid': np.array([False])})
    else:
        window = replace(window, command_delta=window.command_delta + .001)
    clips[-1] = (*prefix, window)
    with pytest.raises(ValueError, match=message):
        fit_response_group(u, base, direction, amplitude, clips, signs, seed=14)


@pytest.mark.parametrize('indices', [[0], [0, 1, 3]])
def test_response_refuses_an_unbalanced_block(learner_case, indices):
    u, template, _, _ = learner_case
    base, direction, amplitude, clips, signs, _ = _group(template)
    with pytest.raises(ValueError, match='equal numbers'):
        fit_response_group(u, base, direction, amplitude, [clips[i] for i in indices],
                           [signs[i] for i in indices], seed=14)


@pytest.mark.parametrize('legacy', [False, True])
def test_closed_loop_remains_nonlinear_continuous_and_ignores_measured_feedback(learner_case, monkeypatch, legacy):
    u, template, _, _ = learner_case
    r = u.rollout
    base = template.theta_exec
    clip = _clip(template, base, 0, .2, [.01, .02, .03])
    if legacy:
        monkeypatch.setattr(r, 'spec', replace(r.spec, family='legacy', obs_dim=66, command_dim=3))
        for j, w in enumerate(clip):
            # Different next-query and terminal phases exercise stop/start-style refresh.
            phase = np.full((11, 2), j / 10, dtype=np.float32)
            phase[-1] = -3.
            w.sequence['observations'] = np.concatenate((w.sequence['observations'], phase), axis=1)
            w.sequence['commands'] = w.sequence['commands'][:, :3]
        clip = tuple(replace(w, start=replace(w.start, command=w.start.command[:, :3],
                     observation_history=torch.nn.functional.pad(w.start.observation_history, (0, 2))))
                     for w in clip)
    name = u.layout.names[0]
    heading = math.pi / 20
    monkeypatch.setattr(r.model, 'encode_history', lambda obs, *a, **k: r.model.initial(obs.shape[0]))
    monkeypatch.setattr(r.model, 'decode', lambda latent: torch.nn.functional.pad(latent.belief[:, :1], (0, 63)))

    def step(latent, obs, action, valid, command, *, generator):
        knob = dict(r.policy.named_parameters())[name].flatten()[0]
        phase = obs[:, -1, 64] if legacy else command[:, 3]
        x = knob.square() + obs[:, -1, 0] + phase
        motion = torch.stack((x, torch.zeros_like(x), torch.full_like(x, heading)), -1)
        following = replace(latent, belief=latent.belief + knob)
        return action[:, -1], action[:, -1], motion, following

    monkeypatch.setattr(r, '_imagine_step', step)
    initial = clip[0].start.observation_history[0, -1, 0].item()
    rotations = np.exp(1j * np.arange(10) * heading)
    poisoned = tuple(replace(w, sequence={**w.sequence,
                             'observations': w.sequence['observations'] + np.pad(
                                 np.full((11, 64), 100., dtype=np.float32), ((0, 0), (0, 2 if legacy else 0))),
                             'actions': w.sequence['actions'] - 100},
                             start=w.start if i == 0 else replace(w.start, observation_history=
                                                                  w.start.observation_history + 100))
                     for i, w in enumerate(clip))
    branches = []
    for knob in (+.4, -.1):
        theta = base.clone()
        theta[0] = knob
        result = closed_loop_segments(u, clip, theta, seed=2)
        branches.append(result)
        forward = knob ** 2 + np.arange(40) * knob + np.repeat(np.arange(4) / 10, 10)
        forward[0] += initial
        local_xy = forward.reshape(4, 10) @ rotations
        expected = np.stack((local_xy.real, local_xy.imag, [math.pi / 2] * 4), axis=1)
        torch.testing.assert_close(result, result.new_tensor(expected), atol=4e-5, rtol=1e-6)
        torch.testing.assert_close(closed_loop_segments(u, poisoned, theta, seed=2), result)
        assert not result.requires_grad
    assert not torch.equal(*branches)
    assert torch.equal(u.layout.flatten(u._actor), base)


def test_branch_exception_restores_original_actor_parameters(learner_case, monkeypatch):
    u, template, _, _ = learner_case
    base, direction, amplitude, clips, signs, _ = _group(template)
    ids = {name: id(param) for name, param in u.policy.named_parameters()}
    mode = u.policy.training

    def fail(*args, **kwargs):
        raise RuntimeError('branch failure')

    monkeypatch.setattr(u.rollout, '_imagine_step', fail)
    with pytest.raises(RuntimeError, match='branch failure'):
        fit_response_group(u, base, direction, amplitude, clips, signs, seed=8)
    assert ids == {name: id(param) for name, param in u.policy.named_parameters()}
    assert torch.equal(u.layout.flatten(u._actor), base)
    assert u.policy.training == mode


def test_matched_fit_scores_finite_differences_before_averaging_directions(learner_case):
    from unilab.algos.torch.sttt.path_following.randomized_holdout import RandomizedHoldout, fit_matched_forward

    u, template, _, _ = learner_case
    minus = template.theta_exec
    plus = minus + .01
    windows = _clip(template, minus, 1, .2, [.001, 0., 0.])
    old = np.stack([w.measured_delta for w in windows])
    comparisons = []
    squared_errors = []
    for candidate, dx in ((plus, .003), (minus-.02, -.006)):
        pair = RandomizedHoldout(windows, old, old + [dx, 0., 0.], old, (), 70)
        comparisons.append((pair, candidate))
        expected = (closed_loop_segments(u, windows, candidate, 70) - closed_loop_segments(u, windows, minus, 70))[:, 0]
        squared_errors.append(((expected - dx) / u.config.motion_xy_tolerance_m).square())
    metrics = fit_matched_forward(u, comparisons)
    assert metrics['postfit_loss'] <= metrics['response_loss']
    assert metrics['response_steps'] == int(metrics['postfit_loss'] < metrics['response_loss'])
    np.testing.assert_allclose(metrics['response_loss'], torch.stack(squared_errors).mean().item(), rtol=1e-5)
    for row, (pair, candidate) in zip(metrics['pairs'], comparisons, strict=True):
        np.testing.assert_allclose(row['real_x'], pair.new[:, 0] - pair.old[:, 0])
        expected = (closed_loop_segments(u, windows, candidate, 70) - closed_loop_segments(u, windows, minus, 70))[:, 0]
        torch.testing.assert_close(torch.tensor(row['postfit_x']), expected)
    assert torch.equal(u.layout.flatten(u._actor), minus)


def test_matched_fit_restores_weights_if_surrogate_points_uphill(learner_case, monkeypatch):
    from unilab.algos.torch.sttt.path_following import randomized_holdout as matched

    u, template, _, _ = learner_case
    base = template.theta_exec
    windows = _clip(template, base, 1, .2, [.001, 0., 0.])
    old = np.stack([w.measured_delta for w in windows])
    pair = matched.RandomizedHoldout(windows, old, old + [.003, 0., 0.], old, (), 70)
    p = next(iter(u._wm.values()))
    saved = p.detach().clone()

    def uphill(*args, train_wm=False):
        x = (p - saved).flatten()[0]
        return ((2*x.detach()-x) if train_wm else x).expand(4, 3)

    monkeypatch.setattr(matched, 'closed_loop_difference', uphill)
    result = matched.fit_matched_forward(u, [(pair, base + .01)])
    assert result['response_steps'] == 0 and result['trials'] > 1
    assert result['postfit_loss'] == result['response_loss']
    assert torch.equal(p, saved)
