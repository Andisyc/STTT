"""Closed-loop command replay and the Planner's sampled-WM surrogate derivative; no simulation."""
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from test_planner_critic_updates import numerical_rollout
from unilab.algos.torch.distill.fada.runtime_policy import invoke_fada_idm, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.collection import CommandStart
from unilab.algos.torch.sttt.path_following.latent_rollout import _frozen_model
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, inject_planner_lora


@pytest.fixture(params=["official", "legacy", "legacy-stop-start"])
def window(tmp_path, request):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(817)
            legacy = request.param != "official"
            r = numerical_rollout(tmp_path / "case", legacy)
            inject_planner_lora(r.policy, rank=2, alpha=2.)
            h, d = r.spec.history_length, r.spec.obs_dim
            obs = torch.linspace(-.2, .3, h * d).reshape(1, h, d)
            valid = torch.zeros(1, h, dtype=torch.bool)
            valid[:, -2:] = True
            if legacy:
                obs[..., -2:] = torch.tensor([.3, math.pi + .3])
            else:
                obs[~valid] = 0.
            source = torch.zeros(1, h, 29)
            source[:, -1] = torch.linspace(-.2, .1, 29)
            commands = torch.tensor([[[.4, .1, -.2], [.1, -.2, .1], [-.1, 0., .3]]])
            if not legacy:
                # Recorded phase differs from extrapolating the first source-clock reading.
                phase = torch.tensor([.2, .7, 1.3]).view(1, 3, 1) + torch.tensor([0., math.pi])
                commands = torch.cat((commands, phase.sin(), phase.cos()), -1)
            ego = {"ego_motion": torch.linspace(-.03, .05, h * 3).reshape(1, h, 3),
                   "ego_valid": valid.unsqueeze(-1), "ego_age_s": torch.full((1, h, 1), .08)}
            if request.param == "legacy-stop-start":
                r.profile = replace(r.profile, gait_clock_mode="command_fixed")
                commands[:, 1] = 0.
                ego["source_phases"] = torch.tensor([[[.3, math.pi + .3], [math.pi, math.pi], [0., math.pi]]])
            # A significant turn makes body-vs-window-frame translation observable.
            with torch.no_grad():
                r.model.motion_head.model[-1].bias[2] = 25.
            yield r, (obs, source, valid, commands), ego
    finally:
        torch.set_num_threads(old_threads)


def _generator():
    return torch.Generator(device="cpu").manual_seed(93)


def _oracle(r, inputs, ego):
    """Use deployment interfaces and explicit homogeneous transforms, not rollout helpers."""
    obs, source, valid, commands = inputs
    gen = _generator()
    previous_env = torch.zeros_like(source)
    previous_env[:, -1] = r.source_to_env(source[:, -1])
    z = r.model.encode_history(obs, previous_env, valid, **{k: v for k, v in ego.items() if k.startswith("ego_")},
                               generator=gen)
    outputs, increments = [], []
    transform = torch.eye(3)
    for tick, command in enumerate(commands.unbind(1)):
        future = invoke_fada_planner(r.policy, r.spec, obs, source, command, history_valid_mask=valid)
        action = invoke_fada_idm(r.policy.idm, r.spec, obs, source, command, future, history_valid_mask=valid)[:, 0]
        if r.profile.clip_actions is not None:
            action = action.clamp(-r.profile.clip_actions, r.profile.clip_actions)
        env = r.source_to_env(action)
        dx, dy, turn = r.model.motion(z, env)[0].unbind()
        c, s = turn.cos(), turn.sin()
        transform = transform @ torch.stack((torch.stack((c, -s, dx)), torch.stack((s, c, dy)),
                                             turn.new_tensor([0., 0., 1.])))
        increments.append(turn)
        outputs.append(action)
        z, _ = r.model.prior(z, env, generator=gen)
        if tick + 1 == commands.shape[1]:
            break
        body = r.model.decode(z)
        if r.spec.family == "legacy":
            if r.profile.gait_clock_mode == "command_fixed":
                # At the two following decisions the deployed clock stands and then restarts.
                phase = body.new_tensor([[math.pi, math.pi] if tick == 0 else [0., math.pi]])
            else:
                phase = (obs[:, -1, 64:] + 2 * math.pi * r.profile.gait_frequency * r.profile.ctrl_dt) % (2 * math.pi)
            body = torch.cat((body[:, :64], phase), -1)
        obs = torch.cat((obs[:, 1:], body[:, None]), 1)
        source = torch.cat((source[:, 1:], action[:, None]), 1)
        valid = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1)
    y = torch.cat((transform[:2, 2], sum(increments)[None]))
    return torch.stack(outputs, 1), y


def test_full_commands_drive_source_tracker_and_env_world_model_on_private_draws(window):
    rollout, inputs, ego = window
    before = torch.random.get_rng_state()
    with torch.no_grad():
        expected_source, expected_y = _oracle(rollout, inputs, ego)
        result = rollout.run_command_window(*inputs, **ego, generator=_generator())
    torch.testing.assert_close(result.source_actions, expected_source)
    torch.testing.assert_close(result.actions, rollout.source_to_env(expected_source))
    torch.testing.assert_close(result.window_displacement[0], expected_y)
    assert torch.equal(before, torch.random.get_rng_state())


def test_linearization_is_three_motion_rows_in_caller_parameter_order(window):
    rollout, inputs, ego = window
    # Deliberately not module registration order.
    named = list(reversed(adapter_parameters(rollout.policy).items()))
    params = [p for _, p in named]
    before = torch.random.get_rng_state()
    predicted, jacobian = rollout.linearize_command_window(*inputs, **ego, generator=_generator(), parameters=params)
    _, reference = _oracle(rollout, inputs, ego)
    torch.testing.assert_close(predicted, reference.detach())
    # A weighted directional derivative includes all three rows and cross-tick
    # derivatives of priors, decoded Tracker inputs and the rotating frame.
    weights = reference.new_tensor([-.3, .8, 1.2])
    gradients = torch.autograd.grad(reference @ weights, params)
    expected = torch.cat([g.flatten() for g in gradients])
    torch.testing.assert_close(weights @ jacobian, expected, atol=1e-8, rtol=2e-4)
    assert expected.abs().max() > 0
    for (name, _), g in zip(named, gradients):
        if "_A." in name:
            assert not g.any()  # B is zero at version 0.
    assert all(p.grad is None for p in (*rollout.model.parameters(), *rollout.policy.parameters()))
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize('physical_split', [False, True])
def test_anchored_segments_use_measured_posteriors_and_keep_cross_segment_credit(window, monkeypatch, physical_split):
    r, (obs, source, valid, commands), ego = window
    start_ego = {k: v for k, v in ego.items() if k.startswith("ego_")}
    start = CommandStart(obs, source, valid, commands[:, 0], **start_ego)
    real = obs[0, -1:] + torch.arange(4)[:, None] * .13
    if "source_phases" in ego:
        real[:3, 64:] = ego["source_phases"][0]
    previous = torch.linspace(-.7, .3, 3 * 29).view(3, 29)
    # Distinguish recomputed Tracker proposals, recorded SOURCE history, and
    # the physical actions actually received by the posterior.
    env = r.source_to_env(previous) + .8
    sequence = dict(commands=commands[0], observations=real, source_actions=previous, actions=env,
        ego_motion=torch.arange(12).view(4, 3) * .031, ego_age_s=torch.full((4, 1), .04),
        ego_valid=torch.tensor([[False], [True], [True], [False]]))
    evidence = SimpleNamespace(start=start, sequence=sequence, segments=((0, 1), (1, 3)))
    windows = [evidence]
    if physical_split:
        def part(a, b):
            seq = {k: v[a:b + (len(v) == 4)] for k, v in sequence.items()}
            return SimpleNamespace(start=start, sequence=seq, segments=((0, b - a),))
        windows = [part(0, 1), part(1, 3)]
    private = _generator()
    before = torch.random.get_rng_state()
    histories, states, increments = [], [], []
    with torch.no_grad():
        z = r.encode_command_start(obs, source, valid, commands[:, 0], **start_ego, generator=private).latent
        for t, command in enumerate(commands.unbind(1)):
            histories.append((obs, source, valid))
            states.append(z)
            _, action = r.policy_step(obs, source, valid, command)
            increments.append(r.model.motion(z, action)[0])
            if t == 2:
                break
            j = slice(t + 1, t + 2)
            z, _, _ = r.model.posterior(z, env[t:t + 1], real[j],
                **{name: sequence[name][j] for name in start_ego}, generator=private)
            obs = torch.cat((obs[:, 1:], real[None, j]), 1)
            source = torch.cat((source[:, 1:], previous[None, t:t + 1]), 1)
            valid = torch.cat((valid[:, 1:], valid[:, -1:]), 1)
    # Segment two is expressed in its own initial heading, independent of
    # segment one's turn. Its *sensitivity* still depends on the first tick.
    a, b, c = increments
    expected = torch.cat((a, torch.stack((b[0] + b[2].cos()*c[0] - b[2].sin()*c[1],
        b[1] + b[2].sin()*c[0] + b[2].cos()*c[1], b[2] + c[2]))))
    deployed, motion = r.policy_step, r.model.motion
    tick = 0
    def first_tick_parameters(o, s, mask, cmd):
        for value, captured in zip((o, s, mask), histories[tick]):
            torch.testing.assert_close(value, captured)
        if tick == 0:
            return deployed(o, s, mask, cmd)
        assert o.requires_grad and s.requires_grad
        # Any later segment sensitivity must now have travelled through time,
        # not been supplied by re-querying the same Planner parameters locally.
        with _frozen_model(r.policy):
            return deployed(o, s, mask, cmd)
    def measured_motion(z, env_action):
        nonlocal tick
        torch.testing.assert_close(z.state, states[tick].state)
        torch.testing.assert_close(z.belief, states[tick].belief)
        if tick:
            assert z.state.requires_grad and z.belief.requires_grad
        tick += 1
        return motion(z, env_action)
    monkeypatch.setattr(r, "policy_step", first_tick_parameters)
    monkeypatch.setattr(r.model, "motion", measured_motion)
    params = list(adapter_parameters(r.policy).values())
    predicted, jacobian = r.linearize_anchored_windows(windows, parameters=params, generator=_generator())
    torch.testing.assert_close(predicted, expected)
    assert jacobian.shape == (6, sum(p.numel() for p in params))
    assert jacobian[3:].abs().amax() > 0
    assert all(p.grad is None for p in (*r.model.parameters(), *r.policy.parameters()))
    assert torch.equal(before, torch.random.get_rng_state())
