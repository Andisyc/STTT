"""Closed-loop command replay and the Planner's sampled-WM surrogate derivative; no simulation."""
import math
from dataclasses import replace

import pytest
import torch

from test_planner_critic_updates import numerical_rollout
from unilab.algos.torch.distill.fada.runtime_policy import invoke_fada_idm, invoke_fada_planner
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
