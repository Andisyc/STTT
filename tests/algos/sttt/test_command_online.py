"""One CPU command window at a time, with real WM, Planner and Tracker (no simulator)."""
from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest
import torch

from test_latent_world_model import captured_query, parts, pose, sequence
from unilab.algos.torch.sttt.path_following.collection import CommandStart, CommandWindow, integrate_command_window
from unilab.algos.torch.sttt.path_following.command_evaluation import _write_calibration_window
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel
from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater, CommandOnlineConfig


@pytest.fixture
def learner_case(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(27)
            case, profile, contract, model, factory = parts(tmp_path / 'case')
            query, _ = captured_query(case, profile)
            runtime = factory(model)
            # Keep an independent deployment, with the same calibrated Tracker, for restore.
            clean_policy = copy.deepcopy(case.policy)
            def restore_factory(m):
                rollout = factory(m)
                rollout.policy = copy.deepcopy(clean_policy)
                return rollout
            proves = dict(tracker_sha256='a' * 64, wm_sha256='b' * 64)
            updater = CommandLoRAUpdater(LoadedWorldModel(model, contract, {}), runtime,
                CommandOnlineConfig(lora_rank=2, lora_alpha=2., sigma2=.01), **proves)
            obs, actions, mask = query.observation_history, query.action_history, query.history_valid_mask
            start = CommandStart(obs, actions, mask, query.command, obs.new_zeros(1, 4, 3),
                                 torch.zeros(1, 4, 1, dtype=torch.bool), obs.new_zeros(1, 4, 1))
            seq = sequence(seed=8, steps=2)
            seq['observations'][0] = obs[0, -1].numpy()
            seq['commands'][0] = query.command[0].numpy()
            seq['commands'][1, :3] = [-.1, -.25, .4]
            window = CommandWindow(1, 0, start, seq, integrate_command_window(seq['commands'], seq['timestamps_ns']),
                seq['window_delta'][0], *updater.actor_snapshot(), pose(0), pose(2, y=.004))
            yield updater, window, restore_factory, proves
    finally:
        torch.set_num_threads(threads)


def test_delayed_command_window_uses_execution_actor_post_wm_and_resumes_exactly(learner_case, tmp_path, monkeypatch):
    learner, window, factory, identity = learner_case
    theta0 = window.theta_exec.clone()
    live = adapter_parameters(learner.live_policy)
    wm0 = {k: v.detach().clone() for k, v in adapter_parameters(learner.inference_model).items()}
    tracker0 = copy.deepcopy(learner.live_policy.idm.state_dict())
    for name, param in live.items():
        assert bool(param.any()) == ('_A.' in name)
    torch.testing.assert_close(learner.layout.flatten(live), theta0, atol=0, rtol=0)

    # The first H WM calls must use ENV actions, not Tracker proposals or SOURCE history.
    fed = []
    tap = learner.model.motion_head.register_forward_pre_hook(lambda _, args: fed.append(args[-1].detach().clone()))
    try:
        first = learner.update_window(window)
    finally:
        tap.remove()
    torch.testing.assert_close(torch.stack(fed[:2], 1), learner.model.normalize_action(
        torch.as_tensor(window.sequence['actions'])[None]), atol=0, rtol=0)
    assert first.diagnostics['action_count'] == 1 and first.action_loss > 0.
    assert first.diagnostics['exec_version'] == 0 and first.diagnostics['new_version'] == 1
    logfile = tmp_path / 'calibration.windows.jsonl'
    with logfile.open('x') as stream:
        _write_calibration_window(stream, window, first)
        logged = json.loads(logfile.read_text())
    assert logged['end_ns'] - logged['start_ns'] == round(1e9 * learner.ctrl_dt * learner.window_steps)
    measured = torch.tensor(logged['measured_delta'])
    torch.testing.assert_close(measured, torch.as_tensor(window.measured_delta).to(measured))
    scale = measured.new_tensor([learner.config.motion_xy_tolerance_m] * 2 + [learner.config.motion_yaw_tolerance_rad])
    prefit = torch.tensor(logged['wm_prefit_real_actions_delta'])
    assert ((prefit - measured) / scale).square().mean().item() == pytest.approx(logged['motion_loss'])
    theta1 = learner.solver.theta.clone()
    assert not torch.equal(theta0, theta1)
    # Solver and WM can advance while an entire real window continues to execute at v0.
    torch.testing.assert_close(learner.layout.flatten(live), theta0, atol=0, rtol=0)
    for name, value in adapter_parameters(learner.inference_model).items():
        torch.testing.assert_close(value, wm0[name], atol=0, rtol=0)
    assert any(not torch.equal(value, wm0[name]) for name, value in adapter_parameters(learner.model).items())
    assert learner.publish() and learner.published_version == 1
    torch.testing.assert_close(window.theta_exec, theta0, atol=0, rtol=0)
    torch.testing.assert_close(learner.layout.flatten(live), theta1, atol=0, rtol=0)
    for name, value in adapter_parameters(learner.inference_model).items():
        torch.testing.assert_close(value, adapter_parameters(learner.model)[name], atol=0, rtol=0)

    path = tmp_path / 'paired.pt'
    learner.save(path)
    with pytest.raises(ValueError, match='different deployment'):
        CommandLoRAUpdater.restore(path, factory, expected_contract=learner.contract,
            **{**identity, 'tracker_sha256': 'c' * 64})
    resumed = CommandLoRAUpdater.restore(path, factory, expected_contract=learner.contract, **identity)
    torch.testing.assert_close(learner.solver.P, resumed.solver.P, atol=0, rtol=0)
    torch.testing.assert_close(resumed.actor_snapshot()[1], theta1, atol=0, rtol=0)

    delayed = replace(window, window_id=1)
    for current in (learner, resumed):
        teachers = []
        policy_step = current.rollout.policy_step
        def observe_teacher(*args, **kwargs):
            params = adapter_parameters(current.policy)
            if not any(p.requires_grad for p in params.values()):
                teachers.append(current.layout.flatten(params))
            return policy_step(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(current.rollout, 'policy_step', observe_teacher)
            result = current.update_window(delayed)
        # Both real and substituted-body targets run the frozen execution actor, not current theta1.
        assert len(teachers) == 2
        for teacher in teachers:
            torch.testing.assert_close(teacher, theta0, atol=0, rtol=0)
        torch.testing.assert_close(result.planner_step, current.solver.theta - theta1, atol=0, rtol=0)
        diag = result.diagnostics
        assert (diag['exec_version'], diag['old_version'], diag['new_version']) == (0, 1, 2)
        # Independent post-step query of the fitted WM, deliberately at stale theta0.
        rng = torch.get_rng_state().clone()
        pred, correction = current.predict_heldout(delayed, theta0, direction=theta1 - theta0, seed=diag['seed'])
        torch.testing.assert_close(pred, torch.tensor(diag['prediction_exec']), atol=0, rtol=0)
        torch.testing.assert_close(torch.tensor(diag['rebased_error']),
            torch.tensor(diag['measured_error']) + correction, atol=1e-7, rtol=1e-6)
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(current.layout.flatten(adapter_parameters(current.policy)), current.solver.theta, atol=0, rtol=0)
        for name, value in current.policy.idm.state_dict().items():
            torch.testing.assert_close(value, tracker0[name], atol=0, rtol=0)
        assert all(p.grad is None for p in current.policy.parameters())
        with pytest.raises(ValueError, match='collection order'):
            current.update_window(delayed)
        assert current.publish()

    # Same continuation depends on the persisted WM Adam moments, every Q/V factor and full P.
    torch.testing.assert_close(resumed.actor_snapshot()[1], learner.actor_snapshot()[1], atol=0, rtol=0)
    torch.testing.assert_close(resumed.solver.P, learner.solver.P, atol=0, rtol=0)
    for name, value in adapter_parameters(learner.model).items():
        torch.testing.assert_close(value, adapter_parameters(resumed.model)[name], atol=0, rtol=0)
