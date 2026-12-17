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
from unilab.algos.torch.sttt.path_following.planner_samples import window_samples
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel
from unilab.algos.torch.sttt.world_model.command_online import CommandLoRAUpdater, CommandOnlineConfig


@pytest.fixture
def learner_case(tmp_path, request):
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
            mode = getattr(request, 'param', 'recursive_v5')
            ensemble = mode == 'ensemble'
            updater = CommandLoRAUpdater(LoadedWorldModel(model, contract, {}), runtime,
                CommandOnlineConfig(lora_rank=2, lora_alpha=2., sigma2=.01,
                    algorithm='anchored' if mode in ('ensemble', 'kernel') else mode, warmup_windows=1,
                    wm_replay_mode='kernel_dopt' if mode == 'kernel' else 'none',
                    wm_replay_draws=2 if mode == 'kernel' else 1,
                    wm_ensemble_size=2 if ensemble else 1, wm_prior_scale=.25 if ensemble else None,
                    planner_batch_windows=2 if mode in ('ensemble', 'kernel') else 4), **proves)
            obs, actions, mask = query.observation_history, query.action_history, query.history_valid_mask
            start = CommandStart(obs, actions, mask, query.command, obs.new_zeros(1, 4, 3),
                                 torch.zeros(1, 4, 1, dtype=torch.bool), obs.new_zeros(1, 4, 1),
                                 obs.new_tensor([.5, .1, 0.]))
            seq = sequence(seed=8, steps=2)
            seq['observations'][0] = obs[0, -1].numpy()
            seq['commands'][0] = query.command[0].numpy()
            if updater.config.algorithm == 'recursive_v5':
                seq['commands'][1, :3] = [-.1, -.25, .4]
            window = CommandWindow(1, 0, start, seq, integrate_command_window(seq['commands'], seq['timestamps_ns']),
                seq['window_delta'][0], *updater.actor_snapshot(), pose(0), pose(2, y=.004), ((0, 2),),
                seq['window_delta'], integrate_command_window(seq['commands'], seq['timestamps_ns'])[None],
                query.planner_future.detach().expand(2, -1, -1).clone())
            yield updater, window, restore_factory, proves
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize('schema', [1, 2, 6, 7])
def test_delayed_command_window_uses_execution_actor_post_wm_and_resumes_exactly(learner_case, tmp_path, monkeypatch, schema):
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
        _write_calibration_window(stream, window, first, settings=learner.config)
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
    if schema < 3:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        payload['schema_version'] = schema
        payload['config'] = {k: payload['config'][k] for k in (
            'lora_rank', 'lora_alpha', 'wm_learning_rate', 'max_grad_norm', 'action_weight',
            'motion_xy_tolerance_m', 'motion_yaw_tolerance_rad', 'ridge', 'max_step_norm',
            'tile_size', 'axis_weights', 'sigma2', 'rollout_seed')}
        if schema == 1:
            del payload['deployment_gait_frequency_hz']
        torch.save(payload, path)
    elif schema == 6:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        payload['schema_version'] = 6
        payload['config']['anchor_limit'] = .025
        torch.save(payload, path)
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


@pytest.mark.parametrize('learner_case', ['anchored'], indirect=True)
def test_wm_only_publications_resume_with_executed_anchor_and_unchanged_planner(learner_case, tmp_path):
    learner, window, factory, identity = learner_case
    before = learner.actor_snapshot()[1].clone()
    wm = {n: p.clone() for n, p in adapter_parameters(learner.inference_model).items()}
    first = learner.update_window(window)
    assert first.diagnostics['status'] == 'warmup' and learner.publish()
    assert learner.published_version == 0
    assert any(not torch.equal(wm[n], p) for n, p in adapter_parameters(learner.inference_model).items())
    for i in range(1, 5):
        seq = {**window.sequence, 'timestamps_ns': window.sequence['timestamps_ns'] + pose(2*i).timestamp_ns}
        met = replace(window, window_id=i, sequence=seq, start_pose=pose(2*i, y=.004*i),
                      end_pose=pose(2*i+2, y=.004*(i+1)))
        if i != 4:
            assert learner.update_window(met).diagnostics['status'] == 'collecting'
            assert learner.publish() and learner.published_version == 0
    second = learner.update_window(met)
    assert second.diagnostics['status'] == 'on_target' and second.diagnostics['trajectory_written']
    assert learner.publish()
    path = tmp_path / 'wm-only.pt'
    learner.save(path)
    restored = CommandLoRAUpdater.restore(path, factory, expected_contract=learner.contract, **identity)
    assert restored.update_counters() == {'wm_updates': 5, 'planner_updates': 0}
    torch.testing.assert_close(restored.actor_snapshot()[1], before, atol=0, rtol=0)
    clip, = restored.solver.memory.clips
    assert clip.identity == (window.sequence_id, 1)
    torch.testing.assert_close(clip.theta, before, atol=0, rtol=0)
    torch.testing.assert_close(clip.measured, torch.as_tensor(window.segment_measured).expand(4, -1))
    torch.testing.assert_close(clip.target, torch.as_tensor(window.segment_targets).expand(4, -1))
    refs = clip.anchors().reference
    torch.testing.assert_close(refs, met.references[:1].expand_as(refs), atol=0, rtol=0)


@pytest.mark.parametrize('learner_case', ['anchored'], indirect=True)
@pytest.mark.parametrize('offset, expected', [(.01, 'on_target'), (.03, 'wm_prefit_unreliable')])
def test_prefit_gate_keeps_wm_learning(learner_case, monkeypatch, offset, expected):
    learner, window, _, _ = learner_case
    learner.config = learner.solver.config = replace(learner.config, wm_prefit_x_tolerance_m=.02)
    fit = learner._fit_wm
    def record(w, batch, seed):
        metrics = fit(w, batch, seed)
        metrics['wm_prefit_real_actions_delta'][0] = float(w.measured_delta[0]) + (-1)**w.window_id * offset
        return metrics
    monkeypatch.setattr(learner, '_fit_wm', record)
    for i in range(5):
        w = replace(window, window_id=i, sequence={**window.sequence,
                    'timestamps_ns': window.sequence['timestamps_ns'] + pose(2*i).timestamp_ns},
                    start_pose=pose(2*i), end_pose=pose(2*i+2))
        result = learner.update_window(w)
        learner.publish()
    assert result.diagnostics['status'] == expected
    assert result.diagnostics['wm_prefit_x_mae_m'] == pytest.approx(offset)
    assert learner.wm_updates == 5 and learner.published_version == 0


@pytest.mark.parametrize('learner_case', ['ensemble', 'kernel'], indirect=True)
def test_wm_replays_execution_actor_and_resumes_partial_group(learner_case, tmp_path, monkeypatch):
    learner, window, factory, identity = learner_case
    def next_window(index, version, theta):
        seq = {**window.sequence, 'timestamps_ns': window.sequence['timestamps_ns'] + pose(2*index).timestamp_ns,
               'actions': window.sequence['actions'] + index}
        return replace(window, sequence=seq, window_id=index, start_pose=pose(2*index, y=.004*index),
                       end_pose=pose(2*index+2, y=.004*(index+1)), actor_version=version, theta_exec=theta)

    assert learner.update_window(window).diagnostics['status'] == 'warmup'
    assert learner.publish() and learner.published_version == 0
    # Install a known second execution version; the recorded windows must keep different action teachers.
    learner.solver.theta = learner.solver.theta + .002
    learner.solver.version = 1
    assert learner.publish()
    version, theta = learner.actor_snapshot()
    second = next_window(1, version, theta)
    observed = []
    weights = []
    loss = learner._wm_loss
    def capture(rollout, history, batch, rng):
        observed.append((rollout, batch['actions'][0, 0, 0].item(),
                         learner.layout.flatten(adapter_parameters(rollout.policy))))
        value, metrics = loss(rollout, history, batch, rng)
        value.register_hook(lambda grad: weights.append(float(grad)))
        return value, metrics
    with monkeypatch.context() as patch:
        patch.setattr(learner, '_wm_loss', capture)
        assert learner.update_window(second).diagnostics['status'] == 'collecting'
    assert {r for r, _, _ in observed} == set(learner.member_rollouts)
    if learner.wm_pool is not None:
        assert weights == [.5, .5]
        assert all(int(state['step']) == 2 for state in learner.model_optimizer.state.values())
        torch.testing.assert_close(learner.layout.flatten(learner._actor), second.theta_exec, atol=0, rtol=0)
    for rollout in learner.member_rollouts:
        teachers = {value: actor for r, value, actor in observed if r is rollout}
        for real in (window, second):
            torch.testing.assert_close(teachers[real.sequence['actions'][0, 0].item()], real.theta_exec, atol=0, rtol=0)
    assert learner.publish()
    path = tmp_path / 'half-batch-v8.pt'
    learner.save(path)
    kwargs = dict(expected_contract=learner.contract, **identity)
    frozen = CommandLoRAUpdater.restore(path, factory, frozen=True, **kwargs)
    assert frozen.update_counters() == {'wm_updates': 2, 'planner_updates': 1}
    torch.testing.assert_close(frozen.inference_model.state_dict(), learner.inference_model.state_dict(), atol=0, rtol=0)
    third = next_window(2, version, theta)
    with pytest.raises(RuntimeError, match='frozen playback only'):
        frozen.update_window(third)
    resumed = CommandLoRAUpdater.restore(path, factory, **kwargs)
    with pytest.raises(ValueError, match='collection order'):
        resumed.update_window(second)
    for current in (learner, resumed):
        result = current.update_window(third)
        assert result.diagnostics['batch_window_ids'] == [1, 2] and result.diagnostics['status'] == 'on_target'
        assert result.diagnostics['wm_updates'] == 3
        if current.wm_pool is not None:
            assert result.diagnostics['wm_replay_weights'] == [.5, .25, .25]
            assert set(result.diagnostics['wm_replay_keys']) == {(1, 0), (1, 1)}
            assert all(int(state['step']) == 3 for state in current.model_optimizer.state.values())
    for a, b in zip(learner.member_rollouts, resumed.member_rollouts, strict=True):
        torch.testing.assert_close(a.model.state_dict(), b.model.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize('learner_case', ['ensemble'], indirect=True)
def test_current_ensemble_cost_uses_member_variance_without_archive_velocity(learner_case):
    learner, window, *_ = learner_case
    learner.update_window(window)
    measured = window.segment_targets + .02
    refs = learner.solver.reference(window.theta_exec, window_samples(window)).detach()
    for i in (1, 2):
        seq = {**window.sequence, 'window_delta': measured,
               'timestamps_ns': window.sequence['timestamps_ns'] + pose(2*i).timestamp_ns}
        w = replace(window, window_id=i, sequence=seq, start=replace(window.start, velocity=None),
                    start_pose=pose(2*i), end_pose=pose(2*i+2), references=refs,
                    measured_delta=measured[0], segment_measured=measured)
        result = learner.update_window(w)
    diag = result.diagnostics
    assert not diag['trajectory_written']
    mean = torch.tensor(diag['ensemble_nl_delta_mean'])
    var = torch.tensor(diag['ensemble_nl_delta_std']).square()
    assert bool(var.any())
    expected = .5 * (((mean + .02).square() + var) @ torch.tensor(learner.config.axis_weights)).mean()
    assert diag['nl_task_after'] == pytest.approx(expected.item(), rel=1e-4)
    torch.testing.assert_close(learner.layout.flatten(learner._actor), learner.solver.theta, atol=0, rtol=0)


def archived_anchored_checkpoint(source, destination, version):
    """Build the historical file layout without importing a retired calibration algorithm."""
    payload = torch.load(source, map_location='cpu', weights_only=True)
    config = payload['config']
    config['anchor_limit'] = .025
    if version == 6:
        payload['schema_version'] = 6
        payload['solver']['trajectory_memory'].pop('clips')  # Frozen playback must not consume old replay data.
        torch.save(payload, destination)
        return
    del config['trajectory_capacity'], config['velocity_scales']
    config.update(bucket_dead=(.02, .02, .03), bucket_fast=(.4, .2, .4), bucket_capacity=8)
    if version == 3:
        del config['planner_batch_windows']
    if version == 5:
        config.update(slow_yaw_rate=.17453292519943295, slow_yaw_min_angle=.03490658503988659,
                      slow_yaw_relative_tolerance=.2)
    solver = payload['solver']
    del solver['trajectory_memory']
    solver['memory'] = {'capacity': config['bucket_capacity'], 'deadband': config['bucket_dead'],
                        'fast_threshold': config['bucket_fast'],
                        'slots': [{'key': ((1, 0, 0), False), 'marked': True, 'samples': None}]}
    if version == 5:
        solver['decelerating_turns'] = {}
    payload['schema_version'] = version
    torch.save(payload, destination)


@pytest.mark.parametrize('version', [3, 4, 5, 6])
@pytest.mark.parametrize('learner_case', ['anchored'], indirect=True)
def test_bucket_checkpoint_is_read_only_and_checks_actor_identity(learner_case, tmp_path, version):
    learner, window, factory, identity = learner_case
    learner.update_window(window)
    learner.publish()
    source, path = tmp_path / 'paired.pt', tmp_path / 'archive.pt'
    learner.save(source)
    archived_anchored_checkpoint(source, path, version)
    kwargs = dict(expected_contract=learner.contract, **identity)
    with pytest.raises(ValueError, match='frozen playback only'):
        CommandLoRAUpdater.restore(path, factory, **kwargs)
    frozen = CommandLoRAUpdater.restore(path, factory, frozen=True, **kwargs)
    torch.testing.assert_close(frozen.actor_snapshot()[1], learner.actor_snapshot()[1], atol=0, rtol=0)
    restored_wm = adapter_parameters(frozen.inference_model)
    for name, value in adapter_parameters(learner.inference_model).items():
        torch.testing.assert_close(restored_wm[name], value, atol=0, rtol=0)
    assert not frozen.solver.memory.clips
    with pytest.raises(RuntimeError, match='frozen playback only'):
        frozen.update_window(window)
    with pytest.raises(RuntimeError, match='cannot save'):
        frozen.save(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    payload['solver']['names'].reverse()
    torch.save(payload, path)
    with pytest.raises(ValueError, match='layout'):
        CommandLoRAUpdater.restore(path, factory, frozen=True, **kwargs)
