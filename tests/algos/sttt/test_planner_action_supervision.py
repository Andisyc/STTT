"""Numerical Planner/Tracker I/O and gradient checks; no simulation or training."""
import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from test_latent_world_model import legacy_case, model_config, parts, sequence
from unilab.algos.torch.distill.fada.official_playback import OfficialFADAPlaybackController
from unilab.algos.torch.distill.fada.playback import FADAPlaybackController
from unilab.algos.torch.distill.fada.runtime_policy import invoke_fada_idm, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, inject_planner_lora, inject_wm_lora
from unilab.algos.torch.sttt.path_following.planner_losses import (
    action_consistency_loss, identification_loss, planner_control_loss, rolling_command_action_loss,
)
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.action_supervision import build_policy_start_history, rolling_action_consistency_loss
from unilab.algos.torch.sttt.world_model.learner import WorldModelLearner
from unilab.algos.torch.sttt.world_model.losses import pretraining_loss
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel
from unilab.algos.torch.sttt.world_model.planner_diagnostics import identification_metrics
from unilab.algos.torch.sttt.world_model.pretraining_data import collate_pretraining_sequences, select_pretraining_batch


@pytest.fixture(params=["official", "legacy"])
def decisions(tmp_path, request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(72)
            yield _decisions(tmp_path, request.param)
    finally:
        torch.set_num_threads(threads)


def _decisions(directory, family):
    queries = []

    def capture(query):
        queries.append(replace(query, observation_history=query.observation_history.clone(),
                               action_history=query.action_history.clone(), history_valid_mask=query.history_valid_mask.clone()))
        return query.planner_future

    if family == "legacy":
        case, profile = legacy_case(directory / "case")
        model = LatentWorldModel(replace(model_config(), obs_dim=66)).eval()
        rollout = PlannerTrackerRollout(model, case.policy, profile, profile.preprocessing,
            target_joint_names=list(reversed(profile.joint_names)), target_default_joint_angles=[.1] * 29,
            target_action_scale=[.7] * 29)
        controller = FADAPlaybackController(case.policy, device="cpu", profile=profile, future_transform=capture)
    else:
        case, profile, _, model, factory = parts(directory / "case")
        rollout = factory(model)
        controller = OfficialFADAPlaybackController(case.policy, device="cpu", profile=profile,
            target_joint_names=list(reversed(profile.joint_names)), future_transform=capture)
    sources, observations = [], []
    for t in range(5):
        angle = t * 2 * math.pi * profile.gait_frequency * profile.ctrl_dt
        observation = torch.linspace(-.1, .1, rollout.spec.obs_dim)[None] + .05 * t
        velocity = [.4 - .1 * t, .04 * t, -.05 * t]
        if family == "legacy":
            observation[:, 64:] = torch.tensor([angle, angle + math.pi])
            command = torch.tensor([velocity])
        else:
            # Real command phase need not equal one extrapolated at the replay start.
            angle += .15 * t
            command = torch.tensor([[*velocity, math.sin(angle), -math.sin(angle), math.cos(angle), -math.cos(angle)]])
        observations.append(observation)
        if t < 4:
            sources.append(controller.act_projected(observation, command))
    reference = ReferenceTrajectory.generate(TrajectoryConfig(kind="circle", length_m=3., radius_m=.7, samples=120))
    state = PathState(reference, torch.zeros(1, 3), torch.zeros(1))
    start = rollout.encode_start(queries[0], errors=state.errors(), previous_residual=torch.zeros(1, 29), path_state=state)
    source = torch.stack(sources, 1)
    batch = {"observations": torch.stack(observations, 1), "source_actions": source, "actions": rollout.source_to_env(source),
             "commands": torch.stack([query.command for query in queries], 1), "terminal": torch.zeros(1, 4, dtype=torch.bool),
             "is_first": torch.tensor([[True, False, False, False, False]]), "window_start": torch.tensor([[0]]),
             "window_end": torch.tensor([[4]]), "window_valid": torch.tensor([[False]]), "window_delta": torch.zeros(1, 1, 3)}
    return rollout, queries, start, batch


def _playback_action(rollout, query, observation):
    future = invoke_fada_planner(rollout.policy, rollout.spec, observation, query.action_history,
                                query.command, history_valid_mask=query.history_valid_mask)
    source = invoke_fada_idm(rollout.policy.idm, rollout.spec, observation, query.action_history,
                            query.command, future, history_valid_mask=query.history_valid_mask)[:, 0]
    if rollout.profile.clip_actions is not None:
        source = source.clamp(-rollout.profile.clip_actions, rollout.profile.clip_actions)
    return rollout.source_to_env(source)


def test_dense_actions_use_only_newest_prediction_at_actual_next_decisions(decisions):
    rollout, queries, start, batch = decisions
    inject_wm_lora(rollout.model, rank=2, alpha=2.)
    inject_planner_lora(rollout.policy, rank=2, alpha=2.)
    with torch.no_grad():
        # Learner differs from the policy which collected the source actions.
        for name, weight in adapter_parameters(rollout.policy).items():
            if "_B." in name:
                weight.fill_(.2)
    for key in ("observations", "source_actions", "commands"):
        batch[key].requires_grad_()
    losses = identification_loss(rollout.model, start.latent, batch, xy_tolerance_m=.1, yaw_tolerance_rad=.1)
    prediction = losses["body_prediction"]
    prediction.retain_grad()
    actual = action_consistency_loss(rollout, start, batch, losses)
    with torch.no_grad():
        differences = []
        for t, query in enumerate(queries[1:]):
            imagined = query.observation_history.clone()
            # Legacy observation channels 64:66 are the source gait clock.
            imagined[:, -1, :64] = prediction[:, t, :64]
            differences.append(_playback_action(rollout, query, imagined) - _playback_action(rollout, query, query.observation_history))
        expected = torch.stack(differences).square().mean()
    assert actual["action_count"].item() == 3
    torch.testing.assert_close(actual["action_loss"], expected, atol=1e-7, rtol=1e-4)
    metrics = identification_metrics({**losses, **actual}, [False])
    assert metrics["action_count"] == 3 and metrics["action_loss"] > 0
    actual["action_loss"].backward()
    assert all(p.grad is None for p in rollout.policy.parameters())
    assert all(p.requires_grad for p in adapter_parameters(rollout.policy).values())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter_parameters(rollout.model).values())
    assert all(batch[key].grad is None for key in ("observations", "source_actions", "commands"))
    assert not prediction.grad[:, -1].any() and not prediction.grad[..., 64:].any()


def test_terminal_reset_and_unlabelled_tail_excluded(decisions):
    rollout, _, start, batch = decisions
    prediction = batch["observations"][:, 1:].clone().requires_grad_()
    losses = {"body_prediction": prediction, "body_valid": torch.ones_like(batch["terminal"])}
    for field, index in (("terminal", 1), ("is_first", 2)):
        invalid = batch[field].clone()
        invalid[:, index] = True
        masked = action_consistency_loss(rollout, start, {**batch, field: invalid}, losses)
        assert masked["action_count"].item() == 1
        assert masked["action_loss"].item() == pytest.approx(0., abs=1e-11)
    invalid_body = torch.tensor([[True, False, True, True]])
    assert action_consistency_loss(rollout, start, batch, {**losses, "body_valid": invalid_body})["action_count"].item() == 2
    single = {key: batch[key][:, :2 if key in {"observations", "is_first"} else 1]
              for key in ("observations", "is_first", "terminal", "source_actions", "commands")}
    tail = action_consistency_loss(rollout, start, single, {key: value[:, :1] for key, value in losses.items()})
    assert tail["action_count"].item() == 0 and tail["action_loss"].item() == 0
    tail["action_loss"].backward()
    assert not prediction.grad.any()


def test_terminal_query_matches_next_policy_action_without_next_transition(decisions):
    rollout, _, start, _ = decisions
    inject_planner_lora(rollout.policy, rank=2, alpha=2.)
    h = 3
    velocities = torch.tensor([[[.1, -.03, .0], [.2, -.05, .1], [.3, -.07, .2]]])
    options = {"actor": None, "horizon_windows": 1, "update_reference_commands": False}
    rng = torch.get_rng_state()
    baseline = rollout.run(start, window_steps=h, velocity_commands=velocities, **options)
    after_h = torch.get_rng_state()
    assert baseline.terminal_action is None and baseline.terminal_path is None
    torch.set_rng_state(rng)
    result = rollout.run(start, window_steps=h, velocity_commands=velocities, terminal_query=True, **options)
    assert torch.equal(torch.get_rng_state(), after_h)
    torch.testing.assert_close(result.final_latent.feature(), baseline.final_latent.feature())
    path = start.path_state
    for motion in baseline.body_delta.unbind(1):
        path = path.advance(motion)
    torch.testing.assert_close(result.terminal_path.pose, path.pose)
    torch.testing.assert_close(result.terminal_path.progress, path.progress)
    _, terminal_velocity = path.reference.local_segment(path.progress, 1, rollout.profile.ctrl_dt)
    torch.set_rng_state(rng)
    oracle = rollout.run(start, window_steps=h + 1, velocity_commands=torch.cat((velocities, terminal_velocity), 1), **options)
    torch.testing.assert_close(result.terminal_action, oracle.actions[:, h])
    result.terminal_action.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter_parameters(rollout.policy).values())
    assert all(p.grad is None for p in (*rollout.model.parameters(), *rollout.policy.idm.parameters()))


def test_control_loss_uses_same_horizon_scale_for_stage_and_continuation():
    origin, target = torch.zeros(1, 3), torch.zeros(1, 3, 3)
    motion = torch.tensor([[[1., 0., 0.], [1., 0., 0.]]])
    continuation = torch.tensor([6.], requires_grad=True)
    loss = planner_control_loss(origin, motion, target, continuation, gamma=.5, position_tolerance_m=1., heading_tolerance_rad=1.)
    assert loss.item() == pytest.approx((1/3 + .5 * 4/3 + .25 * 6) / 2)
    loss.backward()
    assert continuation.grad.item() == pytest.approx(.25 / 2)


def _policy_crops(rollout, record, origins, steps=4):
    raw = sequence(steps=steps)
    for key in ("observations", "commands", "source_actions", "actions"):
        values = record[key][0].detach()
        length = steps + int(key == "observations")
        raw[key] = values[torch.arange(length) % len(values)].numpy()
    # Measured physical action can include interventions; it is NOT the teacher label.
    raw["actions"] = raw["actions"] + .7
    contract = {"data": {"window_steps": 1, "history_length": rollout.spec.history_length,
                         "observation_dim": rollout.spec.obs_dim, "command_dim": rollout.spec.command_dim}}
    return collate_pretraining_sequences([("episode", raw, t) for t in origins], contract,
                                         rollout_windows=steps, include_source_history=True)


def test_offline_rolling_history_matches_playback_and_backpropagates_earlier_frames(decisions):
    rollout, queries, _, record = decisions
    crop = _policy_crops(rollout, record, [0, 2])
    obs, source, valid = build_policy_start_history(crop, rollout)
    for row, t in enumerate((0, 2)):
        torch.testing.assert_close(obs[row], queries[t].observation_history[0])
        torch.testing.assert_close(source[row], queries[t].action_history[0])
        torch.testing.assert_close(valid[row], queries[t].history_valid_mask[0])
    torch.testing.assert_close(crop.previous_action[1], record["actions"][0, 1] + .7)
    crop = select_pretraining_batch(crop, slice(0, 1))
    for key in ("observations", "source_actions", "commands"):
        crop.sequence[key].requires_grad_()
    prediction = crop.sequence["observations"][:, 1:].detach().clone()
    prediction[:, 0, :64] += .4
    prediction[..., 64:] += 2.7  # perturb every decoded legacy clock, including unedited frames
    prediction.requires_grad_()
    actual = rolling_action_consistency_loss(rollout, crop, prediction)
    differences = []
    for t, query in enumerate(queries[1:], 1):
        imagined = query.observation_history.clone()
        # Only o[1] differs. At decisions 2 and 3 it is not the newest frame.
        imagined[:, -t, :64] = prediction[:, 0, :64]
        with torch.no_grad():
            target = _playback_action(rollout, query, query.observation_history)
        differences.append((_playback_action(rollout, query, imagined) - target).square().mean())
    expected = torch.stack(differences).mean()
    assert actual["action_count"] == 3 and sum(differences[1:]).item() > 0
    torch.testing.assert_close(actual["action_loss"], expected, atol=1e-9, rtol=2e-4)
    expected_grad, = torch.autograd.grad(expected, prediction)
    actual["action_loss"].backward()
    torch.testing.assert_close(prediction.grad[:, 0], expected_grad[:, 0], atol=1e-8, rtol=2e-4)
    assert prediction.grad[:, 0].abs().sum() > 0
    assert not prediction.grad[:, -1].any() and not prediction.grad[..., 64:].any()
    assert all(p.grad is None for p in rollout.policy.parameters())
    assert all(crop.sequence[key].grad is None for key in ("observations", "source_actions", "commands"))


def test_cached_teacher_matches_playback_at_overlapping_and_padded_crops(decisions, tmp_path):
    from unilab.algos.torch.sttt.world_model.pretraining_data import PretrainingSequenceSampler
    from unilab.algos.torch.sttt.world_model.sequence_data import SequenceDatasetWriter

    rollout, queries, _, record = decisions
    raw = sequence(steps=4)
    for key in ("observations", "commands", "actions", "source_actions"):
        raw[key] = record[key][0].detach().numpy()
    raw["actions"] = raw["actions"] + .7
    contract = {"data": {"window_steps": 1, "history_length": rollout.spec.history_length,
                         "ctrl_dt": float(raw["timestamps_ns"][1] - raw["timestamps_ns"][0]) * 1e-9,
                         "observation_dim": rollout.spec.obs_dim, "command_dim": rollout.spec.command_dim,
                         "observation_contract": rollout.spec.observation_contract}}
    with SequenceDatasetWriter(tmp_path / "data", contract) as writer:
        writer.append(raw)
    sampler = PretrainingSequenceSampler(tmp_path / "data", rollout_windows=4, include_source_history=True)
    indices = [2, 0, 3, 2]
    before = sampler.sample_indices(indices)
    sampler.cache_teacher_actions(rollout, chunk_size=2)
    sampler.preload()
    after = sampler.sample_indices(indices)
    measured = torch.cat([_playback_action(rollout, q, q.observation_history) for q in queries[1:]])
    torch.testing.assert_close(after.teacher_env_actions[1], measured)
    torch.testing.assert_close(after.teacher_env_actions[0, 0], measured[-1])
    assert not after.teacher_env_actions[2].any()
    gradients = []
    for batch in (before, after):
        prediction = (batch.sequence["observations"][:, 1:] + .15).requires_grad_()
        loss = rolling_action_consistency_loss(rollout, batch, prediction)["action_loss"]
        gradients.append((loss.detach(), torch.autograd.grad(loss, prediction)[0]))
    torch.testing.assert_close(gradients[0], gradients[1], atol=1e-8, rtol=2e-4)


def test_offline_action_mask_keeps_last_executed_decision_but_never_crosses_boundary(decisions):
    rollout, _, _, record = decisions
    batch = _policy_crops(rollout, record, [0, 2, 3])
    for key, index in (("terminal", 1), ("is_first", 2)):
        boundary = batch.sequence[key].clone()
        boundary[0, index] = True
        cropped = replace(batch, sequence={**batch.sequence, key: boundary})
        prediction = cropped.sequence["observations"][:, 1:].clone().requires_grad_()
        with torch.no_grad():
            prediction[0, 1:] += 20.
            prediction[1, 1:] += 20.
            prediction[2] += 20.
        actual = rolling_action_consistency_loss(rollout, cropped, prediction)
        assert actual["action_count"].item() == 2
        assert actual["action_loss"].item() == pytest.approx(0., abs=1e-11)
        tail = select_pretraining_batch(cropped, slice(2, 3))
        empty = rolling_action_consistency_loss(rollout, tail, prediction[2:])
        assert empty["action_count"].item() == 0
        empty["action_loss"].backward()
        assert not prediction.grad.any()


def test_offline_action_update_matches_global_decision_weighted_gradient(decisions):
    rollout, _, _, record = decisions
    batch = _policy_crops(rollout, record, [0, 2, 3])  # 3, 1, 0 valid decisions
    # Eliminate dependence of decoded predictions on categorical draws without
    # changing the actual policy, optimizer, masks, or action-to-decoder derivative.
    with torch.no_grad():
        for head in rollout.model.proprio_decoder.output_heads:
            head.weight.zero_()
    weights = dict(reconstruction_scale=0., kl_scale=0., prior_reconstruction_scale=0.,
                   overshoot_scale=0., motion_scale=0., risk_scale=0., action_consistency_scale=2.)
    expected = rolling_action_consistency_loss(rollout, batch, torch.zeros_like(batch.sequence["observations"][:, 1:]))
    gradients = []
    for split in (1, 3):
        model = deepcopy(rollout.model)
        trainer = WorldModelLearner(model, {"microbatch_size": split, "batch_size": 3, "learning_rate": .001,
                                            "gradient_clip_norm": 1e6}, weights, policy_rollout=rollout)
        biases = [head.bias for head in model.proprio_decoder.output_heads]
        trainer.optimizer.register_step_pre_hook(
            lambda *_: gradients.append(torch.cat([bias.grad.detach().clone() for bias in biases])))
        result = trainer.update(batch)
        assert result["action_count"] == 4
        assert result["loss"] == pytest.approx(2. * expected["action_loss"].item(), rel=2e-4, abs=1e-10)
    assert gradients[0].abs().sum() > 0
    torch.testing.assert_close(gradients[0], gradients[1], atol=1e-8, rtol=2e-4)


def test_policy_supervision_reuses_physical_prior_and_reports_ten_tick_endpoint(decisions):
    rollout, _, _, record = decisions
    batch = _policy_crops(rollout, record, [0], steps=12)
    # Zero predicted motion; first 10 real increments total +0.10m. The final
    # two errors must affect training but not the deployment endpoint.
    with torch.no_grad():
        for parameter in rollout.model.motion_head.parameters():
            parameter.zero_()
    batch.sequence["path_delta"].zero_()
    batch.sequence["path_delta"][:, :10, 0] = .01
    batch.sequence["path_delta"][:, 10:, 0] = .3
    batch.sequence["window_delta"][:, 0] = torch.tensor([.7, 0., 0.])
    with torch.no_grad():
        rng = torch.get_rng_state()
        physical = pretraining_loss(rollout.model, batch)
        after_physical = torch.get_rng_state()
        torch.set_rng_state(rng)
        supervised = pretraining_loss(rollout.model, batch, policy_rollout=rollout, action_consistency_scale=2.)
    assert torch.equal(torch.get_rng_state(), after_physical)
    for key in physical.keys() - {"loss"}:
        torch.testing.assert_close(supervised[key], physical[key], rtol=0., atol=0.)
    torch.testing.assert_close(supervised["loss"], physical["loss"] + 2. * supervised["action_loss"])
    assert supervised["first10_proprio_count"] == 10 and supervised["proprio_count"] == 12
    assert supervised["first10_window_xy_count"] == 1
    assert supervised["first10_window_xy_squared_error_sum"].item() == pytest.approx(.1 ** 2)
    assert supervised["window_xy_squared_error_sum"].item() == pytest.approx(.7 ** 2)
    assert (supervised["action_early_count"].item(), supervised["action_late_count"].item()) == (5, 6)


def test_command_rolling_action_uses_executed_policy_and_entire_predicted_history(decisions):
    rollout, queries, start, batch = decisions
    recorded = torch.cat([q.planner_future for q in queries])
    futures = rollout.planner_references(*(torch.cat([getattr(q, name) for q in queries])
        for name in ("observation_history", "action_history", "history_valid_mask", "command")))
    torch.testing.assert_close(futures, recorded, atol=1e-6, rtol=1e-5)
    # A real ENV action (e.g. a physical intervention) isn't a policy teacher.
    batch["actions"] = batch["actions"] + .7
    prediction = batch["observations"][:, 1:].clone()
    prediction[:, 0, :64] += .4  # Affects three decisions, not just the first.
    prediction[..., 64:] += 1.3
    prediction.requires_grad_()
    losses = {"body_prediction": prediction, "body_valid": ~batch["terminal"]}
    result = rolling_command_action_loss(rollout, start, batch, losses)
    terms = []
    for t, q in enumerate(queries[1:], 1):
        imagined = q.observation_history.clone()
        imagined[:, -t:, :64] = prediction[:, :t, :64]
        target = _playback_action(rollout, q, q.observation_history)
        terms.append((_playback_action(rollout, q, imagined) - target).square().mean())
    assert result["action_count"] == 3 and terms[-1].detach() > 0
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(result["action_loss"], expected, atol=1e-8, rtol=2e-4)
    expected_grad, = torch.autograd.grad(expected, prediction)
    actual_grad, = torch.autograd.grad(result["action_loss"], prediction)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-8, rtol=2e-4)
    assert not actual_grad[:, -1].any() and not actual_grad[..., 64:].any()
    # The decision immediately before a terminal transition exists, but none
    # reached by rolling the prior through that transition do.
    batch["terminal"][:, 1] = True
    cut = rolling_command_action_loss(rollout, start, batch, losses)
    assert cut["action_count"] == 1
    torch.testing.assert_close(cut["action_loss"], terms[0], atol=1e-8, rtol=2e-4)


def test_identification_supervises_valid_tick_velocities_without_replacing_endpoint(decisions):
    rollout, _, start, batch = decisions
    with torch.no_grad():
        for parameter in rollout.model.motion_head.parameters():
            parameter.zero_()
    batch["window_valid"][:] = True
    batch["window_delta"][0, 0] = torch.tensor([.1, -.1, .2])
    def loss(**labels):
        return identification_loss(rollout.model, start.latent, {**batch, **labels},
            xy_tolerance_m=.1, yaw_tolerance_rad=.2, generator=torch.Generator().manual_seed(13),
            supervise_step_motion=bool(labels))
    original = loss()
    dt = rollout.model.config.ctrl_dt
    velocity = torch.tensor([[[.05, -.1, .3], [float("nan")] * 3, [-.05, .1, -.3], [float("nan")] * 3]])
    valid = torch.tensor([[True, False, True, False]])
    dense = loss(path_delta=dt * velocity, motion_valid=valid)
    assert dense["step_motion_count"] == 2
    assert dense["step_motion_loss"].item() == pytest.approx((1 + 4 + 9) / 3)
    assert original["motion_loss"].item() == pytest.approx(1.)
    torch.testing.assert_close(dense["loss"], original["loss"] + dense["step_motion_loss"])
    empty = loss(path_delta=dt * velocity, motion_valid=torch.zeros_like(valid))
    torch.testing.assert_close(empty["loss"], original["loss"])
