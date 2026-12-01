"""Numerical Planner/Tracker I/O and gradient checks; no simulation or training."""
import math
from dataclasses import replace

import pytest
import torch

from test_latent_world_model import legacy_case, model_config, parts
from unilab.algos.torch.distill.fada.official_playback import OfficialFADAPlaybackController
from unilab.algos.torch.distill.fada.playback import FADAPlaybackController
from unilab.algos.torch.distill.fada.runtime_policy import invoke_fada_idm, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, inject_planner_lora, inject_wm_lora
from unilab.algos.torch.sttt.path_following.planner_losses import action_consistency_loss, identification_loss, planner_control_loss
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel
from unilab.algos.torch.sttt.world_model.planner_diagnostics import identification_metrics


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
