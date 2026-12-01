"""Numerical checks on aligned critic batches; no simulator or trained-policy claims."""
from dataclasses import fields, replace
import math

import pytest
import torch

from test_latent_world_model import legacy_case, model_config, parts
from unilab.algos.torch.sttt.path_following.critic_data import CriticQuery, RealCriticSample
from unilab.algos.torch.sttt.path_following.critic_updates import _batches, _near_line, train_critic_step
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_critic import (
    OnlineCostCritic, TwinCostCritic, critic_geometry, load_pretrained_critic, save_pretrained_critic, tracking_step_cost,
)
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel
from unilab.algos.torch.sttt.world_model.planner_online import PlannerOnlineConfig
from unilab.algos.torch.sttt.world_model.types import LatentState


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def numerical_rollout(directory, legacy):
    if not legacy:
        _, _, _, model, factory = parts(directory)
        return factory(model)
    case, profile = legacy_case(directory)
    return PlannerTrackerRollout(LatentWorldModel(replace(model_config(), obs_dim=66)), case.policy,
        profile, profile.preprocessing, target_joint_names=profile.joint_names,
        target_default_joint_angles=profile.default_joint_pos, target_action_scale=profile.action_scale)


def numerical_interval(rollout, *, reference=None, transition_id=9):
    if reference is None:
        reference = ReferenceTrajectory.generate(TrajectoryConfig(samples=32, initial_heading_rad=1.1))
    progress = torch.tensor([4.1 + .008 * (transition_id - 9)])
    poses, velocity = reference.local_segment(progress, 1, rollout.profile.ctrl_dt)
    path = PathState(reference, poses[:, 0] + torch.tensor([[.12, -.04, .03]]), progress)
    next_path = path.advance(torch.tensor([[.005, .002, .001]]))
    width, h = rollout.spec.obs_dim, rollout.spec.history_length
    obs = torch.linspace(-.1, .1, h * width).reshape(1, h, width)
    t = torch.arange(h)[None, :, None] * 2 * math.pi * rollout.profile.ctrl_dt * rollout.profile.gait_frequency
    phase = t + torch.tensor([.2, math.pi + .2])
    command = velocity[:, 0]
    next_phase = phase[:, -1] + 2 * math.pi * rollout.profile.ctrl_dt * rollout.profile.gait_frequency
    if width == 64:
        command = torch.cat((command, phase[:, -1].sin(), phase[:, -1].cos()), -1)
        next_command = torch.cat((velocity[:, 0], next_phase.sin(), next_phase.cos()), -1)
    else:
        obs[:, :, 64:66] = phase
        next_command = command
    source = torch.linspace(-.12, .2, 29)[None]
    previous = obs.new_zeros(1, h, 29)
    env_history = rollout.source_to_env(previous)
    env_history[:, 0] = 0.
    valid = torch.ones(1, h, dtype=torch.bool)
    current = CriticQuery(observation_history=obs, action_history=previous, history_valid_mask=valid,
                          command=command, ego_motion=obs.new_zeros(1, h, 3),
                          ego_valid=valid[:, :, None], ego_age_s=obs.new_zeros(1, h, 1),
                          previous_env_actions=env_history)
    measured = obs[:, -1].clone() + .1
    if width == 66:
        measured[:, 64:66] = next_phase
    env_action = rollout.source_to_env(source)
    successor_env = torch.cat((env_history[:, 1:], env_action[:, None]), 1)
    successor_env[:, 0] = 0.
    following = replace(current, observation_history=torch.cat((obs[:, 1:], measured[:, None]), 1),
                        action_history=torch.cat((previous[:, 1:], source[:, None]), 1), command=next_command,
                        previous_env_actions=successor_env)
    return RealCriticSample(current=current, next=following, path=path, next_path=next_path,
                           env_action=env_action, sequence_id=1, transition_id=transition_id,
                           start_ns=transition_id * 20_000_000, end_ns=(transition_id + 1) * 20_000_000,
                           tracking_epoch=1, frame_id="test")


def test_near_line_offsets_use_the_directed_reference_at_measured_progress():
    ref = ReferenceTrajectory.generate(TrajectoryConfig(initial_heading_rad=1.2), batch_size=2, dtype=torch.float64)
    progress = torch.tensor([8., 13.], dtype=torch.float64)
    nominal, _ = ref.local_segment(progress, 1, .02)
    original = PathState(ref, nominal[:, 0] + .3, progress)
    requested = torch.tensor([[.11, -.19], [-.08, .15]], dtype=torch.float64)
    near = _near_line(original, nominal[:, 0], requested)
    assert near.reference is ref
    torch.testing.assert_close(near.progress, progress)
    projected, errors = ref.project(near.pose, near.progress)
    torch.testing.assert_close(projected, progress)
    torch.testing.assert_close(errors, requested)


@pytest.mark.parametrize("legacy", [False, True])
@torch.no_grad()
def test_real_and_dyna_targets_use_distinct_successors_and_actions(tmp_path, legacy):
    rollout = numerical_rollout(tmp_path / "inputs", legacy)
    sample = numerical_interval(rollout)
    config = PlannerOnlineConfig(critic_dyna_weight=1.)
    q = sample.current
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        real, dyna = _batches(rollout, [sample], config)
        torch.manual_seed(42)
        for query, encoded in ((q, real.z_feature), (sample.next, real.next_z_feature)):
            expected = rollout.model.encode_history(query.observation_history, query.previous_env_actions,
                query.history_valid_mask, ego_motion=query.ego_motion, ego_valid=query.ego_valid, ego_age_s=query.ego_age_s)
            torch.testing.assert_close(encoded, expected.feature())
        # Only change the successor measurement. It must affect real bootstrap inference,
        # never the initial posterior, Dyna history, model successor or terminal policy action.
        torch.manual_seed(42)
        obs = sample.next.observation_history.clone()
        obs[:, -1, :6] += 2.
        altered = replace(sample, next=replace(sample.next, observation_history=obs))
        real2, dyna2 = _batches(rollout, [altered], config)
    assert dyna is not None and dyna2 is not None
    for item in fields(dyna):
        torch.testing.assert_close(getattr(dyna, item.name), getattr(dyna2, item.name), rtol=0, atol=0)
    torch.testing.assert_close(real.z_feature, dyna.z_feature)
    torch.testing.assert_close(real.env_action, sample.env_action)
    torch.testing.assert_close(real.geometry, critic_geometry(sample.path))
    torch.testing.assert_close(real.next_geometry, critic_geometry(sample.next_path))
    assert not torch.equal(real.next_env_action, real2.next_env_action)
    assert real.valid.all() and real.bootstrap.all() and dyna.valid.all() and dyna.bootstrap.all()
    n = sample.next
    expected_next = rollout.policy_step(n.observation_history, n.action_history, n.history_valid_mask, n.command)[1]
    torch.testing.assert_close(real.next_env_action, expected_next)
    dt = rollout.profile.ctrl_dt
    expected_cost = tracking_step_cost(sample.path, sample.next_path.pose, dt,
                                       config.position_tolerance_m, config.heading_tolerance_rad)
    torch.testing.assert_close(real.cost, expected_cost)

    velocity = sample.path.reference.local_segment(sample.path.progress, 1, dt)[1][:, 0]
    command = torch.cat((velocity, q.command[:, 3:]), -1)
    source, action = rollout.policy_step(q.observation_history, q.action_history, q.history_valid_mask, command)
    torch.testing.assert_close(dyna.env_action, action)
    assert not torch.equal(real.env_action, action)
    # Independently reconstruct the physical endpoint from geometry and WM motion; reconstruct
    # the terminal query from the modeled successor, the clipped SOURCE action and one gait tick.
    limits = torch.tensor([config.critic_near_line_m, config.critic_near_heading_rad])
    assert (dyna.geometry[:, :2].abs() <= limits + 1e-6).all()
    nominal = sample.path.reference.local_segment(sample.path.progress, 1, dt)[0][:, 0]
    near = _near_line(sample.path, nominal, dyna.geometry[:, :2])
    model = rollout.model
    def latent(feature):
        groups, classes = model.config.stoch_groups, model.config.stoch_classes
        return LatentState(feature[:, :groups * classes].reshape(-1, groups, classes), feature[:, groups * classes:])
    end = near.advance(model.motion(latent(dyna.z_feature), action))
    torch.testing.assert_close(dyna.next_geometry, critic_geometry(end), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(dyna.cost, tracking_step_cost(near, end.pose, dt, config.position_tolerance_m,
                                                            config.heading_tolerance_rad), atol=2e-6, rtol=1e-5)
    decoded = model.decode(latent(dyna.next_z_feature))
    if legacy:
        decoded[:, 64:66] = (q.observation_history[:, -1, 64:66] + 2 * math.pi * rollout.profile.gait_frequency * dt) % (2 * math.pi)
    next_velocity = end.reference.local_segment(end.progress, 1, dt)[1][:, 0]
    end_command = torch.cat((next_velocity, sample.next.command[:, 3:]), -1)
    current_policy_action = rollout.policy_step(torch.cat((q.observation_history[:, 1:], decoded[:, None]), 1),
        torch.cat((q.action_history[:, 1:], source[:, None]), 1), q.history_valid_mask, end_command)[1]
    torch.testing.assert_close(dyna.next_env_action, current_policy_action, atol=2e-6, rtol=1e-5)


def test_training_requires_real_intervals_and_updates_only_critic(tmp_path):
    _, _, contract, model, factory = parts(tmp_path / "inputs")
    rollout = factory(model)
    sample = numerical_interval(rollout)
    later = numerical_interval(rollout, reference=sample.path.reference, transition_id=81)
    cfg = PlannerOnlineConfig()
    ref = sample.path.reference.config
    settings = dict(gamma=cfg.critic_gamma, position_tolerance_m=cfg.position_tolerance_m,
                    heading_tolerance_rad=cfg.heading_tolerance_rad, preview_points=ref.preview_points,
                    preview_spacing_m=ref.preview_spacing_m)
    loaded = LoadedWorldModel(model, contract, {})
    # A local numerical artifact fixture, not an assertion about trained policy quality.
    path = save_pretrained_critic(tmp_path / "fixture.pt", TwinCostCritic(model.feature_dim, 2 + 5 * ref.preview_points,
        hidden_dim=8), loaded, **settings, validation=dict(eligible=True, validation_examples=2,
                                                         ranking_pairs=1, ranking_accuracy=[1., 1.]))
    critic = OnlineCostCritic(load_pretrained_critic(path, loaded, **settings), rank=2, alpha=2., lr=.001,
                              tau=.1, dyna_weight=cfg.critic_dyna_weight, max_grad_norm=1.)
    before = [p.detach().clone() for p in critic.parameters]
    assert train_critic_step(critic, rollout, (), cfg) is None
    assert critic.updates == 0
    result = train_critic_step(critic, rollout, [sample, later], cfg)
    assert result["updates"] == 1 and result["real_count"] == result["synthetic_count"] == 2
    assert result["loss"] == pytest.approx(result["real_loss"] + cfg.critic_dyna_weight * result["synthetic_loss"])
    assert any(not torch.equal(old, new) for old, new in zip(before, critic.parameters))
    assert all(p.grad is None for p in (*model.parameters(), *rollout.policy.parameters()))
    _, dyna = _batches(rollout, [sample], replace(cfg, critic_dyna_weight=0.))
    assert dyna is None
