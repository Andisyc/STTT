"""Numerical head, attribution and persistence checks; no training-quality claim."""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest
import torch

from test_latent_world_model import parts
from unilab.algos.torch.sttt.path_following.planner_critic import (
    CriticBatch, OnlineCostCritic, TwinCostCritic, critic_geometry, load_pretrained_critic,
    save_pretrained_critic, tracking_step_cost,
)
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel


SETTINGS = dict(gamma=.5, preview_points=2, preview_spacing_m=.15,
                position_tolerance_m=.2, heading_tolerance_rad=.4)
# Defined numbers for exercising the serialization contract, not a measured policy ranking.
EVIDENCE = dict(eligible=True, validation_examples=2, ranking_pairs=1, ranking_accuracy=[1., 1.])
ONLINE = dict(rank=2, alpha=4., lr=.02, tau=.25, dyna_weight=.25, max_grad_norm=10.)


def test_step_label_uses_local_progress_wrapped_heading_and_axis_mean():
    ref = ReferenceTrajectory.generate(TrajectoryConfig(speed_m_s=.4, preview_points=2),
                                       batch_size=2, dtype=torch.float64)
    pose = ref.xy.new_tensor([[1., .3, 0.], [4., 0., 0.]])
    path = PathState(ref, pose, pose[:, 0])
    geometry = critic_geometry(path)
    torch.testing.assert_close(geometry[0], pose.new_tensor(
        [.3, 0., 0., -.3, 1., 0., .4, .15, -.3, 1., 0., .4]))
    # First robot stands still, offset laterally and rotating; the second advances on target.
    nxt = pose.new_tensor([[1., .3, 2 * math.pi + .4], [4.2, 0., 0.]])
    torch.testing.assert_close(tracking_step_cost(path, nxt, .5, .2, .4), pose.new_tensor([(1 + 2.25 + 1) / 3, 0]))


def test_twin_heads_own_disjoint_parameters_and_accept_leading_dimensions():
    model = TwinCostCritic(4, 7, 2, hidden_dim=6)
    assert not torch.equal(model.q1[0].weight, model.q2[0].weight)
    args = [torch.ones(3, 5, width) for width in (4, 7, 2)]
    before = model(*args).detach()
    assert before.shape == (3, 5, 2)
    with torch.no_grad():
        model.q1[-1].bias.add_(1.)
    torch.testing.assert_close(model(*args) - before, torch.tensor([1., 0.]).expand_as(before))
    with pytest.raises(ValueError, match="geometry_dim"):
        model(args[0], args[2], args[1])


@pytest.fixture
def artifact(tmp_path):
    _, _, contract, model, _ = parts(tmp_path / "inputs")
    wm = LoadedWorldModel(model, contract, {})
    critic = TwinCostCritic(model.feature_dim, 12, hidden_dim=8)
    # Initially constant Q1=2, Q2=8, both with non-zero hidden activations for adapter updates.
    with torch.no_grad():
        for head, bias in ((critic.q1, 2.), (critic.q2, 8.)):
            for layer in (head[0], head[2]):
                layer.weight.fill_(.1)
                layer.bias.fill_(.2)
            head[-1].weight.zero_()
            head[-1].bias.fill_(bias)
    path = save_pretrained_critic(tmp_path / "base.pt", critic, wm, **SETTINGS, validation=EVIDENCE)
    return path, wm, critic


def _transition(critic, cost, *, bootstrap):
    def inputs(width):
        result = torch.ones(2, width)
        result[1] = torch.nan  # absent alignment: must not enter any model or backward pass
        return result.requires_grad_()
    z, g, a = (inputs(critic.architecture[name]) for name in ("latent_dim", "geometry_dim", "action_dim"))
    next_inputs = [v.detach().clone().requires_grad_() if bootstrap else torch.full_like(v, torch.nan)
                   for v in (z, g, a)]
    return CriticBatch(z, g, a, torch.tensor([cost, torch.nan], requires_grad=True), *next_inputs,
                       torch.tensor([True, False]), torch.tensor([bootstrap, True]))


def test_td_takes_max_planner_takes_mean_only_real_evidence_advances(artifact):
    path, wm, model = artifact
    torch.manual_seed(913)
    learner = OnlineCostCritic(load_pretrained_critic(path, wm, **SETTINGS), **ONLINE)
    real = _transition(model, 5., bootstrap=True)
    synthetic = _transition(model, 2., bootstrap=False)
    args = [value[:1] for value in (real.z_feature, real.geometry, real.env_action)]
    torch.testing.assert_close(learner.planner_value(*args), torch.tensor([5.]))
    assert not learner.update(replace(real, valid=torch.zeros_like(real.valid)), synthetic)["updates"]
    assert not learner.optimizer.state
    prev_target = copy.deepcopy(learner.target.state_dict())
    result = learner.update(real, synthetic)
    # Real target = 5 + .5*8 = 9 => Huber(7,1) averages to 3.5, not the mean-Q bootstrap.
    # Non-bootstrapped synthetic target = 2 => Huber(0,6) averages to 2.75.
    assert result["real_loss"] == pytest.approx(3.5)
    assert result["synthetic_loss"] == pytest.approx(2.75)
    assert result["loss"] == pytest.approx(3.5 + .25 * 2.75)
    assert result["real_count"] == result["synthetic_count"] == result["updates"] == 1
    assert result["grad_norm"] > 0
    assert all(v.grad is None for v in vars(real).values())
    assert all(not p.requires_grad and p.grad is None for p in learner.target.parameters())
    for step in range(2):
        if step:
            prev_target = copy.deepcopy(learner.target.state_dict())
            learner.update(real, synthetic)
        for name in learner.targets:
            layer = learner.online.get_submodule(name)
            wanted = prev_target[name + ".weight"].lerp(
                layer.base.weight + layer.scaling * (layer.lora_B.weight @ layer.lora_A.weight), .25)
            torch.testing.assert_close(learner.target.get_submodule(name).weight, wanted)
            torch.testing.assert_close(layer.base.weight, model.get_submodule(name).weight, rtol=0, atol=0)
    # The Planner sees the online heads, not slowed targets. Only endpoint inputs receive gradients.
    values = learner.online(*args)
    torch.testing.assert_close(learner.planner_value(*args), values.mean(-1))
    assert not torch.allclose(values, learner.target(*args))
    grads = torch.autograd.grad(learner.planner_value(*args).sum(), args)
    assert all(bool(g.abs().sum() > 0) for g in grads)
    assert all(not p.requires_grad and p.grad is None for p in learner.online.parameters())


def test_artifact_and_resume_authenticate_wm_weights_contract_and_cost_settings(artifact, tmp_path):
    path, wm, model = artifact
    base = load_pretrained_critic(path, wm, **SETTINGS)
    learner = OnlineCostCritic(base, **ONLINE)
    learner.validate_pretrained(base)
    wrong_critic = copy.deepcopy(base)
    with torch.no_grad():
        wrong_critic.critic.q2[-1].bias.add_(.01)
    with pytest.raises(ValueError, match="weights differ"):
        learner.validate_pretrained(wrong_critic)
    for key in SETTINGS:
        wrong = dict(SETTINGS)
        wrong[key] = wrong[key] + (1 if key == "preview_points" else .01)
        with pytest.raises(ValueError, match="differ"):
            load_pretrained_critic(path, wm, **wrong)
    wrong_contract = copy.deepcopy(wm.contract)
    wrong_contract["source"]["target_joint_names"].reverse()
    with pytest.raises(ValueError, match="source/data contract"):
        load_pretrained_critic(path, replace(wm, contract=wrong_contract), **SETTINGS)
    wrong_wm = copy.deepcopy(wm)
    with torch.no_grad():
        next(wrong_wm.model.parameters()).flatten()[0].add_(.01)
    with pytest.raises(ValueError, match="WM identity"):
        load_pretrained_critic(path, wrong_wm, **SETTINGS)
    with pytest.raises(ValueError, match="ranking evidence"):
        save_pretrained_critic(tmp_path / "ineligible.pt", model, wm, **SETTINGS,
                               validation=dict(EVIDENCE, ranking_accuracy=[1., .5]))
    real = _transition(model, 5., bootstrap=True)
    learner.update(real)
    saved = tmp_path / "online.pt"
    torch.save(learner.checkpoint_state(), saved)
    path.unlink()
    restored = OnlineCostCritic.from_checkpoint(torch.load(saved, weights_only=True))
    restored.validate_base(wm, **SETTINGS)
    with pytest.raises(ValueError, match="WM identity"):
        restored.validate_base(wrong_wm, **SETTINGS)
    restored.validate_pretrained(base)
    assert restored.updates == 1 and restored.config == ONLINE
    # Identical second step tests optimizer moments, effective current Q and the slow bootstrap state.
    assert restored.update(real) == learner.update(real)
    reference, actual = learner.checkpoint_state(), restored.checkpoint_state()
    for key in ("adapters", "target"):
        torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer"]["state"], reference["optimizer"]["state"], rtol=0, atol=0)
