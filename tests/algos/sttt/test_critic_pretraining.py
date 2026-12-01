"""Numerical fixtures for measured-window semantics, not evidence of robot policy quality."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from test_latent_world_model import model_config, parts
from unilab.algos.torch.sttt.path_following.critic_data import (
    CriticEpisode, CriticEpisodeWriter, CriticQuery, RealCriticSample,
)
from unilab.algos.torch.sttt.path_following.critic_pretraining import (
    CROSSED, OTHER, SETTLED, EpisodeSamples, RankingConfig, ReturnTask, approach_outcomes,
    build_critic_samples, discounted_returns, ranking_evidence, train_planner_critics,
)
from unilab.algos.torch.sttt.path_following.planner_critic import load_pretrained_critic
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, load_world_model, save_world_model
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel


TASK = ReturnTask(.5, 2, .3, .3, 2, .15)
RANK = RankingConfig(.3, .02, .05, .15, 1, .001, .01, 1, .75)
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def episode(lateral, *, obs_dim=64, outcome="recording_cut"):
    reference = ReferenceTrajectory.generate(TrajectoryConfig(length_m=2., samples=16, preview_points=2))
    states, queries = [], []
    for i, y in enumerate(lateral):
        pose = torch.tensor([[i * .008, y, 0.]])
        states.append(PathState(reference, pose, pose[:, 0]))
        queries.append(CriticQuery(torch.full((1, 4, obs_dim), .01 * i), torch.zeros(1, 4, 29),
                                   torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 7 if obs_dim == 64 else 3),
                                   torch.zeros(1, 4, 3), torch.zeros(1, 4, 1, dtype=torch.bool),
                                   torch.zeros(1, 4, 1), torch.zeros(1, 4, 29)))
    rows = tuple(RealCriticSample(queries[i], queries[i + 1], states[i], states[i + 1],
                                  torch.full((1, 29), i / 10), 3, i, i * 20_000_000,
                                  (i + 1) * 20_000_000, 1, "world") for i in range(len(states) - 1))
    return CriticEpisode("one", "wm", "policy", "simulation", outcome, rows, 0, 0, {"payload_events": []})


def test_censored_discounted_returns_are_sums_not_averages_or_zero_padded_tails():
    costs = torch.tensor([2., 4., 8., 16.])
    torch.testing.assert_close(discounted_returns(costs, gamma=.5, horizon=3), torch.tensor([6., 12.]))
    assert not len(discounted_returns(costs[:2], gamma=.5, horizon=3))


@pytest.mark.parametrize("obs_dim", [64, 66])
def test_fresh_causal_encoding_complete_returns_and_no_bridging_gaps(obs_dim):
    model = LatentWorldModel(replace(model_config(), obs_dim=obs_dim)).eval()
    wm = LoadedWorldModel(model, {"source": {"checkpoint_sha256": "policy"}, "data": {"history_length": 4}}, {})
    raw = episode([.4, .3, .2, -.1, .15, .04, .01], obs_dim=obs_dim)
    # Missing transition 2: only (0,1), (3,4), (4,5) are complete. The cut is not an extra label.
    raw = replace(raw, samples=raw.samples[:2] + raw.samples[3:])
    def build(ep):
        torch.manual_seed(51)
        return build_critic_samples(ep, wm, wm_checkpoint_sha256="wm", task=TASK, ranking=RANK, batch_size=8)
    samples = build(raw)
    # On a straight path moving at reference speed, XY/yaw mean square is y_next**2 / (3*.3**2).
    expected = torch.tensor([.3**2 + .5*.2**2, .15**2 + .5*.04**2, .04**2 + .5*.01**2]) / .27
    torch.testing.assert_close(samples.target, expected)
    torch.testing.assert_close(samples.action[:, 0], torch.tensor([0., .3, .4]))
    assert not samples.latent.requires_grad and samples.latent.shape == (3, model.feature_dim)
    for ending in ("timeout", "terminated", "localization_failure"):
        other = build(replace(raw, outcome=ending))
        torch.testing.assert_close(other.target, expected)
    # A later actual pose changes a label but must not change the earlier Q input.
    first, second, *tail = raw.samples
    changed_pose = second.next_path.pose.clone()
    changed_pose[:, 1] = -.7
    changed = build(replace(raw, samples=(first, replace(second, next_path=replace(second.next_path, pose=changed_pose)), *tail)))
    assert changed.target[0] > samples.target[0]
    for field in ("latent", "geometry", "action"):
        torch.testing.assert_close(getattr(changed, field)[0], getattr(samples, field)[0])
    with pytest.raises(ValueError, match="source identity"):
        build(replace(raw, policy_checkpoint_sha256="different_controller"))
    with pytest.raises(ValueError, match="frozen"):
        build(replace(raw, planner_updates=1))
    with pytest.raises(ValueError, match="ending"):
        build(replace(raw, outcome="assumed_success"))


def test_classification_needs_an_approach_and_observed_dwell_with_forward_progress():
    def classify(lateral, progress=None):
        errors = torch.stack((torch.tensor(lateral), torch.zeros(len(lateral))), -1)
        progress = torch.arange(len(lateral)) * .01 if progress is None else torch.tensor(progress)
        return int(approach_outcomes(errors, progress, 2, RANK)[1])
    assert classify([.25, .15, .03, .01]) == SETTLED
    assert classify([.25, .15, -.001, -.09]) == CROSSED
    assert classify([.25, .15, .03, .01], [0., .01, .02, .02]) == OTHER
    assert classify([.15, .15, .03, .01]) == OTHER
    assert classify([.5, .45, .42, .39]) == OTHER


def test_matching_checks_actual_higher_return_and_each_head_independently():
    def item(y, label, target):
        return EpisodeSamples(torch.empty(1, 0), torch.tensor([[y]]), torch.empty(1, 0), torch.tensor([target]),
                              torch.tensor([label]), {})
    a, b = item(.10, CROSSED, 8.), item(.105, SETTLED, 1.)
    bad = ranking_evidence([a, b], [torch.tensor([[8., 1.]]), torch.tensor([[1., 1.]])], RANK)
    assert bad["ranking_pairs"] == 1 and bad["ranking_accuracy"] == [1., 0.] and not bad["eligible"]
    scores = [torch.tensor([[8., 3.]]), torch.tensor([[1., 1.]])]
    assert ranking_evidence([a, b], scores, RANK)["eligible"]
    assert ranking_evidence([a, item(.25, SETTLED, 1.)], scores, RANK)["matched_episode_pairs"] == 0
    assert ranking_evidence([a, item(.10, SETTLED, 10.)], scores, RANK)["ranking_pairs"] == 0


@pytest.fixture
def tiny_capture_job(tmp_path):
    torch.manual_seed(31)
    _, _, contract, wm, _ = parts(tmp_path / "source")
    wm_path = save_world_model(tmp_path / "wm.pt", wm, contract)
    digest = hashlib.sha256(wm_path.read_bytes()).hexdigest()
    def capture(name, seed, ys, mass):
        path = tmp_path / name
        writer = CriticEpisodeWriter(path, wm_checkpoint_sha256=digest,
                                    policy_checkpoint_sha256=contract["source"]["checkpoint_sha256"],
                                    provenance={"training_seed": seed, "torch_seed": seed, "ctrl_dt": .02,
                                                "task": "G1WalkFlat", "sim_backend": "mujoco", "env": {},
                                                "behavior": "frozen_checkpoint_planner_tracker",
                                                "action_frame": "executed_env_input",
                                                "trajectory": asdict(TrajectoryConfig(length_m=2., samples=16, preview_points=2))},
                                    episode_index=0)
        writer.payload(0, {"runtime_payload_active": mass > 0, "runtime_payload_added_mass_kg": mass})
        for row in episode(ys).samples:
            # Distinguishable, executed state/action inputs, never an outcome bit fed to Q.
            # Under this fixture's loaded condition the same policy applies a different command.
            command = .8 if mass else -.8
            def query(q, t):
                previous = torch.zeros_like(q.previous_env_actions)
                if t:
                    previous[:, -min(t, previous.shape[1] - 1):] = command
                valid = torch.arange(4)[None] >= max(0, 3 - t)
                body = torch.where(valid[..., None], q.observation_history + command * .1, 0.)
                return replace(q, observation_history=body, previous_env_actions=previous,
                               action_history=previous, history_valid_mask=valid)
            writer.append(replace(row, current=query(row.current, row.transition_id),
                                  next=query(row.next, row.transition_id + 1),
                                  env_action=torch.full_like(row.env_action, command)))
        writer.finish("recording_cut")
        return str(path)
    held = capture("held.zip", 1, [.25, .15, .03, .01], 0.)
    crossed = capture("cross.zip", 2, [.25, .15, -.5, -.65], 3.)
    only_settled = capture("val.zip", 3, [.27, .15, .02, .01], 0.)
    val_crossed = capture("val_cross.zip", 4, [.26, .148, -.47, -.68], 2.)
    cfg = OmegaConf.load(ROOT / "conf/sttt/planner_critic_pretraining.yaml")
    cfg.wm_checkpoint_path, cfg.output_checkpoint_path = str(wm_path), str(tmp_path / "critic.pt")
    cfg.device, cfg.training.updates, cfg.training.batch_size, cfg.training.hidden_dim = "cpu", 1, 2, 8
    cfg.task.return_horizon_steps, cfg.task.preview_points = 2, 2
    cfg.ranking.dwell_steps, cfg.ranking.minimum_dwell_progress_m = 1, .001
    return cfg, held, crossed, only_settled, val_crossed


def test_trainer_refuses_leaked_episode_and_exports_nothing_without_held_out_crossing(tmp_path, tiny_capture_job):
    cfg, held, crossed, only_settled, _ = tiny_capture_job
    cfg.data.train_files, cfg.data.validation_files = [held, crossed], [crossed]
    with pytest.raises(ValueError, match="duplicate episode"):
        train_planner_critics(cfg, root_dir=tmp_path)
    cfg.data.validation_files = [only_settled]
    result = train_planner_critics(cfg, root_dir=tmp_path)
    assert result["training_updates"] == 1 and result["training_examples"] == 4 and result["validation_examples"] == 2
    assert result["validation_episodes"][0]["settled_approaches"] == 1
    assert result["ranking_pairs"] == 0 and not result["eligible"]
    assert result["checkpoint"] is None and not Path(cfg.output_checkpoint_path).exists()


def test_full_pretraining_qualifies_both_heads_and_reloads_dense_artifact(tmp_path, tiny_capture_job):
    cfg, held, crossed, val_held, val_cross = tiny_capture_job
    cfg.data.train_files, cfg.data.validation_files = [held, crossed], [val_held, val_cross]
    cfg.training.hidden_dim, cfg.training.batch_size, cfg.training.updates = 16, 8, 80
    cfg.training.learning_rate, cfg.ranking.minimum_pairs = .01, 1
    report = train_planner_critics(cfg, root_dir=tmp_path)
    assert report["eligible"] and report["ranking_pairs"] == 1 and report["ranking_accuracy"] == [1., 1.]
    assert [ep["observed_crossing_events"] for ep in report["validation_episodes"]] == [0, 1]
    assert [ep["covered_approach_decisions"] for ep in report["validation_episodes"]] == [1, 1]
    training_ids = {ep["episode_id"] for ep in report["training_episodes"]}
    assert training_ids.isdisjoint(ep["episode_id"] for ep in report["validation_episodes"])
    wm = load_world_model(cfg.wm_checkpoint_path)
    base = load_pretrained_critic(report["checkpoint"], wm, gamma=cfg.task.gamma,
                                 position_tolerance_m=cfg.task.position_tolerance_m,
                                 heading_tolerance_rad=cfg.task.heading_tolerance_rad,
                                 preview_points=cfg.task.preview_points, preview_spacing_m=cfg.task.preview_spacing_m)
    assert base.identity.validation["training_updates"] == 80
    assert base.identity.validation["ranking_accuracy"] == report["ranking_accuracy"]
    assert not any(p.requires_grad for p in base.critic.parameters())
    assert set(base.critic.state_dict()) == {f"q{i}.{j}.{field}" for i in (1, 2)
                                              for j in (0, 2, 4) for field in ("weight", "bias")}
