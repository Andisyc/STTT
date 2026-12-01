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
from unilab.algos.torch.sttt.path_following.critic_capture_coverage import (
    inspect_fork, measure_fork_approach, summarize_capture_coverage,
)
from unilab.algos.torch.sttt.path_following.critic_pretraining import (
    CROSSED, OTHER, SETTLED, EpisodeSamples, RankingConfig, ReturnTask, approach_outcomes,
    _share_fork_latents, build_critic_samples, discounted_returns, ranking_evidence, train_planner_critics,
)
from unilab.algos.torch.sttt.path_following.planner_critic import load_pretrained_critic
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, load_world_model, save_world_model
from unilab.algos.torch.sttt.world_model.model import LatentWorldModel


TASK = ReturnTask(.5, 2, .3, .3, 2, .15)
RANK = RankingConfig(.3, .02, .05, .15, 1, .001, 1, .75)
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
    assert samples.transition_ids.tolist() == [0, 3, 4]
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


def fork_sample(branch, cost, *, origin="a" * 64, decision=7, ids=(4, 7, 9)):
    # Only ID 7 is the fork. Neither the surrounding supervised rows nor the outcome label votes.
    n = len(ids)
    action = torch.zeros(n, 29)
    target = torch.zeros(n)
    if decision in ids:
        action[ids.index(decision), 0] = .5 if branch == "continue_turn" else -.5
        target[ids.index(decision)] = cost
    receipt = dict(origin_id=origin, branch=branch, decision_transition_id=decision)
    return EpisodeSamples(torch.zeros(n, 1), torch.zeros(n, 1), action, target,
                          torch.full((n,), OTHER), {"critic_branch": receipt}, torch.tensor(ids, dtype=torch.long))


@pytest.mark.parametrize("continue_cost", [.25, 8.])
def test_fork_ranking_uses_either_true_order_and_scores_each_head_independently(continue_cost):
    a, b = fork_sample("continue_turn", continue_cost), fork_sample("reduce_turn", 1.)
    scores = [ep.target[:, None].repeat(1, 2) for ep in (a, b)]
    report = ranking_evidence([a, b], scores, RANK)
    assert report["ranking_pairs"] == 1 and report["eligible"]
    assert report["ranking_protocol"] == "same_origin_decision_env_action_measured_return_v1"
    scores[0][1, 1] = scores[1][1, 1]  # tied prediction never earns a vote
    result = ranking_evidence([a, b], scores, RANK)
    assert result["ranking_accuracy"] == [1., 0.] and not result["eligible"]


def test_always_reduce_scores_zero_on_continue_wins_even_when_both_heads_pass():
    pairs = [(fork_sample("continue_turn", cost, origin=str(i)), fork_sample("reduce_turn", 1., origin=str(i)))
             for i, cost in enumerate([.25, 2., 3., 4., 5., 6.])]
    samples = [ep for pair in pairs for ep in pair]
    scores = [ep.action[:, :1].expand(-1, 2) for ep in samples]
    report = ranking_evidence(samples, scores, replace(RANK, minimum_pairs=5, minimum_accuracy=.65))
    assert report["eligible"]
    assert report["by_lower_cost_action"]["continue_turn"] == {
        "pairs": 1, "correct_by_head": [0, 0], "always_choose_accuracy": 1 / 6}
    assert report["by_lower_cost_action"]["reduce_turn"]["always_choose_accuracy"] == 5 / 6


def test_neighbouring_settled_window_does_not_count_at_actual_fork():
    # Window from step 1 settles; at the actual fork (2) the measured continuation crosses.
    model = LatentWorldModel(model_config()).eval()
    wm = LoadedWorldModel(model, {"source": {"checkpoint_sha256": "policy"}, "data": {"history_length": 4}}, {})
    records, samples = [], []
    for branch, last, action in [("continue_turn", -.10, .1), ("reduce_turn", -.06, -.1)]:
        ep = episode([.25, .15, .04, .01, last])
        rows = list(ep.samples)
        rows[2] = replace(rows[2], env_action=torch.full_like(rows[2].env_action, action))
        ep = replace(ep, samples=tuple(rows), provenance={**ep.provenance, "ctrl_dt": .02,
            "trajectory": asdict(rows[0].path.reference.config),
            "critic_branch": {"origin_id": "same", "decision_transition_id": 2, "branch": branch},
            "capture_program": {"yaw_rate_rad_s": -.1, "approach_start_step": 0, "decision_step": 2, "near_line_m": .3}})
        data = build_critic_samples(ep, wm, wm_checkpoint_sha256="wm", task=TASK, ranking=RANK, batch_size=8)
        record, _ = inspect_fork(ep, data, TASK, RANK)
        assert record["settled_window_steps"] == [1]
        assert record["result"]["outcome"] == "crossed" and record["result"]["end_in_band_s"] == 0
        records.append(dict(record, family="one reset", group=None))
        samples.append(data)
    _share_fork_latents(samples)
    report = summarize_capture_coverage(samples, records)
    assert report["ranking_pairs"] == 1 and report["settled_reset_families"] == 0
    errors = torch.tensor([[x, 0.] for x in [.2, .19, .18, .17, .16, .15, -.7]])
    assert measure_fork_approach(errors, 5, .02)["inward_m_s"] == pytest.approx(.5)
    errors[2, 0] = -.18
    assert measure_fork_approach(errors, 5, .02)["inward_m_s"] is None


def test_fork_uses_one_posterior_draw_so_the_order_tests_only_the_action():
    a, b = fork_sample("continue_turn", 3.), fork_sample("reduce_turn", 1.)
    b.latent.fill_(10.)  # a separate WM draw large enough to reverse both head rankings
    def scores():
        return [(ep.latent + ep.action[:, :1]).expand(-1, 2) for ep in (a, b)]
    with pytest.raises(ValueError, match="same WM draw"):
        ranking_evidence([a, b], scores(), RANK)
    bad_geometry = replace(b, geometry=b.geometry + 1.)
    with pytest.raises(ValueError, match="inconsistent measured critic geometry"):
        _share_fork_latents([a, bad_geometry])
    _share_fork_latents([a, b])
    assert b.latent[:, 0].tolist() == [10., 0., 10.]  # only the supervised fork row is shared
    assert ranking_evidence([a, b], scores(), RANK)["ranking_accuracy"] == [1., 1.]


def test_fork_exclusions_do_not_substitute_neighboring_rows_or_duplicate_votes():
    def pair(i, *, cost=1., **kwargs):
        return [fork_sample("continue_turn", 3., origin=f"{i:064x}"),
                fork_sample("reduce_turn", cost, origin=f"{i:064x}", **kwargs)]

    a, b = pair(1)
    c, d = pair(2)
    missing = pair(3)[0]
    samples = [
        a, replace(b, action=a.action.clone()),                 # same executed action
        c, d, replace(d, target=d.target + 1.),                 # repeated branch realization
        missing, replace(missing, evidence={}),                 # legacy is not its sibling
        *pair(4, ids=(4, 9)),                                  # decision fell in a gap
        *pair(5, decision=9),                                  # different decisions
        *pair(6, cost=3. + 1e-6),                              # numerical tie
        *pair(7),                                              # one valid independent vote
    ]
    report = ranking_evidence(samples, [ep.target[:, None].repeat(1, 2) for ep in samples],
                              replace(RANK, minimum_pairs=2))
    assert report["matched_episode_pairs"] == 4 and report["ranking_pairs"] == 1
    assert report["ranking_accuracy"] == [1., 1.] and not report["eligible"]
    assert report["unpaired_episodes"] == 1
    assert report["ranking_exclusions"] == dict(missing_branch=1, ambiguous_branch=1, decision_mismatch=1,
                                                incomplete_window=1, same_env_action=1, indistinguishable_return=1)


@pytest.fixture
def tiny_capture_job(tmp_path):
    torch.manual_seed(31)
    _, _, contract, wm, _ = parts(tmp_path / "source")
    wm_path = save_world_model(tmp_path / "wm.pt", wm, contract)
    digest = hashlib.sha256(wm_path.read_bytes()).hexdigest()
    def capture(name, seed, ys, fork_action, *, branch=None, origin=None):
        path = tmp_path / name
        source = {"training_seed": seed, "torch_seed": seed, "ctrl_dt": .02, "task": "G1WalkFlat",
                  "sim_backend": "mujoco", "env": {}, "behavior": "frozen_checkpoint_planner_tracker",
                  "action_frame": "executed_env_input",
                  "trajectory": asdict(TrajectoryConfig(length_m=2., samples=16, preview_points=2))}
        if branch is not None:
            source["capture_program"] = dict(branch=branch, approach_start_step=0, decision_step=1,
                                             yaw_rate_rad_s=.2, near_line_m=.3)
        writer = CriticEpisodeWriter(path, wm_checkpoint_sha256=digest,
                                    policy_checkpoint_sha256=contract["source"]["checkpoint_sha256"],
                                    provenance=source, episode_index=0)
        writer.payload(0, {"runtime_payload_active": False, "runtime_payload_added_mass_kg": 0.})
        for row in episode(ys).samples:
            command = fork_action if row.transition_id == 1 else 0.
            if branch is not None and row.transition_id == 1:
                writer.set_branch_receipt(origin, branch, row.transition_id)
            def query(q, t):
                previous = torch.zeros_like(q.previous_env_actions)
                if t >= 2:
                    previous[:, -(t - 1)] = fork_action
                valid = torch.arange(4)[None] >= max(0, 3 - t)
                body = torch.where(valid[..., None], q.observation_history, 0.)
                return replace(q, observation_history=body, previous_env_actions=previous,
                               action_history=previous, history_valid_mask=valid)
            writer.append(replace(row, current=query(row.current, row.transition_id),
                                  next=query(row.next, row.transition_id + 1),
                                  env_action=torch.full_like(row.env_action, command)))
        writer.finish("recording_cut")
        return str(path)
    # Training uses ordinary v1 captures; both conditions have exactly one observed load: zero.
    held = capture("held.zip", 1, [.25, .15, .03, .01], -.8)
    crossed = capture("cross.zip", 2, [.25, .15, -.5, -.65], .8)
    val_held = capture("val.zip", 3, [.27, .15, .02, .01], -.8, branch="reduce_turn", origin="a" * 64)
    val_crossed = capture("val_cross.zip", 3, [.27, .15, -.47, -.68], .8,
                          branch="continue_turn", origin="a" * 64)
    cfg = OmegaConf.load(ROOT / "conf/sttt/planner_critic_pretraining.yaml")
    cfg.wm_checkpoint_path, cfg.output_checkpoint_path = str(wm_path), str(tmp_path / "critic.pt")
    cfg.device, cfg.training.updates, cfg.training.batch_size, cfg.training.hidden_dim = "cpu", 1, 2, 8
    cfg.task.return_horizon_steps, cfg.task.preview_points = 2, 2
    cfg.ranking.dwell_steps, cfg.ranking.minimum_dwell_progress_m = 1, .001
    return cfg, held, crossed, val_held, val_crossed, capture


def test_nominal_legacy_training_and_no_export_without_a_held_out_fork(tmp_path, tiny_capture_job):
    cfg, held, crossed, only_settled, _, capture = tiny_capture_job
    assert cfg.ranking.minimum_pairs == 5 and cfg.ranking.minimum_accuracy == .65
    cfg.data.train_files, cfg.data.validation_files = [held, crossed], [crossed]
    with pytest.raises(ValueError, match="duplicate episode"):
        train_planner_critics(cfg, root_dir=tmp_path)
    legacy = capture("unpaired.zip", 4, [.27, .15, -.47, -.68], .8)
    cfg.data.validation_files = [only_settled, legacy]
    result = train_planner_critics(cfg, root_dir=tmp_path)
    assert result["training_updates"] == 1 and result["training_examples"] == 4 and result["validation_examples"] == 4
    assert all(ep["observed_loads_kg"] == [0.] for ep in result["training_episodes"])
    assert result["unpaired_episodes"] == 1 and result["ranking_exclusions"]["missing_branch"] == 1
    assert result["validation_episodes"][0]["settled_approaches"] == 1
    assert result["ranking_pairs"] == 0 and not result["eligible"]
    assert result["checkpoint"] is None and not Path(cfg.output_checkpoint_path).exists()


@pytest.mark.parametrize("group", ["episode family", "physical origin"])
def test_split_rejects_shared_reset_family_or_actual_physical_origin(tmp_path, tiny_capture_job, group):
    cfg, _, _, val_held, _, capture = tiny_capture_job
    if group == "episode family":
        # Ordinary v1 and a paired replay of the same source/reset have different episode IDs.
        other = capture("same_reset.zip", 3, [.27, .15, .02, .01], -.8)
    else:
        # Different declared source family cannot make the exact same physical fork held out.
        other = capture("same_origin.zip", 8, [.27, .15, -.47, -.68], .8,
                        branch="continue_turn", origin="a" * 64)
    cfg.data.train_files, cfg.data.validation_files = [other], [val_held]
    with pytest.raises(ValueError, match=group):
        train_planner_critics(cfg, root_dir=tmp_path)


def test_full_pretraining_qualifies_both_heads_and_reloads_dense_artifact(tmp_path, tiny_capture_job):
    cfg, held, crossed, val_held, val_cross, _ = tiny_capture_job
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
