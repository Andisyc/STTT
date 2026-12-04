"""Real network/session regressions on numerical I/O; no robot dynamics or trained-policy claims."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from test_latent_pretraining import physical_inputs
from test_latent_world_model import captured_query, legacy_case, parts
from test_path_following_runtime import ROOT, create_session
from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureQuery, invoke_fada_idm, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.latent_rollout import PlannerTrackerRollout
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, adapter_state
from unilab.algos.torch.sttt.path_following.planner_losses import (
    planner_parameter_change, planner_trajectory_loss, predicted_poses,
)
from unilab.algos.torch.sttt.path_following.trajectory import PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.world_model.checkpoint import LoadedWorldModel, save_world_model
from unilab.algos.torch.sttt.world_model.planner_diagnostics import capture_rng, replay_rng
from unilab.algos.torch.sttt.world_model.planner_online import PlannerLoRAUpdater, PlannerOnlineConfig


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def legacy_parts(directory):
    case, profile = legacy_case(directory / "inputs")
    _, contract, model = physical_inputs(directory / "captures", source=(case, profile))

    def factory(physical):
        return PlannerTrackerRollout(physical, case.policy, profile, profile.preprocessing,
            target_joint_names=contract["source"]["target_joint_names"],
            target_default_joint_angles=contract["source"]["target_default_joint_angles"],
            target_action_scale=contract["source"]["target_action_scale"])

    return case, profile, contract, model, factory


@pytest.mark.parametrize("legacy", [False, True])
def test_zero_delta_retains_tracker_execution_and_bptt_reaches_only_planner(tmp_path, legacy):
    case, profile, contract, model, factory = legacy_parts(tmp_path) if legacy else parts(tmp_path / "inputs")
    rollout = factory(model)
    if legacy:
        obs = torch.linspace(-.1, .1, 66).reshape(1, 1, 66).repeat(1, 4, 1)
        obs[:, :, 3:6] = torch.tensor([0., 0., -1.])
        actions, valid, command = torch.zeros(1, 4, 29), torch.ones(1, 4, dtype=torch.bool), torch.tensor([[.4, 0., 0.]])
        nominal = invoke_fada_planner(case.policy, rollout.spec, obs, actions, command, history_valid_mask=valid)
        query = FADAFutureQuery(obs, actions, command, valid, nominal, rollout.preprocessing, profile)
        source = invoke_fada_idm(case.policy.idm, rollout.spec, obs, actions, command, nominal, history_valid_mask=valid)[:, 0]
        if profile.clip_actions is not None:
            source = source.clamp(-profile.clip_actions, profile.clip_actions)
    else:
        query, source = captured_query(case, profile)
    raw_history = query.observation_history.clone()
    tracker = copy.deepcopy(case.policy.idm.state_dict())
    updater = PlannerLoRAUpdater(LoadedWorldModel(model, contract, {}), rollout, PlannerOnlineConfig(lora_rank=2))
    geometry = ReferenceTrajectory.generate(TrajectoryConfig(), dtype=query.command.dtype)
    state = PathState(geometry, torch.zeros(1, 3), torch.zeros(1))
    start = rollout.encode_start(query, errors=torch.zeros(1, 2), previous_residual=torch.zeros(1, 29), path_state=state)
    target, commands = geometry.local_segment(state.progress, 4, .02)
    prediction = rollout.run(start, None, window_steps=2, horizon_windows=2,
                             update_reference_commands=False, velocity_commands=commands)
    torch.testing.assert_close(prediction.source_actions[:, 0], source, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(prediction.actions[:, 0], rollout.source_to_env(source), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(query.observation_history, raw_history, atol=0, rtol=0)
    loss = planner_trajectory_loss(state.pose, prediction.body_delta, target,
                                  position_tolerance_m=.3, heading_tolerance_rad=.3)
    loss.backward()
    assert sum(float(parameter.grad.square().sum()) for parameter in updater.planner_parameters if parameter.grad is not None) > 0
    assert all(parameter.grad is None for parameter in updater.model.parameters())
    assert all(parameter.grad is None for parameter in updater.policy.get_submodule("idm").parameters())
    assert all(not parameter.requires_grad for parameter in updater.live_policy.parameters())
    for name, value in tracker.items():
        torch.testing.assert_close(updater.policy.get_submodule("idm").state_dict()[name], value, atol=0, rtol=0)


def test_local_reference_penalizes_standing_lateral_error_and_wrong_heading():
    geometry = ReferenceTrajectory.generate(TrajectoryConfig(speed_m_s=.4), dtype=torch.float64)
    origin = torch.tensor([[8., 0., 0.]], dtype=torch.float64)
    target, commands = geometry.local_segment(origin[:, 0], 20, .02)
    torch.testing.assert_close(target[0, [0, -1], 0], origin.new_tensor([8., 8.16]))
    torch.testing.assert_close(commands[..., 0], torch.full_like(commands[..., 0], .4))
    standing = torch.zeros_like(commands, requires_grad=True)
    walking = standing.detach().clone()
    walking[..., 0] = .008
    def cost(motion, start=origin):
        return planner_trajectory_loss(start, motion, target, position_tolerance_m=.3, heading_tolerance_rad=.3)
    assert float(cost(walking)) < 1e-20
    assert cost(walking, origin + origin.new_tensor([0., .3, 0.])) > 0
    assert cost(walking, origin + origin.new_tensor([0., 0., .3])) > 0
    loss = cost(standing)
    assert float(loss.detach()) > 0
    assert float(torch.autograd.grad(loss, standing)[0][..., 0].sum()) < 0
    rotated = replace(geometry.config, initial_heading_rad=1.0)
    reference = ReferenceTrajectory.generate(rotated, dtype=torch.float64)
    poses, _ = reference.local_segment(reference.arc[:, 0], 20, .02)
    heading = poses[:, 0, 2]
    aligned = torch.stack((torch.zeros_like(heading), torch.zeros_like(heading), heading), -1)
    assert float(planner_trajectory_loss(aligned, walking, poses, position_tolerance_m=.3, heading_tolerance_rad=.3)) < 1e-20


def test_parameter_penalty_restores_fixed_anchor_instead_of_rezeroing():
    parameter = torch.tensor([1., -2.], dtype=torch.float64, requires_grad=True)
    anchor = torch.zeros_like(parameter)
    loss = .001 * planner_parameter_change([parameter], [anchor])
    assert float(loss.detach()) == pytest.approx(.0025)
    torch.testing.assert_close(torch.autograd.grad(loss, parameter)[0],
                               torch.tensor([.001, -.002], dtype=torch.float64))
    with torch.no_grad():
        parameter.mul_(2)
    assert float(planner_parameter_change([parameter], [anchor]).detach()) == pytest.approx(10.)
    torch.testing.assert_close(anchor, torch.zeros_like(anchor), atol=0, rtol=0)


def test_matched_diagnostic_draws_preserve_learner_random_stream():
    model = torch.nn.Linear(1, 1)
    state = capture_rng(model)
    expected = torch.randn(5)
    current = torch.get_rng_state()
    with replay_rng(model, state):
        torch.testing.assert_close(torch.randn(5), expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.get_rng_state(), current, atol=0, rtol=0)


def configure_session(case, checkpoint, *, critic_checkpoint=None, **online):
    node = OmegaConf.load(ROOT / "conf/distill/path_following/planner_wm_lora.yaml")
    node.save_checkpoint_path = str(checkpoint.with_suffix(".online.pt"))
    node.checkpoint_path = str(checkpoint)
    if critic_checkpoint is not None:
        node.critic_checkpoint_path = str(critic_checkpoint)
    node.pose.odometry_source = "simulation"
    node.update_interval_steps = 2
    node.learning = {"online": {"lora_rank": 2, "calibration_windows": 1, "replay_sequence_windows": 1, **online}}
    case.cfg.path_following = node
    case.cfg.online_adaptation.enabled = False
    return create_session(case)


def test_measured_progress_not_clock_controls_turns_and_planner_targets(tmp_path, monkeypatch):
    case, _, contract, model, _ = parts(tmp_path / "inputs")
    wm = save_world_model(tmp_path / "wm.pt", model, contract, training_state={})
    session = configure_session(case, wm, adapt_world_model=False,
                                trajectory={"kind": "circle", "samples": 4, "length_m": .03, "radius_m": .05})
    controller = session.controller
    position = session.env.get_base_pos().copy()
    monkeypatch.setattr(session.env, "get_base_pos", lambda: position.copy())
    try:
        targets = []
        for _ in range(2):
            for _ in range(2):
                session.step_once()
                assert controller._command == pytest.approx([.4, 0., 0.], abs=1e-5)
            controller._finish_learning(wait=True)
            snapshot = torch.load(controller.last_update.diagnostics["snapshot_path"], weights_only=True)
            targets.append(snapshot["reference_poses"])
            torch.testing.assert_close(snapshot["velocity_commands"][0, 0], torch.tensor([.4, 0., 0.]))
        torch.testing.assert_close(targets[0], targets[1], rtol=0, atol=0)
        assert targets[0][0, 0, 0] == 0 and targets[0][0, -1, 2] > 0

        # Only a new measurement advances the live command to the bend, then to the endpoint.
        position[0, 0] = .006
        session.step_once()
        session.step_once()
        assert controller._command[2] > 0
        position[0, :2] = controller.reference_geometry.xy[0, -1].numpy()
        session.step_once()
        session.step_once()
        assert controller._command == pytest.approx([0., 0., 0.], abs=1e-5)
    finally:
        session.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_session_reencodes_after_wm_update_and_publishes_only_completed_pairs(tmp_path, monkeypatch, legacy):
    case, _, contract, model, factory = legacy_parts(tmp_path) if legacy else parts(tmp_path / "inputs")
    raw_policy = copy.deepcopy(case.policy)
    wm = save_world_model(tmp_path / "wm.pt", model, contract, training_state={})
    session = configure_session(case, wm)
    controller, updater = session.controller, session.controller.updater
    live_before = adapter_state(updater.live_policy)
    wm_before = adapter_state(updater.inference_model)
    frozen = {name: parameter.detach().clone() for name, parameter in updater.model.named_parameters()
              if name not in adapter_parameters(updater.model)}
    tracker = copy.deepcopy(updater.policy.idm.state_dict())
    encoded_at = []
    original_encode, original_step = updater._encode, updater._step
    entered, release = Event(), Event()

    def encode(inputs):
        encoded_at.append(updater.wm_updates)
        return original_encode(inputs)

    def step(loss, parameters, optimizer):
        if parameters is updater.planner_parameters:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test failed to release the learner")
        return original_step(loss, parameters, optimizer)

    monkeypatch.setattr(updater, "_encode", encode)
    monkeypatch.setattr(updater, "_step", step)
    try:
        session.step_once()
        session.step_once()
        assert entered.wait(10)
        assert updater.wm_updates == 1 and updater.planner_updates == 0
        assert encoded_at[0] == 0 and 1 in encoded_at and all(version == 1 for version in encoded_at[1:])
        for name, value in live_before.items():
            torch.testing.assert_close(adapter_state(updater.live_policy)[name], value, atol=0, rtol=0)
        for name, value in wm_before.items():
            torch.testing.assert_close(adapter_state(updater.inference_model)[name], value, atol=0, rtol=0)
        session.step_once()  # Physical clock keeps advancing while learning is blocked.
        assert session.env.tick == 3
        release.set()
        controller._finish_learning(wait=True)
        assert updater.planner_updates == 1
        assert any(not torch.equal(adapter_state(updater.live_policy)[name], value) for name, value in live_before.items())
        assert any(not torch.equal(adapter_state(updater.inference_model)[name], value) for name, value in wm_before.items())
        for name, value in frozen.items():
            torch.testing.assert_close(dict(updater.model.named_parameters())[name], value, atol=0, rtol=0)
        for name, value in tracker.items():
            torch.testing.assert_close(updater.policy.idm.state_dict()[name], value, atol=0, rtol=0)
        first_diagnostics = controller.last_update.diagnostics
        json.dumps(first_diagnostics, allow_nan=False)
        snapshot = torch.load(first_diagnostics["snapshot_path"], map_location="cpu", weights_only=True)
        torch.testing.assert_close(snapshot["reference_poses"][:, 0, 0], snapshot["planner_start"]["progress"])
        wm_record = first_diagnostics["wm"]
        assert wm_record["unseen_before_update"] == [True]
        assert wm_record["before_fit"]["unseen_window_motion"]["count"] == 1
        for phase in ("before", "after"):
            measured = snapshot["wm_batch"]["window_delta"]
            predicted = snapshot[f"wm_prediction_{phase}"]["motion_prediction"]
            valid = snapshot[f"wm_prediction_{phase}"]["motion_valid"]
            expected = (predicted - measured)[valid].square().mean(0).sqrt()
            torch.testing.assert_close(torch.tensor(wm_record[f"{phase}_fit"]["motion"]["rmse_m_m_rad"]),
                                       expected, atol=1e-8, rtol=1e-6)
            poses = predicted_poses(snapshot["planner_start"]["pose"],
                                    snapshot[f"planner_prediction_{phase}"]["body_delta"])
            label = "before_update" if phase == "before" else "after_update"
            torch.testing.assert_close(torch.tensor(first_diagnostics["planner"][label]["predicted_poses_m_m_rad"]),
                                       poses, atol=0, rtol=0)
        assert first_diagnostics["planner"]["parameter_change_before"] == 0.
        assert first_diagnostics["planner"]["parameter_change_after"] > 0.
        anchor = {name: value.clone() for name, value in updater.planner_anchor.items()}
        session.step_once()
        session.step_once()
        controller._finish_learning(wait=True)
        second = controller.last_update.diagnostics
        assert second["planner"]["parameter_change_before"] == pytest.approx(
            first_diagnostics["planner"]["parameter_change_after"])
        assert second["planner"]["penalty_gradient_l2_before"] > 0.
        assert second["wm"]["unseen_before_update"] == [True]
        assert Path(second["snapshot_path"]).is_file()
        for name, value in anchor.items():
            torch.testing.assert_close(updater.planner_anchor[name], value, atol=0, rtol=0)
        path = tmp_path / "online.pt"
        updater.save(path)

        def resume_factory(physical):
            result = factory(physical)
            result.policy = copy.deepcopy(raw_policy)
            return result

        restored = PlannerLoRAUpdater.restore(path, resume_factory, expected_contract=contract)
        assert restored.update_counters() == updater.update_counters()
        for name, value in anchor.items():
            torch.testing.assert_close(restored.planner_anchor[name], value, atol=0, rtol=0)
        for target, original in ((restored.model, updater.model), (restored.policy, updater.policy)):
            for name, value in adapter_state(original).items():
                torch.testing.assert_close(adapter_state(target)[name], value, atol=0, rtol=0)
        for left, right in ((restored.model_optimizer, updater.model_optimizer),
                            (restored.planner_optimizer, updater.planner_optimizer)):
            assert left.state_dict()["param_groups"] == right.state_dict()["param_groups"]
            for key, values in right.state_dict()["state"].items():
                for name, value in values.items():
                    torch.testing.assert_close(left.state_dict()["state"][key][name], value, atol=0, rtol=0)
        controller.reset()
        assert updater.update_counters() == restored.update_counters()
        assert not updater.records and not updater.replay
    finally:
        release.set()
        session.close()
    assert all(env.closed for env in case.environments)


def test_full_critic_cycle_uses_real_rows_and_resumes_without_offline_file(tmp_path):
    from unilab.algos.torch.sttt.path_following.planner_critic import TwinCostCritic, save_pretrained_critic

    case, _, contract, model, factory = parts(tmp_path / "inputs")
    wm = save_world_model(tmp_path / "wm.pt", model, contract)
    raw_policy = copy.deepcopy(case.policy)
    # Numerical integration fixture, not a trained-robot artifact: score two analytic
    # constant-offset paths (0 and .25 m); future cost of the second is greater.
    geom = torch.zeros(2, 42)
    geom[1, 0] = .25
    heads = TwinCostCritic(model.feature_dim, geom.shape[1], hidden_dim=8)
    with torch.no_grad():
        for p in heads.parameters():
            p.fill_(.1)
        scores = heads(torch.zeros(2, model.feature_dim), geom, torch.zeros(2, 29))
        ranking = (scores[1] > scores[0]).float().tolist()
    base = save_pretrained_critic(tmp_path / "numerical.pt", heads, LoadedWorldModel(model, contract, {}),
        gamma=.99, position_tolerance_m=.3, heading_tolerance_rad=.3, preview_points=8, preview_spacing_m=.15,
        validation=dict(eligible=all(ranking), validation_examples=2, ranking_pairs=1, ranking_accuracy=ranking))
    session = configure_session(case, wm, critic_checkpoint=base, horizon_steps=3)
    try:
        for _ in range(6):
            session.step_once()
            session.controller._finish_learning(wait=True)
        learner = session.controller.updater
        info = session.controller.last_update.diagnostics
        assert info["critic"]["real_count"] > 0 and info["critic"]["synthetic_count"] > 0
        assert learner.critic.updates > 0 and learner.planner_updates > 0
        assert info["planner"]["horizon_s"] == pytest.approx(.06)
        assert len(info["planner"]["after_update"]["predicted_poses_m_m_rad"][0]) == 4
        saved = tmp_path / "resume.pt"
        learner.save(saved)
        base.unlink()
        def clean_factory(physical):
            rollout = factory(physical)
            rollout.policy = copy.deepcopy(raw_policy)
            return rollout
        restored = PlannerLoRAUpdater.restore(saved, clean_factory, expected_contract=contract)
        assert restored.update_counters() == learner.update_counters()
        for key, tensor in learner.critic.target.state_dict().items():
            torch.testing.assert_close(restored.critic.target.state_dict()[key], tensor, atol=0, rtol=0)
    finally:
        session.close()


def test_wm_only_launcher_compose_and_real_help(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("planner_test_launcher", ROOT / "scripts/launch_latent_pretraining.py")
    import sys
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    monkey_name = spec.name
    sys.modules[monkey_name] = launcher
    try:
        spec.loader.exec_module(launcher)
        policy = tmp_path / "policy.pt"
        policy.touch()
        baseline = tmp_path / "baseline.pt"
        baseline.touch()
        # Real composed physical profile, including dormant added_mass_kg=3.0.
        from unilab.algos.torch.sttt.path_following.pretraining import capture_configuration
        from unilab.algos.torch.sttt.world_model.nominal_data import is_nominal_capture
        source = OmegaConf.to_container(capture_configuration(ROOT, policy, source_overrides=[], seed=1),
                                        resolve=True, enum_to_str=True)
        assert not source["env"]["runtime_payload"]["enabled"] and source["env"]["runtime_payload"]["added_mass_kg"] == 3.
        for split, parent in (("train", "capture/other/train"), ("validation", "validation/heldout")):
            directory = tmp_path / parent
            directory.mkdir(parents=True)
            (directory / "metadata.json").write_text(json.dumps({"transition_count": 10}))
            (directory / "capture.json").write_text(json.dumps({"split": split, "episode_ids": [split], "source_config": source}))
            assert is_nominal_capture(directory)
        for case in ("payload", "friction", "other-condition", "no-config", "no-sidecar", "observed-payload"):
            directory = tmp_path / "capture/nominal" / case
            directory.mkdir(parents=True)
            (directory / "metadata.json").write_text(json.dumps({"transition_count": 100}))
            record = {"episode_ids": ["train"], "condition": "nominal", "source_config": copy.deepcopy(source)}
            if case == "payload":
                record["source_config"]["env"]["runtime_payload"]["enabled"] = True
            elif case == "friction":
                record["source_config"]["env"]["domain_rand"]["randomize_ground_friction"] = True
            elif case == "other-condition":
                record["condition"] = "payload"
            elif case == "no-config":
                del record["source_config"]
            elif case == "observed-payload":
                record["payload_events"] = [{"transition_id": 2, "active": True, "added_mass_kg": 3.}]
            if case != "no-sidecar":
                (directory / "capture.json").write_text(json.dumps(record))
            assert not is_nominal_capture(directory)
        command = launcher.training_command(tmp_path, policy, tmp_path / "output", "uv", stage="wm", baseline_wm=baseline)
        assert command[3] == "scripts/train_latent_world_model.py"
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "conf/sttt")):
            cfg = compose(config_name="planner_wm_pretraining", overrides=command[5:])
        assert cfg.device == "cuda" and cfg.training.microbatch_size == 256
        assert cfg.policy_checkpoint == str(policy) and cfg.response_selection.baseline_checkpoint == str(baseline)
        assert list(cfg.data.train_dirs) == [str(tmp_path / "capture/other/train")]
        assert list(cfg.data.validation_dirs) == [str(tmp_path / "validation/heldout")]
        assert not (tmp_path / "output").exists()
        result = subprocess.run(["uv", "run", "--no-sync", "scripts/launch_latent_pretraining.py", "--help"],
                                cwd=ROOT, capture_output=True, text=True, check=True, timeout=10)
        assert "--stage {all,base,wm}" in result.stdout
    finally:
        sys.modules.pop(monkey_name, None)


def test_matched_evaluation_records_frozen_identification_and_dual_update_modes(tmp_path):
    from test_path_following_evaluation import evaluation_case
    from unilab.algos.torch.sttt.path_following.evaluation import run_path_following_evaluation

    modes = ("planner_wm_frozen", "planner_wm_only", "planner_wm_online")
    case, original, _ = evaluation_case(tmp_path / "evaluation", modes=modes)
    _, _, contract, model, _ = parts(tmp_path / "evaluation" / "inputs", case=case)
    artifact = save_world_model(tmp_path / "evaluation_wm.pt", model, contract)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "conf/sttt")):
        preset = compose(config_name="planner_wm_evaluate")
    cfg = OmegaConf.merge(preset, original, {
        "world_model_checkpoint": str(artifact),
        "planner_learning": {"online": {"lora_rank": 2, "calibration_windows": 1, "replay_sequence_windows": 1}},
    })
    result = run_path_following_evaluation(cfg, root_dir=ROOT, playback_deps=case.deps)
    assert result["complete"], result
    frozen, identified, adapted = result["runs"]
    assert frozen["runtime"]["wm_updates"] == frozen["runtime"]["planner_updates"] == 0
    assert identified["runtime"]["wm_updates"] > 0 and identified["runtime"]["planner_updates"] == 0
    assert adapted["runtime"]["wm_updates"] > 0 and adapted["runtime"]["planner_updates"] > 0
    assert all(run["metrics"]["time_coverage"] == 1. for run in result["runs"])
    assert all(env.closed and not env.autoreset for env in case.environments)


def frozen_capture_case(tmp_path, schedule):
    from types import SimpleNamespace

    from test_path_following_evaluation import evaluation_case

    case, original, _ = evaluation_case(tmp_path / "evaluation", modes=("planner_wm_frozen",))
    _, _, contract, model, _ = parts(tmp_path / "evaluation" / "inputs", case=case)
    wm_path = save_world_model(tmp_path / "wm.pt", model, contract)
    original.source_overrides = []
    factory = case.deps["create_env"]

    def create_env(*args, **kwargs):
        env = factory(*args, **kwargs)
        index = len(case.wrappers)
        outward = (schedule == "miss_then_hit" and index < 2 or
                   schedule == "split_replay" and index == 0 or
                   schedule == "hit_then_miss" and index >= 2)
        if outward:
            position = env.get_base_pos
            env.get_base_pos = lambda: position() * [1., -1., 1.]
        env.capture_rollout_snapshot = lambda: SimpleNamespace(backend_state={
            "physics_state": env.get_base_pos().copy(),
        })
        return env

    case.deps["create_env"] = create_env
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "conf/sttt")):
        preset = compose(config_name="planner_wm_evaluate")
    fork = 4
    cfg = OmegaConf.merge(preset, original, {
        "world_model_checkpoint": str(wm_path), "capture_critic_episodes": True,
        "planner_learning": {"online": {"lora_rank": 2}},
        "critic_capture": {
            "near_line_m": .15, "return_horizon_steps": 2,
            "source_command_bounds": {"policy_sha256": contract["source"]["checkpoint_sha256"],
                                      "ranges": [[0., 1.], [-1., 1.], [-1., 1.]]},
            "cases": [{"initial_lateral_m": -.08, "initial_heading_rad": 0.,
                       "yaw_rate_rad_s": .35, "approach_start_step": 1, "decision_step": fork}],
        },
    })
    if schedule != "fixed":
        cfg.seeds = [17, 18]
        # y=-.08+.003*tick enters this right-side band at tick 7, the last
        # permissible decision (not the nominal fork at 4).
        OmegaConf.update(cfg, "critic_capture.trigger", {
            "first_step": 3, "last_step": 7, "scenario": "right_slow",
            "lateral_band_m": [.058, .060], "crossing_deadband_m": .01,
            "slow_max_m_s": .2, "fast_min_m_s": .4,
        }, force_add=True)
        fork = 7
    return case, cfg, fork


@pytest.mark.parametrize("schedule", ["fixed", "miss_then_hit", "split_replay"])
def test_frozen_capture_replays_one_physical_origin_and_records_real_branch_actions(tmp_path, schedule):
    """Full evaluator/session/archive on analytical I/O. The score path never follows the command."""
    from unilab.algos.torch.sttt.path_following.critic_data import load_critic_episode
    from unilab.algos.torch.sttt.path_following.evaluation import run_path_following_evaluation

    case, cfg, fork = frozen_capture_case(tmp_path, schedule)
    result = run_path_following_evaluation(cfg, root_dir=ROOT, playback_deps=case.deps)
    root = Path(cfg.output_dir)
    if schedule == "split_replay":
        assert not result["complete"] and len(result["runs"]) == 2
        assert result["runs"][0]["stop_reason"] == "trigger_missed"
        assert "disagree" in result["runs"][1]["error"]["message"]
        assert not list(root.rglob("episode.pt"))
        assert (root / result["runs"][1]["directory"] / "episode.pending").is_file()
        return
    assert result["complete"], result
    assert not list(root.rglob("*.pending"))
    valid_runs = result["runs"]
    if schedule == "miss_then_hit":
        assert [r["seed"] for r in valid_runs] == [17, 17, 18, 18]
        assert result["missed_pairs"] == result["valid_pairs"] == 1
        for run in valid_runs[:2]:
            assert run["stop_reason"] == "trigger_missed" and run["completed_steps"] == 8
            assert not (run["tracking_success"] or run["horizon_reached"] or run["complete"])
            assert not (root / run["directory"] / "episode.pt").exists()
        valid_runs = valid_runs[2:]
    episodes = [load_critic_episode(root / run["directory"] / "episode.pt") for run in valid_runs]
    if schedule == "miss_then_hit":
        from unilab.algos.torch.sttt.path_following.evaluation import _capture_evidence
        runtime = OmegaConf.create({"decision_step": 4, "branch": "continue_turn", "trigger": cfg.critic_capture.trigger})
        runtime.trigger.scenario = "right_fast"
        with pytest.raises(ValueError, match="archived pre-action measurements"):
            _capture_evidence(root / valid_runs[0]["directory"] / "episode.pt", runtime,
                              episodes[0].provenance["critic_branch"], 2)
    assert len(episodes) == 2 and len(case.wrappers) == len(result["runs"])
    receipts = [ep.provenance["critic_branch"] for ep in episodes]
    assert {r["branch"] for r in receipts} == {"continue_turn", "reduce_turn"}
    assert receipts[0]["origin_id"] == receipts[1]["origin_id"]
    decisions = []
    for ep, receipt, wrapper in zip(episodes, receipts, case.wrappers[-2:]):
        assert receipt["decision_transition_id"] == fork
        rows = {row.transition_id: row for row in ep.samples}
        decision = rows[fork]
        decisions.append(decision)
        expected_yaw = .35 if receipt["branch"] == "continue_turn" else 0.
        assert rows[fork - 1].current.command[0, 2].item() == pytest.approx(.35)
        assert decision.current.command[0, 2].item() == pytest.approx(expected_yaw)
        assert rows[fork + 1].current.command[0, 2].item() == pytest.approx(0.)
        # SyntheticWrapper reports 70% of the requested target as actually executed.
        torch.testing.assert_close(decision.env_action, .7 * wrapper.actions[fork], rtol=0, atol=0)
    torch.testing.assert_close(decisions[0].current.observation_history, decisions[1].current.observation_history)
    torch.testing.assert_close(decisions[0].path.errors(), decisions[1].path.errors())
    assert not torch.equal(decisions[0].env_action, decisions[1].env_action)


def interrupted_capture(tmp_path, schedule):
    """Restore a crash before pair publication; keep the original requested plan."""
    from unilab.algos.torch.sttt.path_following.evaluation import run_path_following_evaluation

    case, cfg, _ = frozen_capture_case(tmp_path, schedule)
    root = Path(cfg.output_dir)

    def run(action):
        deps = case.deps
        if action == "recover":
            deps = {**deps, "create_env": lambda *a, **kw: pytest.fail("recover constructed an environment")}
        return run_path_following_evaluation(cfg, root_dir=ROOT, playback_deps=deps, capture_action=action)

    expected = run("collect")
    assert expected["complete"], expected
    dirs = [root / row["directory"] for row in expected["runs"]]
    for directory in dirs[:2]:
        (directory / "episode.pt").rename(directory / "episode.pending")
    for directory in dirs[2:]:
        shutil.rmtree(directory)
    (root / "summary.json").write_text(json.dumps({
        **expected, "runs": expected["runs"][:1], "complete": False, "valid_pairs": 0, "missed_pairs": 0,
    }))
    return case, cfg, run, expected, dirs


def test_recover_legacy_sealed_pair_then_resume_only_absent_seed(tmp_path):
    case, cfg, run, expected, dirs = interrupted_capture(tmp_path, "hit_then_miss")
    first, second, *_ = dirs
    for directory in (first, second):
        (directory / "physical_end.json").unlink()
    (second / "summary.json").unlink()
    trace = (second / "runtime.jsonl").read_text().splitlines()
    assert json.loads(trace[-1])["event"] == "learning_complete"
    archives = [(d / "episode.pending").read_bytes() for d in (first, second)]

    prefix = run("recover")
    assert not prefix["complete"]
    assert prefix["runs"] == expected["runs"][:2]
    assert (prefix["valid_pairs"], prefix["missed_pairs"]) == (1, 0)
    assert not list(Path(cfg.output_dir).rglob("episode.pt"))
    assert all(not d.exists() for d in dirs[2:])
    assert archives == [(d / "episode.pending").read_bytes() for d in (first, second)]

    before = len(case.environments)
    resumed = run("resume")
    assert resumed["complete"], resumed
    assert len(case.environments) - before == 2
    assert resumed["runs"][:2] == prefix["runs"]
    assert [r["stop_reason"] for r in resumed["runs"][2:]] == ["trigger_missed"] * 2
    assert (resumed["valid_pairs"], resumed["missed_pairs"]) == (1, 1)
    assert archives == [(d / "episode.pt").read_bytes() for d in (first, second)]
    assert not list(Path(cfg.output_dir).rglob("*.pending"))


def test_recover_missing_summary_after_partial_publication_is_idempotent(tmp_path, monkeypatch):
    from unilab.algos.torch.sttt.path_following.evaluation import run_path_following_evaluation

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from launch_planner_critics import _published_episodes
    _, cfg, run, expected, (first, second) = interrupted_capture(tmp_path, "fixed")
    (first / "episode.pending").rename(first / "episode.pt")
    assert not list(_published_episodes(first.parent))
    (second / "summary.json").unlink()
    end = json.loads((second / "physical_end.json").read_text())
    assert end["summary"]["metrics"] == expected["runs"][1]["metrics"]
    assert end["receipt"] == expected["runs"][1]["critic_branch"]
    assert run("recover") == expected
    assert run("recover") == expected
    assert set(_published_episodes(first.parent)) == {str(d / "episode.pt") for d in (first, second)}
    with pytest.raises(FileExistsError):
        run_path_following_evaluation(cfg, root_dir=ROOT)
    assert (second / "episode.pt").is_file() and not (second / "episode.pending").exists()


@pytest.mark.parametrize("fault", ["wrong_archive", "changed_config", "truncated_directory"])
def test_capture_refuses_invalid_prefix_without_publication_or_recollection(tmp_path, fault):
    case, cfg, run, _, (first, second) = interrupted_capture(tmp_path, "fixed")
    if fault == "wrong_archive":
        shutil.copyfile(first / "episode.pending", second / "episode.pending")
    elif fault == "changed_config":
        cfg.thresholds.dwell_s *= 2
    else:
        (second / "summary.json").unlink()
        (second / "physical_end.json").unlink()
        (second / "trajectory.csv").write_text("")
    action = "resume" if fault == "truncated_directory" else "recover"
    archives = [(d / "episode.pending").read_bytes() for d in (first, second)]
    before = len(case.environments)
    try:
        result = run(action)
    except (ValueError, OSError, RuntimeError):
        pass
    else:
        assert not result["complete"]
    assert len(case.environments) == before
    assert archives == [(d / "episode.pending").read_bytes() for d in (first, second)]
    assert not list(Path(cfg.output_dir).rglob("episode.pt"))
