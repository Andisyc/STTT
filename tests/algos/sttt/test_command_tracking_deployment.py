"""Exercise the actual playback factory and GRAD path using existing synthetic physical I/O."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from test_command_online import archived_anchored_checkpoint
from test_latent_world_model import captured_query, parts
from test_path_following_runtime import ROOT, create_session, runtime_case
from unilab.algos.torch.distill.fada.frozen_tracker import bind_frozen_tracker, export_frozen_tracker
from unilab.algos.torch.distill.fada.runtime_policy import get_fada_runtime_spec
from unilab.algos.torch.sttt.path_following.command_setup import prepare_command_tracking
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_state
from unilab.algos.torch.sttt.world_model.checkpoint import save_world_model


def test_oat_export_command_calibration_and_frozen_holdout(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source = tmp_path / 'source'
        case, profile, contract, model, _ = parts(source)
        oat_case = runtime_case(tmp_path / 'oat', enabled=False, online=True)
        oat_session = create_session(oat_case)
        tracker = tmp_path / 'tracker.pt'
        try:
            for _ in range(12):
                oat_session.step_once()
            export_frozen_tracker(tracker, oat_session.controller, source / 'policy.pt')
            _, target_action = captured_query(oat_case, profile)
        finally:
            oat_session.close()
        with pytest.raises(ValueError, match='different source'):
            bind_frozen_tracker(case.policy.idm, tracker, '0' * 64)
        bind_frozen_tracker(case.policy.idm, tracker, contract['source']['checkpoint_sha256'])
        _, deployed_action = captured_query(case, profile)
        torch.testing.assert_close(deployed_action, target_action, atol=2e-6, rtol=2e-6)
        fixed_idm = {name: value.clone() for name, value in case.policy.idm.state_dict().items()}

        wm = save_world_model(tmp_path / 'wm.pt', model, contract)
        settings = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_command_lora.yaml')
        settings.deployment_gait_frequency_hz = 1.25  # Deliberately different from the source's 1.5 Hz.
        settings.pose.odometry_source = 'simulation'
        settings.tracker_checkpoint_path = str(tracker)
        settings.checkpoint_path = str(wm)
        settings.learning = {'online': {'lora_rank': 2, 'warmup_windows': 1, 'wm_ensemble_size': 1,
                                        'planner_batch_windows': 1, 'tracking_tolerances': [.0001, .0001, .0001]}}
        case.cfg.path_following = settings
        session = create_session(case)
        try:
            assert session.env.cfg.reward_config.gait_frequency == session.controller.updater.rollout.profile.gait_frequency == 1.25
            initial = adapter_state(case.policy.planner)
            for step in range(6):
                # Change the velocity inside windows, through actual ENV command state.
                session.env.state.info['commands'][0] = [.4, .1, .2 if step % 2 else -.1]
                session.step_once()
                if step % 2:
                    session.controller.flush_learning()
            session.controller.freeze_for_evaluation()
            frozen = adapter_state(case.policy.planner)
            saved = tmp_path / 'command-calibrated.pt'
            session.controller.updater.save(saved)
            published = session.controller.updater.published_version
            assert any(not torch.equal(value, frozen[name]) for name, value in initial.items())
            session.reset()
            for _ in range(4):
                session.env.state.info['commands'][0] = [.28, -.13, .43]
                session.step_once()
            session.controller.freeze_for_evaluation()
            for name, value in adapter_state(case.policy.planner).items():
                torch.testing.assert_close(value, frozen[name], atol=0, rtol=0)
            for name, value in case.policy.idm.state_dict().items():
                torch.testing.assert_close(value, fixed_idm[name], atol=0, rtol=0)
        finally:
            session.close()
        fresh, *_ = parts(tmp_path / 'fresh')
        fresh.cfg.path_following = OmegaConf.create(OmegaConf.to_container(settings))
        fresh.cfg.path_following.resume_checkpoint_path = str(saved)
        fresh.cfg.path_following.deployment_gait_frequency_hz = None
        restored = create_session(fresh)
        try:
            assert restored.env.cfg.reward_config.gait_frequency == restored.controller.updater.rollout.profile.gait_frequency == 1.25
            assert restored.controller.updater.published_version == published
            _check_archived_playback(tmp_path, saved, settings, published, frozen, restored.env)
        finally:
            restored.close()
        fresh.cfg.path_following.deployment_gait_frequency_hz = 1.5
        with pytest.raises(ValueError, match='differs from the saved calibration'):
            create_session(fresh)

    finally:
        torch.set_num_threads(threads)


def _check_archived_playback(tmp_path, saved, settings, published, frozen, env):
    archive = tmp_path / 'legacy.pt'
    archived_anchored_checkpoint(saved, archive, 5)
    old, profile, *_ = parts(tmp_path / 'archive-source')
    old.cfg.path_following = OmegaConf.create(OmegaConf.to_container(settings))
    old.cfg.path_following.resume_checkpoint_path = str(archive)
    old.cfg.path_following.learning.online.bucket_capacity = 8  # Archived script override; not a new knob.
    kwargs = dict(cfg=old.cfg, playback_cfg=old.playback, root_dir=ROOT,
                  checkpoint_path=tmp_path / 'archive-source' / 'policy.pt', policy=old.policy,
                  profile=profile, spec=get_fada_runtime_spec(old.policy), device='cpu')
    with pytest.raises(ValueError, match='frozen playback only'):
        prepare_command_tracking(old.cfg.path_following, **kwargs)
    old.cfg.demo = {'figure_eight': {'enabled': True}}
    setup = prepare_command_tracking(old.cfg.path_following, **kwargs)
    replay = setup.bind(SimpleNamespace(policy=old.policy, profile=setup.execution_profile), env)
    assert replay.published_version == published and not replay.solver.memory.clips
    for name, value in adapter_state(old.policy.planner).items():
        torch.testing.assert_close(value, frozen[name], atol=0, rtol=0)


def test_legacy_deployment_clock_keeps_source_identity(tmp_path):
    from test_latent_world_model import legacy_case
    from unilab.algos.torch.distill.fada.legacy_deployment import build_legacy_playback_env_override

    _, source = legacy_case(tmp_path / 'inputs')
    execution = replace(source, gait_frequency=1.5)
    restored = build_legacy_playback_env_override(execution, {})
    assert restored['reward_config']['gait_frequency'] == 1.5
    assert source.source_profile['environment_config']['reward_config']['gait_frequency'] == 1.
