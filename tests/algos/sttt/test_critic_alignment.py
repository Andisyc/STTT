"""Exercise the existing policy/session hooks with analytical sensor I/O, not robot dynamics."""
from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from test_latent_world_model import parts
from test_path_following_runtime import DelayedPoses, ROOT, create_session
from test_planner_wm_lora import legacy_parts, one_thread as one_thread
from unilab.algos.torch.sttt.path_following.critic_data import load_critic_episode
from unilab.algos.torch.sttt.world_model.checkpoint import save_world_model


class _DelayedReceipts(DelayedPoses):
    """Receive t's raw poses one tick later still; never back-date their arrival."""

    def reset(self):
        super().reset()
        self.previous = ()

    def complete_step(self, control):
        update = super().complete_step(control)
        old, self.previous = self.previous, update.received_poses
        return replace(update, received_poses=tuple(replace(r, available_at_ns=control.end_ns) for r in old))


@pytest.mark.parametrize(('legacy', 'delay'), [(False, 0), (True, 2)])
def test_capture_joins_real_successor_query_and_preserves_physical_clock(tmp_path, legacy, delay):
    case, _, contract, model, _ = legacy_parts(tmp_path) if legacy else parts(tmp_path / 'inputs')
    wm = save_world_model(tmp_path / 'wm.pt', model, contract, training_state={})
    node = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_wm_lora.yaml')
    node.checkpoint_path = str(wm)
    node.critic_episode_path = str(tmp_path / 'episode.pt')
    node.pose.odometry_source = 'simulation'
    node.learning = {'online': {'adapt_world_model': False, 'adapt_planner': False}}
    case.cfg.path_following = node
    case.cfg.online_adaptation.enabled = False
    case.deps['create_pose_runtime'] = lambda env, config: _DelayedReceipts(env, config, delay=delay)
    session = create_session(case)
    session.set_autoreset(False)
    controller = session.controller
    actual, inputs = [], []
    transform = controller.playback.future_transform

    def capture(query):
        inputs.append(tuple(v.detach().clone() for v in (query.observation_history, query.action_history,
                                                         query.history_valid_mask, query.command)))
        return transform(query)

    controller.playback.future_transform = capture
    try:
        for i in range(7):
            session.env.state.info.update(runtime_payload_active=np.array([i >= 2]),
                                          runtime_payload_added_mass_kg=np.array([1.5 if i >= 2 else 0.]))
            session.step_once()
            actual.append(torch.as_tensor(session.env.state.info['current_actions']).float().clone())
        # Capture must not project any old pose or perturb live progress when successor commands arrive.
        assert controller.collector.reference.current_state.pose[0, 0].item() == pytest.approx((7-delay)*.01, abs=1e-6)
    finally:
        session.close()
    episode = load_critic_episode(tmp_path / 'episode.pt')
    assert episode.outcome == 'recording_cut'
    assert episode.wm_checkpoint_sha256 == hashlib.sha256(wm.read_bytes()).hexdigest()
    assert episode.policy_checkpoint_sha256 == contract['source']['checkpoint_sha256']
    assert episode.provenance['payload_events'] == [dict(transition_id=0, active=False, added_mass_kg=0.),
                                                   dict(transition_id=2, active=True, added_mass_kg=1.5)]
    ids = [row.transition_id for row in episode.samples]
    assert ids == list(range(min(6, 7-delay)))  # No invented final action/command, no extrapolated pose.
    for row in episode.samples:
        i = row.transition_id
        assert (row.start_ns, row.end_ns) == (20_000_000*i, 20_000_000*(i+1))
        for query, t in ((row.current, i), (row.next, i+1)):
            for value, expected in zip((query.observation_history, query.action_history, query.history_valid_mask,
                                        query.command), inputs[t], strict=True):
                torch.testing.assert_close(value, expected, atol=0, rtol=0)
            assert bool(query.ego_valid[0, -1, 0]) == (t >= 2)
            assert torch.count_nonzero(query.previous_env_actions[:, :1]).item() == 0
        torch.testing.assert_close(row.env_action, actual[i], atol=0, rtol=0)
        assert row.path.reference is row.next_path.reference
        assert row.path.pose[0, 0].item() == pytest.approx(i*.01, abs=1e-6)
        assert row.next_path.pose[0, 0].item() == pytest.approx((i+1)*.01, abs=1e-6)


def test_terminal_and_reset_never_form_a_cross_episode_pair(tmp_path):
    case, _, contract, model, _ = parts(tmp_path / 'inputs')
    wm = save_world_model(tmp_path / 'wm.pt', model, contract, training_state={})
    node = OmegaConf.load(ROOT / 'conf/distill/path_following/planner_wm_lora.yaml')
    node.checkpoint_path = str(wm)
    node.critic_episode_path = str(tmp_path / 'capture.pt')
    node.pose.odometry_source = 'simulation'
    node.learning = {'online': {'adapt_world_model': False, 'adapt_planner': False}}
    case.cfg.path_following = node
    case.cfg.online_adaptation.enabled = False
    session = create_session(case)
    session.set_autoreset(False)
    try:
        session.step_once()
        case.wrappers[-1].terminal_next = True
        session.step_once()
        session.reset()
        session.step_once()
        session.step_once()
    finally:
        session.close()
    first, second = [load_critic_episode(tmp_path / name) for name in ('capture.pt', 'capture.0001.pt')]
    assert (first.outcome, second.outcome) == ('terminated', 'recording_cut')
    assert first.episode_id != second.episode_id
    a, b = first.samples[0], second.samples[0]
    assert len(first.samples) == len(second.samples) == 1
    assert a.transition_id == b.transition_id == a.start_ns == b.start_ns == 0
    assert b.sequence_id > a.sequence_id and b.tracking_epoch > a.tracking_epoch
    assert not a.current.ego_valid.any() and not b.current.ego_valid.any()
