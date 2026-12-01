"""Archive metadata and split identity, independent of simulator and policy behavior."""
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from unilab.algos.torch.sttt.path_following.critic_data import CriticEpisodeWriter, episode_family_id, load_critic_episode


POLICY = 'a' * 64
ORIGIN = 'b' * 64
CASE = dict(task='G1WalkFlat', sim_backend='mujoco', env={}, ctrl_dt=.02, trajectory={}, torch_seed=3,
            training_seed=3, behavior='frozen_checkpoint_planner_tracker', action_frame='executed_env_input')
PROGRAM = dict(branch='continue_turn', decision_step=4, approach_start_step=1, near_line_m=.2, yaw_rate_rad_s=-.3)


def writer(path, episode_index=0, **case):
    return CriticEpisodeWriter(path, policy_checkpoint_sha256=POLICY, wm_checkpoint_sha256='c' * 64,
                               provenance={**CASE, **case}, episode_index=episode_index)


def test_legacy_identity_and_common_physical_reset(tmp_path):
    def capture(name, branch=None, origin=ORIGIN, **case):
        if branch:
            case['capture_program'] = {**PROGRAM, 'branch': branch}
        output = tmp_path / name
        recording = writer(output, **case)
        if branch:
            recording.set_branch_receipt(origin, branch, PROGRAM['decision_step'])
        recording.finish('recording_cut')
        return load_critic_episode(output)

    old = capture('v1')
    old_id = sha256(json.dumps([POLICY, {**CASE, 'episode_index': 0}], sort_keys=True).encode()).hexdigest()
    assert old.episode_id == old_id and 'critic_branch' not in old.provenance
    turn = capture('turn', 'continue_turn')
    replay = capture('replay', 'continue_turn', 'd' * 64)
    reduce = capture('reduce', 'reduce_turn')
    assert turn.episode_id == replay.episode_id
    assert len({old_id, turn.episode_id, reduce.episode_id}) == 3
    assert turn.provenance['critic_branch'] == dict(origin_id=ORIGIN, branch='continue_turn', decision_transition_id=4)
    family = episode_family_id(old)
    assert all(episode_family_id(ep) == family for ep in (turn, replay, reduce, capture('other_ref', trajectory={'offset': .1})))
    for index, case in enumerate(({'env': {'ground': 'other'}}, {'training_seed': 9}, {'torch_seed': 9}, {'episode_index': 1})):
        assert episode_family_id(capture(f'other_{index}', **case)) != family


def test_branch_provenance_is_owned_and_set_once_at_runtime(tmp_path):
    receipt = dict(origin_id=ORIGIN, branch='continue_turn', decision_transition_id=4)
    with pytest.raises(ValueError, match='not supplied'):
        writer(tmp_path / 'prefilled', capture_program=PROGRAM, critic_branch=receipt)
    program = dict(PROGRAM)
    recording = writer(tmp_path / 'valid', capture_program=program)
    program['branch'] = 'reduce_turn'
    with pytest.raises(ValueError, match='immutable capture_program'):
        recording.set_branch_receipt(ORIGIN, 'reduce_turn', 4)
    recording.set_branch_receipt(**receipt)
    with pytest.raises(ValueError, match='already recorded'):
        recording.set_branch_receipt(**receipt)
    recording.finish('recording_cut')
    assert load_critic_episode(tmp_path / 'valid').provenance['capture_program'] == PROGRAM


@pytest.mark.parametrize('change', [dict(branch='reduce_turn'), dict(decision_transition_id=3),
                                    dict(decision_transition_id=4.), dict(origin_id='not_a_fingerprint'), dict(extra=0)])
def test_loader_rejects_handwritten_receipt(tmp_path, change):
    recording = writer(tmp_path / 'real', capture_program=PROGRAM)
    recording.set_branch_receipt(ORIGIN, 'continue_turn', 4)
    recording.finish('recording_cut')
    with ZipFile(tmp_path / 'real') as archive:
        manifest = json.loads(archive.read('manifest.json'))
    manifest['provenance']['critic_branch'].update(change)
    with ZipFile(tmp_path / 'edited', 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
    with pytest.raises(ValueError, match='critic_branch'):
        load_critic_episode(tmp_path / 'edited')


@pytest.mark.parametrize('outside', [2, 7])
def test_dynamic_receipt_uses_actual_tick_within_window(tmp_path, outside):
    trigger = dict(first_step=3, last_step=6, scenario='left_slow', lateral_band_m=[.03, .1],
                   crossing_deadband_m=.01, slow_max_m_s=.1, fast_min_m_s=.2)
    recording = writer(tmp_path / 'real', capture_program=dict(PROGRAM, trigger=trigger))
    recording.set_branch_receipt(ORIGIN, 'continue_turn', 6)
    recording.finish('recording_cut')
    assert load_critic_episode(tmp_path / 'real').provenance['critic_branch']['decision_transition_id'] == 6
    with ZipFile(tmp_path / 'real') as archive:
        manifest = json.loads(archive.read('manifest.json'))
    manifest['provenance']['critic_branch']['decision_transition_id'] = outside
    with ZipFile(tmp_path / 'edited', 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
    with pytest.raises(ValueError, match='critic_branch'):
        load_critic_episode(tmp_path / 'edited')


@pytest.mark.parametrize('outcome', ['recording_cut', 'terminated', 'runtime_error', 'localization_failure'])
def test_fork_not_reached_preserves_original_outcome_and_never_loads(tmp_path, outcome):
    path = tmp_path / 'incomplete'
    recording = writer(path, capture_program=PROGRAM)
    if outcome in ('runtime_error', 'localization_failure'):
        recording.finish(outcome)  # Cleanup must not mask the live controller exception.
    else:
        with pytest.raises(ValueError, match=outcome):
            recording.finish(outcome)
    with pytest.raises(ValueError, match=f'{outcome}.*missing critic_branch'):
        load_critic_episode(path)
