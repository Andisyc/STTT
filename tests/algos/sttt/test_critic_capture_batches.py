"""Supplemental capture planning only: no playback sessions, checkpoints or output files."""
from copy import deepcopy
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.algos.torch.sttt.path_following.critic_capture_batches import make_capture_batches
from unilab.algos.torch.sttt.path_following.evaluation import _capture_variants

ROOT = Path(__file__).resolve().parents[3]
CRITERIA = dict(lateral_band_m=[.05, .07], crossing_deadband_m=.02, slow_max_m_s=.045, fast_min_m_s=.1)


@pytest.fixture
def capture_inputs():
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'conf/sttt')):
        base = OmegaConf.to_container(compose(config_name='planner_wm_evaluate'), resolve=True)
    cases = {f'{side}_{speed}': {'initial_lateral_m': sign * .09, 'initial_heading_rad': .03 * sign,
                                 'yaw_rate_rad_s': -.35 * sign, 'approach_start_step': 2, 'decision_step': step}
             for side, sign in [('left', 1), ('right', -1)] for speed, step in [('slow', 20), ('fast', 31)]}
    base.update(policy_checkpoint='assets/policy.pt', profile_path='assets/profile.yaml',
                world_model_checkpoint='outputs/wm.pt', output_dir='outputs/critic_capture/train/original',
                modes=['planner_wm_frozen'], conditions=['clean'], pose_source='simulation',
                capture_critic_episodes=True, seeds=[0, 2], duration_s=9.74,
                thresholds={'lateral_tolerance_m': .1, 'heading_tolerance_rad': .2, 'dwell_s': .2,
                            'crossing_deadband_m': .01, 'minimum_forward_progress_m': .02},
                source_overrides=['online_adaptation.window_size=2'],
                critic_capture={'cases': [dict(cases['left_slow'], decision_step=10)],
                               'return_horizon_steps': 459, 'near_line_m': .15,
                               'source_command_bounds': {'policy_sha256': 'a' * 64,
                                                         'ranges': [[0., .8], [-.4, .4], [-.6, .6]]}})
    return base, cases


def test_fixed_pairs_match_evaluator_contract_and_preserve_source(capture_inputs, tmp_path):
    base, cases = capture_inputs
    original = deepcopy(base)
    old = [0, 2, 3, 5, 2**32 - 1]  # Includes held-out seeds and the uint32 upper boundary.
    root = tmp_path / 'critic_capture'
    batches = make_capture_batches(base, cases, iter(old), root, .02, 459, criteria=CRITERIA)
    assert batches.keys() == {f'{split}/{name}' for split in ('train', 'validation') for name in cases}
    all_seeds = []
    for key, cfg in batches.items():
        split, name = key.split('/')
        expected = deepcopy(original)
        expected['output_dir'] = str(root / split / 'supplement_v2' / name)
        expected['critic_capture']['cases'] = [cases[name]]
        first, last = (3, 45) if name.endswith('_slow') else (6, 56)
        expected['critic_capture']['trigger'] = dict(CRITERIA, scenario=name, first_step=first, last_step=last)
        expected['duration_s'] = (last + 459 + 1) * .02
        expected['seeds'] = cfg['seeds']
        assert cfg == expected
        assert len(cfg['seeds']) == 2
        all_seeds.extend(cfg['seeds'])
        program = OmegaConf.to_container(OmegaConf.create(cfg).critic_capture, resolve=True)
        variants = _capture_variants(program)
        assert [runtime['branch'] for _, _, runtime in variants] == ['continue_turn', 'reduce_turn']
        assert all(runtime['decision_step'] == cases[name]['decision_step'] for _, _, runtime in variants)
        assert all(runtime['trigger'] == expected['critic_capture']['trigger'] for _, _, runtime in variants)
    assert len(all_seeds) == len(set(all_seeds)) == 16
    assert set(all_seeds).isdisjoint(old) and all(0 <= s < 2**32 for s in all_seeds)
    assert not root.exists()
    batches['train/left_slow']['critic_capture']['source_command_bounds']['ranges'][2][0] = -.5
    assert batches['validation/left_slow']['critic_capture']['source_command_bounds']['ranges'][2][0] == -.6
    assert base == original


def test_embedded_source_profile_is_not_replaced(capture_inputs):
    base, cases = capture_inputs
    base['profile_path'] = None
    del base['critic_capture']['source_command_bounds']
    for job in make_capture_batches(base, cases, base['seeds'], 'out', .02, 459, criteria=CRITERIA).values():
        assert job['profile_path'] is None and 'source_command_bounds' not in job['critic_capture']


@pytest.mark.parametrize('change', [
    {'conditions': ['delayed_payload']}, {'capture_critic_episodes': False}, {'modes': ['planner_wm_online']},
    {'pose_source': 'cuvslam'}, {'world_model_checkpoint': None}, {'critic_capture': None},
    {'duration_s': 9.751}, {'seeds': [0, 0]}, {'seeds': [2**32]},
])
def test_rejects_unsuitable_base(capture_inputs, change):
    base, cases = capture_inputs
    base.update(change)
    with pytest.raises(ValueError):
        make_capture_batches(base, cases, [0, 2], 'out', .02, 459, criteria=CRITERIA)


def test_refuses_shorter_return_missing_seed_and_unreachable_commands(capture_inputs):
    base, cases = capture_inputs
    with pytest.raises(ValueError, match='horizon'):
        make_capture_batches(base, cases, [0, 2], 'out', .02, 458, criteria=CRITERIA)
    with pytest.raises(ValueError, match='used_seeds'):
        make_capture_batches(base, cases, [0], 'out', .02, 459, criteria=CRITERIA)
    cases['right_fast']['yaw_rate_rad_s'] = .61
    with pytest.raises(ValueError, match='source_command_bounds'):
        make_capture_batches(base, cases, [0, 2], 'out', .02, 459, criteria=CRITERIA)


def test_upgrade_preserves_failed_batch_and_seed_assignments_without_collecting(capture_inputs, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from prepare_critic_capture import upgrade_plan, write_batches

    root = tmp_path / 'captures'
    old, new = tmp_path / 'fixed', tmp_path / 'triggered'
    base, cases = capture_inputs
    saved = {}
    for i, (name, case) in enumerate(cases.items()):
        for split, first in [('train', 10), ('validation', 30)]:
            cfg = deepcopy(base)
            cfg['seeds'] = [first + 2 * i, first + 2 * i + 1]
            cfg['critic_capture']['cases'] = [case]
            cfg['output_dir'] = str(root / split / 'supplement_v1' / name)
            saved[f'{split}/{name}'] = cfg
    write_batches(old, saved, CRITERIA, {})
    failed = root / 'train/supplement_v1/left_slow/summary.json'
    failed.parent.mkdir(parents=True)
    failed.write_text('original failure')
    upgrade_plan(root, old, new, .02)
    for key, cfg in saved.items():
        actual = OmegaConf.load(new / (key.replace('/', '_') + '.yaml'))
        assert actual.seeds == cfg['seeds']
        assert actual.critic_capture.cases == cfg['critic_capture']['cases']
        assert not Path(actual.output_dir).exists()
        assert actual.critic_capture.trigger.last_step + 460 <= round(actual.duration_s / .02)
    assert failed.read_text() == 'original failure'
    with pytest.raises(FileExistsError):
        upgrade_plan(root, old, new, .02)
