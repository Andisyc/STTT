import math

import numpy as np
import torch

from test_planner_critic_updates import numerical_rollout
from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig
from unilab.algos.torch.sttt.world_model.nominal_response import (
    FrozenResponseProbe, _response_errors, build_nominal_response_cases,
)


def test_fixed_holdouts_separate_physical_windows_and_cover_commands():
    select, report = (build_nominal_response_cases(split=s, seed=12) for s in ('selection', 'report'))
    assert select == build_nominal_response_cases(split='selection', seed=12)
    assert select[0].physical_seed != report[0].physical_seed
    assert {c.direction_seed for c in select}.isdisjoint(c.direction_seed for c in report)
    for a in select:
        for b in report:
            assert abs(a.start_tick - b.start_tick) >= 10
    for suite in (select, report):
        commands = {c.regime: np.array(c.commands) for c in suite}
        assert all(t.shape == (10, 3) for t in commands.values())
        assert (commands['straight'][:, 0] > 0).all() and not commands['straight'][:, 1:].any()
        assert (commands['side'][:, 1] != 0).all() and not commands['side'][:, [0, 2]].any()
        assert (commands['left'][:, 2] > 0).all() and (commands['right'][:, 2] < 0).all()
        assert np.any(np.diff(np.sign(commands['switch'][:, 2])) != 0)


def test_source_basis_and_direction_do_not_follow_ambient_rng_or_wm(tmp_path):
    config = CommandOnlineConfig(lora_rank=2, lora_alpha=2.)
    with torch.random.fork_rng(devices=[]):
        probes = []
        for ambient_seed in (1, 83):
            torch.default_generator.manual_seed(ambient_seed)
            r = numerical_rollout(tmp_path / str(ambient_seed), True)
            probes.append(FrozenResponseProbe(r, config, basis_seed=75, source_sha256='source', wm_sha256=str(ambient_seed)))
        a, b = probes
        torch.testing.assert_close(a.before, b.before, rtol=0, atol=0)
        d = a.direction(4)
        torch.testing.assert_close(d, b.direction(4), rtol=0, atol=0)
        assert not torch.equal(d, a.direction(5))
        assert math.isclose(float(d.norm()), config.max_step_norm, rel_tol=1e-5)
        original_idm = {k: p.clone() for k, p in a.rollout.policy.idm.state_dict().items()}
        a.layout.copy_to_(a.parameters, a.before + d)
        for k, p in a.rollout.policy.idm.state_dict().items():
            assert torch.equal(original_idm[k], p)
        for name, p in a.parameters.items():
            if name.endswith('_B.weight'):
                assert p.abs().sum() > 0
            else:
                assert torch.equal(p, b.parameters[name])


def test_axis_errors_preserve_gain_and_sign_and_do_not_divide_by_null_motion():
    r = _response_errors([-.004, 1e-8, -.02], [.002, 0., -.04])
    np.testing.assert_allclose(r['error'], [-.006, 1e-8, .02])
    np.testing.assert_allclose(r['magnitude_error'], [.002, 1e-8, -.02])
    assert r['sign_correct'] == [False, None, True]
    assert r['magnitude_ratio'] == [2., None, .5]
    assert r['true_near_zero'] == [False, True, False]
    near = _response_errors([0., .1, -math.pi + .002], [.2, 1e-8, math.pi - .001])
    assert near['sign_correct'][:2] == [False, None]
    np.testing.assert_allclose(near['error'][2], .003)
