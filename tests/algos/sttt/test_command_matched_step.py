"""Common-draw tangent reports must describe the same physical actor step in both frames."""
from dataclasses import replace

import pytest
import torch

from test_command_online import learner_case  # noqa: F401


def test_matched_segment_tangents_compose_to_whole_window(learner_case):
    learner, window, *_ = learner_case
    before = window.theta_exec
    after = before + .01 * torch.randn(before.shape, generator=torch.Generator().manual_seed(82))
    direction = after - before
    seed = 91
    split = replace(window, segments=((0, 1), (1, 2)))
    whole = replace(window, segments=((0, 2),))
    report = learner.probe_matched_step(split, before, after, seed=seed)
    old, free_jd = learner.predict_heldout(whole, before, seed=seed, direction=direction)
    new, _ = learner.predict_heldout(whole, after, seed=seed)
    _, anchored_jac = learner.rollout.linearize_anchored_windows(
        (whole,), parameters=learner._ordered_actor, generator=learner._generator(seed))
    for key, expected in [('free_wm_before', old), ('free_wm_after', new), ('free_Jd', free_jd),
                          ('anchored_Jd', anchored_jac @ direction.to(anchored_jac))]:
        torch.testing.assert_close(expected.new_tensor(report[key]), expected, atol=1e-6, rtol=1e-4)
    # Both tangents must match on tick zero (same physical history and posterior).
    torch.testing.assert_close(torch.tensor(report['segments'][0]['free_Jd']),
                               torch.tensor(report['segments'][0]['anchored_Jd']), atol=1e-7, rtol=1e-5)
    assert len(report['segments']) == 2


def test_matched_probe_restores_actor_after_counterfactual_failure(learner_case, monkeypatch):
    learner, window, *_ = learner_case
    window = replace(window, segments=((0, 2),))
    before = window.theta_exec
    after = before + .2
    run = learner.rollout.run_command_window

    def fail_at_counterfactual(*args, **kwargs):
        if torch.equal(learner.layout.flatten(learner._actor), after):
            raise RuntimeError('counterfactual failed')
        return run(*args, **kwargs)

    monkeypatch.setattr(learner.rollout, 'run_command_window', fail_at_counterfactual)
    with pytest.raises(RuntimeError, match='counterfactual failed'):
        learner.probe_matched_step(window, before, after, seed=12)
    torch.testing.assert_close(learner.layout.flatten(learner._actor), before, atol=0, rtol=0)
