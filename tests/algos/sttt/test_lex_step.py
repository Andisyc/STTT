"""Small analytical Planner/reference problems; no simulator or learned WM required."""
import pytest
import torch

from unilab.algos.torch.sttt.world_model.lex_step import solve_lex_step


DTYPE = torch.float64


def _problem(n, slots=1, frames=1):
    return dict(theta=torch.zeros(n, dtype=DTYPE), jac=torch.zeros(12, n, dtype=DTYPE),
                error=torch.zeros(4, 3, dtype=DTYPE), tolerances=torch.ones(3, dtype=DTYPE),
                best=torch.zeros(slots, frames, 66, dtype=DTYPE), protected=torch.zeros(slots, dtype=torch.bool),
                scales=torch.ones(66, dtype=DTYPE), step_limit=10., slot_limit=.04, forward_check=None)


def test_violating_slot_reenters_task_solve_instead_of_scaling_free_step():
    p = _problem(2, slots=2)
    p['jac'][:2] = torch.eye(2)
    p['error'][0, :2] = -1
    p['protected'][1] = True
    p['ref_fn'] = lambda x: torch.stack((x[0] * 0, x[0]))[:, None, None].expand_as(p['best'])
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and 'slot:1' in diag['active_constraints']
    assert diag['first_level_resolves'] >= 1
    assert .199 < step[0] <= .2 and step[1].item() == pytest.approx(1.)
    assert diag['protected_slot_mse_max'] <= p['slot_limit']


def test_reference_breaks_task_tie_without_sacrificing_task_or_adding_unused_motion():
    p = _problem(3)
    p['jac'][0, 0] = 1
    p['error'][0, 0] = -1
    # x0=1 minimizes task, x1=-1 uniquely cancels reference drift; x2 is invisible.
    p['ref_fn'] = lambda x: (x[0] + x[1]).expand_as(p['best'])
    step, diag = solve_lex_step(**p)
    torch.testing.assert_close(step, step.new_tensor([1., -1., 0.]), atol=1e-8, rtol=0)
    assert diag['accepted']


def test_current_bound_is_peak_decision_rms_over_all_horizon_offsets():
    p = _problem(1, frames=2)
    pattern = p['best'].unsqueeze(-2).repeat(1, 1, 4, 1)
    pattern[0, 1, 0, :] = 2
    p.update(best=torch.zeros_like(pattern), step_limit=.3, ref_fn=lambda x: x[0] * pattern)
    p['jac'][0, 0] = 1
    p['error'][0, 0] = -1
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and 'frame:1' in diag['active_constraints']
    assert .299 < step.item() <= .3


def test_real_nonlinear_old_slot_redirects_step_and_already_over_cap_may_improve():
    p = _problem(2, slots=2)
    p['jac'][:2] = torch.eye(2)
    p['error'][0, :2] = -1
    p['protected'][1] = True
    # Zero slope at the origin: a baseline tangent alone misses this violation.
    p['ref_fn'] = lambda x: torch.stack((x[0] * 0, x[0].square()))[:, None, None].expand_as(p['best'])
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and 'slot:1' in diag['active_constraints']
    assert .446 < step[0] <= .04 ** .25 and step[1].item() == pytest.approx(1.)
    p['best'][1].fill_(1.5)
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and step[0].item() == pytest.approx(1.)
    assert p['slot_limit'] < diag['protected_slot_mse_max'] < 1.5**2


def test_member_and_window_errors_do_not_cancel_and_denied_forward_never_commits():
    p = _problem(1)
    p['jac'][0, 0] = 1
    p['jac'][3, 0] = -1
    p['error'][:2, 0] = torch.tensor([-1., 1.], dtype=DTYPE)
    p['jac'] = torch.stack((p['jac'], 2 * p['jac']))
    p['ref_fn'] = lambda x: p['best']
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and step.item() == pytest.approx(.6)
    p['forward_check'] = lambda d: False
    step, diag = solve_lex_step(**p)
    assert torch.equal(step, torch.zeros_like(step))
    assert not diag['accepted'] and diag['rejection'] == 'forward_check' and diag['backtracks'] > 0


def test_active_slot_can_recruit_parameter_outside_task_rows():
    p = _problem(2, slots=2)
    p['jac'][0, 0] = 1
    p['error'][0, 0] = -1
    p['protected'][1] = True
    p['ref_fn'] = lambda x: torch.stack((x[0] * 0, x.sum()))[:, None, None].expand_as(p['best'])
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and 'slot:1' in diag['active_constraints']
    torch.testing.assert_close(step, step.new_tensor([1., -1.]), atol=1e-6, rtol=0)


def test_single_window_tolerances_weight_competing_physical_axes():
    p = _problem(1)
    p['jac'][:2] = 1
    p['tolerances'][1] = 2.
    p['error'][0, 0] = -1
    p['ref_fn'] = lambda x: p['best']
    step, diag = solve_lex_step(**p)
    assert diag['accepted'] and step.item() == pytest.approx(.8)


@pytest.mark.parametrize(('deficit', 'expected'), [(2., 1.), (-2., 0.)])
def test_recovery_improves_deficit_without_punishing_surplus(deficit, expected):
    p = _problem(1)
    p['jac'][0, 0] = 1.
    p['ref_fn'] = lambda x: x[0].expand_as(p['best'])
    step, _ = solve_lex_step(**p, recovery=(p['theta'].new_tensor([deficit]),
                                            p['theta'].new_tensor([[-1.]])))
    assert step.item() == pytest.approx(expected, abs=1e-6)
