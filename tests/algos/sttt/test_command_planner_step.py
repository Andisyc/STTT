import math
from types import SimpleNamespace

import pytest
import torch

from unilab.algos.torch.distill.fada.official_model import build_official_fada_student
from unilab.algos.torch.distill.fada.runtime_policy import get_fada_runtime_spec, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, inject_planner_lora
from unilab.algos.torch.sttt.world_model.command_planner_step import FunctionalPlannerReference, select_step
from unilab.algos.torch.sttt.world_model.recursive_update import ParameterLayout, build_parameter_layout
from unilab.algos.torch.sttt.world_model.trajectory_memory import TrajectoryClip
from unilab.algos.torch.sttt.world_model.trajectory_objective import prepare_history


def samples(slopes):
    obs = torch.tensor(slopes).reshape(-1, 1, 1)
    return PlannerSamples(obs, obs * 0., torch.ones(len(obs), 1, dtype=torch.bool),
                          torch.zeros(len(obs), 3), obs * 0.)


def linear(theta, batch):
    return theta[0] * batch.observation_history


def clip(measured=((0., 0., 0.),), *, target=None, turns=None, forecast=None, saved=None, executed=None):
    # Only replace the WM: the objective must use real same-turn SE(2) aggregation.
    class AnalyticClip(TrajectoryClip):
        def predict_segments(self, parameter):
            return forecast(parameter) if forecast is not None else torch.zeros_like(self.measured) * parameter.sum()

    measured = torch.tensor(measured)
    n = len(measured)
    commands = torch.tensor([[1., 0., turn] for turn in (turns or (1.,) * n)]).repeat_interleave(10, dim=0)
    return AnalyticClip(identity=(0, 0), seed=0, version=0, theta=torch.zeros(1) if executed is None else executed,
        commands=commands, segments=tuple((10*i, 10*(i+1)) for i in range(n)), fractions=torch.ones(n),
        history={}, source_phases=None, velocity=torch.zeros(3), measured=measured,
        target=torch.zeros_like(measured) if target is None else torch.tensor(target), _samples=saved,
        _cfg=SimpleNamespace(planner_batch_windows=n))


def prepare(clips, theta=None, *, slots=None, axis_weights=(1., 1., 1.), keep_weight=1.):
    theta = torch.zeros(1) if theta is None else theta
    parameter = torch.nn.Parameter(theta.clone())
    layout = ParameterLayout(('adapter',), (tuple(theta.shape),))
    history = prepare_history(SimpleNamespace(clips=clips), parameter, layout, (parameter,), theta,
                              SimpleNamespace(axis_weights=axis_weights, keep_weight=keep_weight, reference_weight=keep_weight),
                              selected=tuple((slot, clips[slot]) for slot in (range(len(clips)) if slots is None else slots)))
    return history, parameter


def solve(current, *clips, error=(-1., 0., 0.), reference=linear, slots=None, jacobian=None, **opts):
    config = dict(axis_weights=(1., 1., 1.), cg_iters=15, gamma=1/7, keep_weight=0.,
                  current_limit=1., max_backtracks=2)
    config.update(opts)
    j = torch.tensor([[1.], [0.], [0.]]).repeat(len(error) // 3, 1) if jacobian is None else jacobian
    history, _ = prepare(clips, slots=slots, axis_weights=config['axis_weights'], keep_weight=config['keep_weight'])
    return select_step(torch.zeros(1), torch.tensor(error), j, current, reference, history=history, **config)


def test_anchors_only_uses_saved_references_without_historical_motion():
    from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig

    cfg = CommandOnlineConfig(history_objective_mode='anchors_only', old_reference_weight=1.)
    old = samples([1.])._replace(reference=torch.ones(1, 1, 1))
    memory = SimpleNamespace(clips=[clip(saved=old), clip()])
    theta = torch.ones(1)
    hist = prepare_history(memory, None, None, (), theta, cfg, selected=tuple(enumerate(memory.clips)))
    assert hist.runs == hist.jacobian.numel() == hist.error.numel() == hist.weights.numel() == 0
    assert len(hist.anchors) == 1
    for error in (0., -.5):
        res = select_step(theta, torch.tensor([error, 0., 0.]), torch.tensor([[1.], [0.], [0.]]),
            old, linear, history=hist, axis_weights=(1., 1., 1.), cg_iters=4, gamma=1.,
            keep_weight=1., current_limit=1., max_backtracks=0)
        assert res.diagnostics['solver'] == 'joint_gn_cg'
        assert res.step.item() == pytest.approx(-error / 3, abs=1e-6)


def test_segmented_joint_solve_includes_saved_residual_and_curvature():
    # Current-window normal equation: 4d = 1. Old R*=1 gives .25 * 2*(2d-1);
    # unit ridge adds d. Joint solution: 6d = 1.5.
    old = samples([2.])._replace(reference=torch.ones(1, 1, 1))
    res = solve(samples([1.]), clip(saved=old), error=(-1., 0., 0., .5, 0., 0.),
                axis_weights=(2., 1., 1.), keep_weight=.25, gamma=1.)
    assert res.accepted and res.step.item() == pytest.approx(.25)


def test_four_windows_fit_one_shared_step_with_mean_window_weight():
    res = solve(samples([0.]), error=(-1., 0., 0.) * 3 + (.5, 0., 0.),
                window_count=4, gamma=.25)
    # Three windows need +1; the last needs -.5. Fitting just the last would reverse the step.
    assert res.accepted and res.step.item() == pytest.approx(.5)


@pytest.mark.parametrize('segments', [1, 2])
def test_dual_solve_fits_full_weighted_residual(segments):
    batch = samples([0.])
    j = torch.tensor([[1., -2.], [.1, .3], [0., .2]]).repeat(segments, 1)
    e = torch.tensor([.8, -.2, -.6]).repeat(segments)
    w = torch.tensor([2., .3, 4.]).repeat(segments)
    res = select_step(torch.zeros(2), e, j, batch, linear, axis_weights=(2., .3, 4.),
                      cg_iters=15, gamma=.06, keep_weight=1., current_limit=1., max_backtracks=0)
    expected = torch.linalg.solve(j.T @ (w[:, None]*j) + .06*torch.eye(2), -(j.T @ (w*e)))
    assert res.accepted
    torch.testing.assert_close(res.step, expected)


def test_opposing_member_slopes_fit_mean_quadratic_not_mean_motion():
    axis = torch.tensor([1., 0., 0., 0., -2., 0.])
    j = (torch.tensor([-1., 3.])[:, None] * axis).unsqueeze(-1)
    res = solve(samples([0.]), error=(-1., 0., 0., 0., 2., 0.), jacobian=j, candidate_evaluator=lambda d: j @ d,
                window_count=2, axis_weights=(2., 3., 1.), gamma=7.)
    # The two members have mean slope 1 but mean squared slope 5. Both
    # segments together have weight (2 + 4*3)/2 = 7, so (5*7 + 7)d = 7.
    assert res.accepted and res.step.item() == pytest.approx(1/6)
    log = res.diagnostics
    mean = axis.reshape(-1, 3) / 6
    for name in ('ensemble_Jd', 'ensemble_nl_delta'):
        torch.testing.assert_close(torch.tensor(log[name + '_mean']), mean)
        torch.testing.assert_close(torch.tensor(log[name + '_std']), 2*mean.abs())
    assert log['nl_task_before'] == pytest.approx(3.5)
    assert log['nl_task_after'] == pytest.approx(3.5 * ((1 + 1/6)**2 + (1 - 3/6)**2) / 2)


@pytest.mark.parametrize('anchored', [False, True])
def test_replicated_members_keep_legacy_ridge_history_and_reference_weights(anchored):
    old = clip([[.2, 0., 0.]], saved=samples([2.]) if anchored else None,
               forecast=lambda p: torch.stack((p, 0*p, 0*p), 1))
    current = samples([0.])
    config = dict(axis_weights=(2., 1., 1.), gamma=.75, keep_weight=.5)
    legacy = solve(current, old, **config)
    j = torch.tensor([[1.], [0.], [0.]]).expand(4, -1, -1)
    replicated = solve(current, old, **config, jacobian=j, candidate_evaluator=lambda d: j @ d)
    assert legacy.accepted and replicated.accepted
    torch.testing.assert_close(replicated.step, legacy.step)
    assert replicated.diagnostics['joint_cost_after'] == pytest.approx(legacy.diagnostics['joint_cost_after'])


def test_reference_gate_precedes_paired_rollouts_and_nonlinear_spread_can_reject_linear_gain():
    j = torch.tensor([[1.], [0.], [0.]]).expand(2, -1, -1)
    curvature = torch.tensor([[40., 0., 0.], [-40., 0., 0.]])
    candidates = []

    def paired(d):
        assert not torch.is_grad_enabled()
        candidates.append(d.item())
        return j @ d + curvature * d.square()

    res = solve(samples([1.]), jacobian=j, gamma=1., current_limit=.3, max_backtracks=2,
                candidate_evaluator=paired)
    assert candidates == pytest.approx([.25, .125])  # the reference gate vetoed .5 without a rollout
    assert not res.accepted and res.step.item() == 0.
    log = res.diagnostics
    assert log['backtracks'] == 2 and log['rejection'] == 'no_task_decrease'
    assert log['ensemble_Jd_mean'][0] == pytest.approx([.125, 0., 0.])
    assert log['ensemble_nl_delta_std'][0] == pytest.approx([40 * .125**2, 0., 0.])
    assert log['nl_task_after'] == pytest.approx(.5 * ((1-.125)**2 + (40 * .125**2)**2))
    assert log['nl_task_after'] > log['nl_task_before']


def test_paired_task_improvement_must_also_cover_history_cost():
    old = clip(forecast=lambda p: torch.stack((p, 0*p, 0*p), 1))
    j = torch.tensor([[1.], [0.], [0.]]).expand(2, -1, -1)
    res = solve(samples([0.]), old, jacobian=j, candidate_evaluator=lambda d: j @ (d - 2.9*d.square()),
                gamma=1., keep_weight=1., max_backtracks=0)
    log = res.diagnostics
    assert not res.accepted and log['rejection'] == 'no_joint_decrease'
    assert log['nl_task_after'] < log['nl_task_before']
    assert log['joint_cost_after'] > log['joint_cost_before']


def test_worst_current_reference_frame_guards_step():
    # An averaged guard would allow .875: RMS across these four frames is just .4375.
    current = samples([0., 0., 0., 1.])
    res = solve(current, current_limit=.5)
    assert res.accepted and res.step.item() == pytest.approx(.4375)
    assert res.diagnostics['backtracks'] == 1
    rejected = solve(current, current_limit=.1)
    assert not rejected.accepted and rejected.step.item() == 0.
    assert rejected.diagnostics['rejection'] == 'current_reference_limit'


def test_unsampled_clips_contribute_all_planner_anchors_as_soft_cost_only():
    def unsampled(_):
        pytest.fail('queried WM for an unsampled clip')

    # The two anchored clips each get half the reference weight, regardless of frame count.
    # The last saved frame contributes (.5 / 2 / 4) * 4² = 1 to curvature, without an RMS veto.
    res = solve(samples([0.]), clip(saved=samples([0.]), forecast=unsampled), clip(),
                clip(saved=samples([0., 0., 0., 4.]), forecast=unsampled), slots=(1,),
                keep_weight=.5, gamma=1., current_limit=.1, max_backtracks=0)
    assert res.accepted and res.step.item() == pytest.approx(1/3)
    assert res.diagnostics['old_reference_rms_max'] == pytest.approx(4/3)
    assert res.diagnostics['old_reference_cost_after'] == pytest.approx(.5 / 9)


def test_current_task_must_improve_even_when_joint_fit_favors_opposite_step():
    old = samples([3.])._replace(reference=torch.tensor([[[-1.]]]))
    result = solve(samples([0.]), clip(saved=old), keep_weight=1.)
    assert not result.accepted and result.diagnostics['rejection'] == 'no_task_decrease'
    assert not solve(samples([0.]), error=(0., 1., 0.)).accepted  # equality does not suffice either


def test_functional_planner_uses_executed_absolute_future_and_leaves_policy_untouched():
    with torch.random.fork_rng():
        torch.manual_seed(41)
        policy = build_official_fada_student(dict(history_len=2, pred_horizon=1, planner_d_model=8,
            planner_nhead=2, planner_num_layers=1, planner_dim_feedforward=16, planner_use_action_history=True,
            idm_d_model=8, idm_nhead=2, idm_encoder_num_layers=1, idm_decoder_num_layers=1, idm_dim_feedforward=16))
        inject_planner_lora(policy, rank=2, alpha=2.)
        params = adapter_parameters(policy)
        layout = build_parameter_layout(params)
        theta = layout.flatten(params).requires_grad_()
        spec = get_fada_runtime_spec(policy)
        obs, action, cmd = torch.randn(1, 2, 64), torch.randn(1, 2, 29), torch.randn(1, 7)
        mask = torch.tensor([[True, True]])
        ref = invoke_fada_planner(policy, spec, obs, action, cmd, mask).detach()
        batch = PlannerSamples(obs, action, mask, cmd, ref)
        planner = FunctionalPlannerReference(policy, spec, layout)
        output = planner(theta, batch)
        torch.testing.assert_close(output, ref)
        grad, = torch.autograd.grad(output[0, 0, 0], theta)
        changed = planner(theta + .01 * grad / grad.norm(), batch)
        assert changed[0, 0, 0] > ref[0, 0, 0]
        torch.testing.assert_close(layout.flatten(params), theta, rtol=0, atol=0)
        # Exercise matrix-free GN through the actual attention-based Planner, not only a linear stub.
        j = torch.zeros(3, len(theta))
        j[0] = grad.detach() / grad.norm()
        history, _ = prepare([clip(saved=batch, executed=theta.detach())], theta.detach())
        res = select_step(theta.detach(), torch.tensor([-.01, 0., 0.]), j, batch, planner, history=history,
                          axis_weights=(1., 1., 1.), cg_iters=15, keep_weight=1., gamma=.01,
                          current_limit=1., max_backtracks=0)
        assert res.accepted and 0 < (j @ res.step)[0] <= .01
        torch.testing.assert_close(invoke_fada_planner(policy, spec, obs, action, cmd, mask), ref)


def test_transported_run_errors_and_tangents_compose_before_subtracting_and_excluding_x():
    # The first two increments form a left turn; the third starts a new right turn.
    # Earlier predicted yaw rotates a later 3 m forward increment into the lateral Jacobian.
    def forecast(p):
        v = p[0]
        return torch.stack((torch.stack((500*v, 0*v, v)), torch.stack((3+0*v, 0*v, 0*v)),
                            torch.stack((0*v, -2*v, -3*v))))

    cross = clip([[0., .25, math.pi/2], [2., 0., 2.], [0., -.4, -1.]],
                 target=[[0., 0., math.pi/6], [1., 0., .1], [0., 0., -.5]], turns=(1., 1., -1.), forecast=forecast)
    same = clip([[.6, 0., 0.]], executed=torch.ones(1), forecast=lambda p: torch.stack((5*p, 0*p, 0*p), 1))
    history, parameter = prepare([same, clip(), cross], torch.ones(1), slots=(2, 0),
                                 axis_weights=(1., 3., 5.), keep_weight=2.)
    torch.testing.assert_close(history.error, torch.tensor([(1.75 + 3*math.sin(1.))/2, (math.pi/3 + 2.9)/2,
                                                           -2.4, -3.5, .6, 0., 0.]))
    torch.testing.assert_close(history.jacobian[:, 0], torch.tensor([1.5*math.cos(1.), .5, -2., -3., 5., 0., 0.]))
    cross_log, same_log = history.sample_diagnostics(torch.ones(1))
    assert cross_log['run_fractions'] == [2., 1.]
    assert cross_log['wm_transport_y_m_yaw_rad'][0] == pytest.approx([3*math.sin(1.), 1.])
    assert cross_log['applied_Jd_y_m_yaw_rad'][0] == pytest.approx([3*math.cos(1.), 1.])
    assert same_log['wm_transport_y_m_yaw_rad'] == [[0., 0.]]
    torch.testing.assert_close(history.weights, torch.tensor([1.5, 2.5]*2 + [1., 3., 5.]))
    torch.testing.assert_close(parameter.detach(), torch.ones(1))


def test_four_window_run_has_single_window_cost_and_tangent():
    old = clip([[0., .25, 0.]] * 4, forecast=lambda p: torch.stack((0*p, p, 0*p), 1).repeat(4, 1))
    history, _ = prepare([old])
    for d in (0., .5):
        residual = history.error + history.jacobian @ torch.tensor([d])
        assert history.weights.dot(residual.square()).item() == pytest.approx((.25 + d)**2)
    log, = history.sample_diagnostics(torch.tensor([.5]))
    assert log['run_fractions'] == [4.]
    assert log['measured_error_y_m_yaw_rad'] == [[1., 0.]]
    assert log['applied_Jd_y_m_yaw_rad'] == [[2., 0.]]


def test_failed_segment_enters_solve_but_has_no_component_veto():
    # A recorded x miss grows under the candidate, but joint cost falls:
    # minimize (-1+d)^2 + (.2+d)^2 + d^2.
    old = clip([[.2, 0., 0.]], forecast=lambda p: torch.stack((p, 0*p, 0*p), 1))
    res = solve(samples([0.]), old, gamma=1., keep_weight=1.)
    assert res.accepted and res.step.item() == pytest.approx(.8 / 3)
    assert res.diagnostics['joint_cost_after'] < res.diagnostics['joint_cost_before']


def test_backtracking_uses_fixed_sampled_tangent_without_another_wm_rollout():
    calls = []

    def forecast(p):
        calls.append(float(p.detach()[0]))
        return torch.stack((0*p, p + 30*p.square(), 0*p), 1)

    result = solve(samples([1.]), clip(forecast=forecast), keep_weight=1., gamma=1.,
                   current_limit=.2, max_backtracks=1)
    assert result.accepted and result.step.item() == pytest.approx(1/6)
    assert result.diagnostics['backtracks'] == 1
    # Neither the nonlinear WM lateral error (1.0) nor a historical hard bound vetoes this step.
    assert result.diagnostics['history_cost_after'] == pytest.approx(.5*(1/6)**2)
    assert calls == [0.]


def test_reference_cost_is_reevaluated_not_just_bounded():
    def nonlinear(theta, batch):
        return 8 * theta.square() * batch.observation_history
    # At zero the nonlinear old reference has zero tangent, but its realized loss
    # exceeds the current task improvement.
    res = solve(samples([0.]), clip(saved=samples([1.])), reference=nonlinear,
                keep_weight=1., gamma=1., max_backtracks=0)
    assert not res.accepted and res.diagnostics['rejection'] == 'no_joint_decrease'


def test_recorded_on_target_motion_is_a_soft_residual_not_a_projected_constraint():
    # The old x residual is d0+d1. Fit it jointly with -1+d0 and unit ridge:
    # 3*d0+d1=1, d0+2*d1=0. The old error grows, but the joint fit improves.
    theta = torch.zeros(2)
    old = clip(executed=theta, forecast=lambda p: torch.tensor([[1., 0., 0.]]) * p.sum())
    history, _ = prepare([old], theta, keep_weight=1.)
    result = select_step(theta, torch.tensor([-1., 0., 0.]),
                         torch.tensor([[1., 0.], [0., 0.], [0., 0.]]), samples([0.]),
                         linear, history=history, axis_weights=(1., 1., 1.), cg_iters=15, gamma=1.,
                         keep_weight=1., current_limit=1., max_backtracks=0)
    assert result.accepted
    torch.testing.assert_close(result.step, torch.tensor([.4, -.2]))


def test_farthest_history_covers_distinct_commands_despite_duplicates():
    from unilab.algos.torch.sttt.world_model.trajectory_memory import TrajectoryMemory

    memory = TrajectoryMemory(SimpleNamespace(trajectory_sampling='kernel_farthest',
                              trajectory_capacity=32, wm_replay_kernel_sigma=.25))
    ys = [-3., -1., -.2, .2, 1., 3.]
    memory.clips.extend(SimpleNamespace(normalized_command=torch.tensor([0., 0., y])) for y in ys * 4)
    current = SimpleNamespace(normalized_command=torch.zeros(3))
    for query in (current, None):
        chosen = [i for i, _ in memory.sample(query, 200)]
        assert sorted(chosen) == list(range(18, 24))  # One per command, all from the latest visit.
    older, newer = memory.clips[:2]
    older.normalized_command = torch.tensor([1. + 1e-10], dtype=torch.float64)
    newer.normalized_command = torch.tensor([1.], dtype=torch.float64)
    current.normalized_command = torch.zeros_like(newer.normalized_command)
    memory.clips[:] = [older, newer]
    assert memory.sample(current, 200)[0][1] is newer


def test_history_yaw_guard_backtracks_in_window_normalized_units():
    from unilab.algos.torch.sttt.world_model.trajectory_objective import HistoryObjective, _yaw_bounds

    target = torch.tensor([[0., 0., .2]])
    fractions = torch.tensor([[4.]])
    err = torch.zeros(1, 2)
    bounds = _yaw_bounds(err, torch.zeros_like(target), target, fractions, .01)
    assert bounds[0].isinf() and bounds[1].item() == pytest.approx(.005)
    assert _yaw_bounds(err, target, target, fractions, .01)[1].isinf()
    hist = HistoryObjective(err.flatten(), torch.tensor([[0.], [1.]]), torch.zeros(2), 1, (), (), bounds)
    def candidate(n):
        return select_step(torch.zeros(1), torch.tensor([-.04, 0., 0.]), torch.tensor([[1.], [0.], [0.]]),
            samples([0.]), linear, history=hist, axis_weights=(1., 1., 1.), cg_iters=4,
            gamma=1., keep_weight=0., current_limit=1., max_backtracks=n)
    assert not candidate(0).accepted
    res = candidate(4)
    assert res.accepted and 0 < res.step.item() <= .005001


def test_forward_projection_keeps_orthogonal_yaw_improvement():
    j = torch.tensor([[1., 0.], [0., 0.], [-1., 1.]])
    res = select_step(torch.zeros(2), torch.tensor([-.02, 0., -.1]), j, samples([0.]), linear,
                      axis_weights=(0., 1., 1.), gamma=.01, cg_iters=4, keep_weight=0.,
                      current_limit=1., max_backtracks=0, forward_guard=tuple(torch.tensor([v]) for v in (.05, .03, 1.)))
    assert res.accepted and res.diagnostics['forward_stall_projected']
    torch.testing.assert_close(res.step, torch.tensor([0., .1 / (2 + .01)]))


@pytest.mark.parametrize('attempts,accepted', [(0, False), (6, True)])
def test_forward_guard_does_not_cancel_one_stalling_segment_against_another(attempts, accepted):
    j = torch.tensor([[2.], [0.], [1.], [-1.], [0.], [1.]])
    guard = tuple(torch.tensor(v) for v in ([.06, .06], [.03, .0121], [.5, .5]))
    res = solve(samples([0.]), jacobian=j, error=(-.03, 0., -.053, -.0479, 0., -.053),
                axis_weights=(0., 1., 1.), gamma=.001, max_backtracks=attempts, forward_guard=guard)
    assert res.accepted == accepted and not res.diagnostics['forward_stall_projected']
    if accepted:
        assert 0 < res.step.item() <= .0025
    else:
        assert res.diagnostics['rejection'] == 'forward_stall_guard'


@pytest.mark.parametrize('measured,target,error', [(-.02, .05, -.01), (.10, .05, .01), (.02, .05, -.01)])
def test_forward_guard_allows_partial_recovery_and_unrestricted_steps(measured, target, error):
    opts = dict(jacobian=torch.tensor([[1.], [0.], [1.]]), error=(measured-target, 0., error),
                axis_weights=(0., 1., 1.))
    ordinary = solve(samples([0.]), **opts)
    guarded = solve(samples([0.]), **opts, forward_guard=tuple(torch.tensor([v]) for v in (target, measured, 1.)))
    assert guarded.accepted and torch.equal(guarded.step, ordinary.step)


def test_directional_history_jointly_preserves_forward_and_old_yaw():
    from unilab.algos.torch.sttt.world_model.trajectory_objective import HistoryObjective

    # Preferred step points along (0,1,1). Enforcing x+y<=0 alone would reduce x;
    # combined with x>=0, the closest feasible step retains only its third axis.
    j = torch.tensor([[1., 0., 0.], [0., 0., 0.], [0., 1., 1.]])
    rows = torch.tensor([[1., 1., 0.], [2., 2., 0.]])
    hist = HistoryObjective(torch.empty(0), torch.empty((0, 3)), torch.empty(0), 0, (), (),
                            directional_yaw_rows=rows)
    res = select_step(torch.zeros(3), torch.tensor([-.02, 0., -.1]), j, samples([0.]), linear,
                      history=hist, axis_weights=(0., 1., 1.), gamma=.01, cg_iters=4, keep_weight=0.,
                      current_limit=1., max_backtracks=0, forward_guard=tuple(torch.tensor([v]) for v in (.05, .03, 1.)))
    assert res.accepted and res.diagnostics['joint_projection_active']
    torch.testing.assert_close(res.step, torch.tensor([0., 0., .1 / 2.01]))
