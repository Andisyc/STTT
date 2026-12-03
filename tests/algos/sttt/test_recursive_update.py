"""Offline checks of Planner updates against the complete weighted linear problem."""
from __future__ import annotations

import pytest
import torch

from unilab.algos.torch.sttt.world_model.recursive_update import RecursiveUpdate, build_parameter_layout


def parameters():
    # Deliberately not lexicographic or rank-square: the manifest defines J's columns.
    return {f"planner.attention.lora_{proj}_{factor}.weight": torch.tensor(data)
            for proj, scale in (("v", 2.), ("q", 1.))
            for factor, data in (("B", [[0.], [0.]]), ("A", [[scale, -scale]]))}


def new_solver(**kwargs):
    params = parameters()
    layout = build_parameter_layout(params)
    settings = dict(ridge=1.3, max_step_norm=4., sigma_sq=.7, weights=(1.5, .6, 2.3), tile_size=3)
    return RecursiveUpdate(layout, layout.flatten(params), **{**settings, **kwargs})


def batch_solution(initial, windows, solver):
    """Stack absolute-coordinate observations and prior as rows; no gain or recursive update."""
    identity = torch.eye(initial.numel(), dtype=torch.float64)
    rows = [solver.ridge ** .5 * identity]
    observations = [solver.ridge ** .5 * initial.double()]
    for j, e, executed, variance in windows:
        scale = (torch.tensor(solver.weights, dtype=torch.float64) / variance).sqrt()
        rows.append(scale[:, None] * j.double())
        observations.append(scale * (j.double() @ executed.double() - e.double()))
    a = torch.cat(rows)
    theta = torch.linalg.lstsq(a, torch.cat(observations)).solution
    p = torch.linalg.solve(a.T @ a, identity)
    return theta, p


def test_parameters_have_the_same_coordinates_after_reordering_and_copy():
    source = parameters()
    layout = build_parameter_layout(source)
    reversed_order = dict(reversed(source.items()))
    assert build_parameter_layout(reversed_order) == layout
    flat = torch.arange(layout.numel, dtype=torch.float32) + .5
    layout.copy_to_(reversed_order, flat)
    offset = 0
    for name in sorted(source):
        size = source[name].numel()
        torch.testing.assert_close(source[name], flat[offset:offset+size].reshape(source[name].shape))
        offset += size
    torch.testing.assert_close(layout.flatten(reversed_order), flat)
    reversed_order.pop(layout.names[0])
    with pytest.raises(ValueError, match="both Q and V"):
        build_parameter_layout(reversed_order)


def test_zero_error_still_constrains_later_updates_and_delayed_observations_match_batch():
    state = new_solver()
    theta0 = state.theta.clone()
    p0 = state.P.clone()
    rng = torch.Generator().manual_seed(17)
    windows = []
    for index, error in enumerate(([0., 0., 0.], [.3, -.2, .8], [1., -.3, -.2], [-.2, .6, .1])):
        j = torch.randn(3, theta0.numel(), generator=rng)
        e = torch.tensor(error)
        executed = theta0 if index == 2 else state.theta.clone()
        stats = state.update(j, e, executed)
        if index == 0:
            assert torch.equal(state.theta, theta0)
            assert not torch.allclose(state.P, p0)
        if index == 2:
            assert stats["rebased_residual_norm"] != pytest.approx(stats["residual_norm"])
        assert stats["sigma_sq"] == state.sigma_sq
        windows.append((j, e, executed, state.sigma_sq))
        theta, p = batch_solution(theta0, windows, state)
        torch.testing.assert_close(state.theta.double(), theta, rtol=4e-5, atol=2e-6)
        torch.testing.assert_close(state.P.double(), p, rtol=4e-5, atol=2e-6)
        assert torch.equal(state.P, state.P.T)
        assert state.version == index + 1


def test_norm_limit_relaxes_measurement_for_both_parameter_and_covariance():
    state = new_solver(max_step_norm=.04)
    theta0 = state.theta.clone()
    j = torch.zeros(3, theta0.numel())
    j[:, :3] = torch.diag(torch.tensor([.4, 2., 5.]))
    e = torch.tensor([6., 3., -1.])
    unconstrained, _ = batch_solution(theta0, [(j, e, theta0, state.sigma_sq)], state)
    assert torch.linalg.vector_norm(unconstrained - theta0) > state.max_step_norm
    stats = state.update(j, e, theta0)
    assert stats["sigma_sq"] > state.sigma_sq
    assert 0 < torch.linalg.vector_norm(state.theta - theta0) <= state.max_step_norm
    theta, p = batch_solution(theta0, [(j, e, theta0, stats["sigma_sq"])], state)
    torch.testing.assert_close(state.theta.double(), theta, rtol=1e-6, atol=2e-6)
    torch.testing.assert_close(state.P.double(), p, rtol=1e-6, atol=2e-6)


def test_checkpoint_roundtrip_preserves_next_delayed_update_and_owns_its_storage(tmp_path):
    original = new_solver()
    executed = original.theta.clone()
    j = torch.randn(3, executed.numel(), generator=torch.Generator().manual_seed(29))
    original.update(j, torch.ones(3), executed)
    snapshot = original.state_dict()
    path = tmp_path / "recursive.pt"
    torch.save(snapshot, path)
    restored = new_solver(tile_size=2)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.version == original.version == 1
    for solver in (original, restored):
        solver.update(j.flip([1]), torch.tensor([1., -.1, .2]), executed)
    assert restored.version == original.version == 2
    torch.testing.assert_close(restored.theta, original.theta)
    torch.testing.assert_close(restored.P, original.P)
    assert not torch.allclose(snapshot["P"], original.P)


@pytest.mark.parametrize("corruption", ["manifest", "nan", "asymmetric", "dtype", "version", "settings"])
def test_bad_checkpoint_rejected_without_mutation(corruption):
    state = new_solver()
    saved = state.state_dict()
    saved["theta"].add_(1.)
    if corruption == "manifest":
        saved["names"] = tuple(reversed(saved["names"]))
    elif corruption == "nan":
        saved["P"][0, 0] = float("nan")
    elif corruption == "asymmetric":
        saved["P"][-1, 0] = .25
    elif corruption == "dtype":
        saved["P"] = saved["P"].double()
    elif corruption == "version":
        saved["version"] = -1
    else:
        saved["weights"] = tuple(reversed(saved["weights"]))
    before = state.state_dict()
    with pytest.raises(ValueError):
        state.load_state_dict(saved)
    assert torch.equal(state.theta, before["theta"]) and torch.equal(state.P, before["P"])
    assert state.version == before["version"]


@pytest.mark.parametrize("bad_j", [float("nan"), 2. ** 15])
def test_numeric_failure_precedes_inplace_writes_even_in_last_tile(bad_j):
    state = new_solver(ridge=1., weights=(1., 1., 1.), sigma_sq=1.)
    before = state.state_dict()
    j = torch.zeros(3, state.layout.numel)
    # Finite case: variance 1 is lost vs J J.T in FP32; the last diagonal would become zero.
    j[0, -1] = bad_j
    with pytest.raises(ValueError):
        state.update(j, torch.ones(3), state.theta)
    assert torch.equal(state.theta, before["theta"]) and torch.equal(state.P, before["P"])
    assert state.version == 0
