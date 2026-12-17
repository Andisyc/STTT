import pytest
import torch

from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples
from unilab.algos.torch.sttt.world_model.lex_memory import LexMemory


TAU = torch.tensor([.01, .01, .02], dtype=torch.float64)


def windows(x, y=0., yaw=0.):
    return TAU.new_tensor([x, y, yaw]).repeat(4, 1)


def visit(memory, *, profile=1., history=0., sent=1., prior=-1., measured=None, target=None, horizon=None):
    command = TAU.new_zeros(40, 3)
    command[:, 0] = profile
    feature = command.reshape(4, 10, 3).mean(1).flatten()
    output = TAU.new_full((40, 66), sent) if horizon is None else (
        TAU.new_full((40, horizon, 66), sent) + torch.arange(horizon)[None, :, None])
    query = PlannerSamples(TAU.new_full((40, 2, 1), history), TAU.new_zeros(40, 2, 1),
                           torch.ones(40, 2, dtype=torch.bool), command, output)
    return memory.prepare(feature, query, output, torch.full_like(output, prior), measured,
                          windows(.05) if target is None else target, TAU)


def test_fixed_prior_then_first_valid_measurement_and_partial_improvement():
    mem = LexMemory(3)
    _, _, _, diag = visit(mem, prior=4.)
    assert not diag['lex_best_written']
    _, best, protected, _ = visit(mem, prior=2., measured=windows(float('nan')))
    assert (best == 4.).all() and not protected.any()
    _, best, _, diag = visit(mem, sent=11., measured=windows(.01, yaw=.2))
    assert (best == 11.).all() and diag['lex_best_written'] and not diag['lex_achieved_slots']
    _, best, _, diag = visit(mem, sent=12., measured=windows(.035, yaw=.04))
    assert (best == 12.).all() and diag['lex_best_written'] and not diag['lex_achieved_slots']
    _, best, _, diag = visit(mem, sent=13., measured=windows(.035, yaw=.04))
    assert (best == 12.).all() and not diag['lex_best_written']  # No strict improvement.


@pytest.mark.parametrize('bad_x', [.02, -.001])
def test_better_total_cannot_hide_one_worse_forward_window_or_retreat(bad_x):
    mem = LexMemory(2)
    # In the retreat case the target is zero: a positive-command tick must still veto backing up.
    target = windows(.05 if bad_x > 0 else 0.)
    visit(mem, measured=windows(.03, yaw=.5), target=target)
    better = target.clone()
    better[2, 0] = bad_x
    _, best, _, diag = visit(mem, measured=better, target=target, sent=2.)
    assert not diag['lex_best_written'] and (best == 1.).all()
    assert diag['lex_measured_retreat'] == (bad_x < 0)


def test_achieved_requires_every_window_and_failing_refresh_cannot_erase_it():
    mem = LexMemory(2)
    target = windows(.05)
    near = target.clone()
    near[:, 1:] = TAU[1:]  # Exactly at each tolerance is acceptable.
    visit(mem, measured=near, sent=7.)
    failing = target.clone()
    failing[3, 1] = .011  # Better total, but one component is no longer at goal.
    _, best, hard, diag = visit(mem, measured=failing, sent=9.)
    assert diag['lex_achieved_slots'] == 1 and not diag['lex_best_written']
    assert hard.tolist() == [False] and (best == 7.).all()
    _, _, hard, diag = visit(mem, profile=2., measured=failing)
    assert hard.tolist() == [False, True] and diag['lex_achieved_slots'] == 1


def test_revisit_with_different_histories_keeps_input_output_pairs_through_resume():
    mem = LexMemory(2)
    (source,), _, _, _ = visit(mem, history=1., measured=windows(.05), sent=6., horizon=6)
    source.observation_history.zero_()
    source.reference.zero_()  # The live execution buffers are not the archive.
    restored = LexMemory(2)
    restored.load_state_dict(mem.state_dict(), device='cpu')
    batches, best, hard, diag = visit(restored, history=3., measured=windows(.01), sent=9., prior=4., horizon=6)
    assert diag['lex_revisit_separate_history'] and hard.tolist() == [False, False]
    assert (batches[0].observation_history == 3).all() and (best[0] == 4.).all()
    assert (batches[1].observation_history == 1).all() and torch.equal(best[1], batches[1].reference)
    assert best.shape == (2, 40, 6, 66) and best[1, 20, :, 33].tolist() == list(range(6, 12))
    _, best, hard, _ = visit(restored, profile=2., horizon=6)
    assert hard.tolist() == [False, True] and best[1, 20, :, 33].tolist() == list(range(6, 12))


def test_full_achieved_pool_resists_unrelated_failing_visit():
    mem = LexMemory(1)
    visit(mem, sent=8., measured=windows(.05))
    _, _, hard, diag = visit(mem, profile=2., measured=windows(0.))
    assert not diag['lex_best_written'] and hard.tolist() == [False, True]
    _, best, hard, _ = visit(mem, profile=3.)
    assert hard.tolist() == [False, True] and (best[1] == 8.).all()
