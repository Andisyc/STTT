import random

import torch

from unilab.algos.torch.sttt.world_model.kernel_coverage_pool import KernelCoveragePool


def test_command_coverage_survives_repetition_and_balances_draws():
    pool = KernelCoveragePool(64, .25)
    rng = random.Random(7)
    left, right, mid = [torch.tensor([.3, 0., wz]) for wz in (1., -1., .3)]
    assert pool.sample_mixed(left, rng) == []
    for i, cmd in enumerate([left] * 100 + [right] * 5 + [mid] * 5):
        pool.consider(cmd, i)
        if i == 0:
            assert pool.sample_mixed(left, rng) == [0]
    kept = set(pool.state_dict()['samples'])
    assert len(kept) == 64 and set(range(100, 110)) <= kept and 0 not in kept
    draws = [pool.sample_mixed(right, rng) for _ in range(500)]
    assert all(a != b and a not in range(100, 105) for a, b in draws)
    assert {a for a, _ in draws} == kept - set(range(100, 105))
    assert {b for _, b in draws} == kept
