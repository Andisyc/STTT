from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples
from unilab.algos.torch.sttt.world_model.mir_screen import select_mir_history
from unilab.algos.torch.sttt.world_model.trajectory_memory import TrajectoryMemory


def scenario(n=5):
    cfg = SimpleNamespace(trajectory_sampling='mir_planner', wm_replay_kernel_sigma=.3, trajectory_capacity=32,
                          axis_weights=(0., 1., 1.), cg_iters=2, step_ridge=.1, reference_limit=1.,
                          max_backtracks=4, planner_batch_windows=4)
    pool = TrajectoryMemory(cfg)
    assert pool.kernel is not None
    for point, sensitivity in [(0., 100.), (1., 8.), (1.01, 7.), (-1., 3.), (2., 0.)][:n]:
        u = torch.tensor([0., 0., point])
        obs = torch.full((4, 1, 1), sensitivity)
        sample = SimpleNamespace(history={'observation_history': obs, 'action_history': obs,
                                          'history_valid_mask': torch.ones(4, 1, dtype=torch.bool)},
                                 commands=u.expand(40, -1), normalized_command=u)
        pool.kernel.consider(u, sample)
    current = SimpleNamespace(normalized_command=torch.zeros(3))
    theta = torch.tensor([0.])
    obs = torch.ones(40, 1, 1)
    batch = PlannerSamples(obs, obs, torch.ones(40, 1, dtype=torch.bool), torch.zeros(40, 3), torch.zeros_like(obs))
    error = torch.tensor([0., 0., -.5]).repeat(4)
    return pool, current, 31, theta, error, torch.ones(12, 1), batch, cfg


def test_mir_picks_distinct_sensitive_commands_without_modifying_theta():
    pool, current, seed, theta, error, j, batch, cfg = scenario()
    sizes = []
    def reference(theta, batch):
        sizes.append(len(batch.command))
        return theta * batch.observation_history
    selected, scores = select_mir_history(pool, current, seed, theta, error, j, batch, reference, cfg)
    assert [slot for slot, _ in selected] == [1, 3]
    assert scores[0] > scores[1] > 0
    assert sizes.count(20) == 2  # five clips' four measured starts, one batch per parameter version
    assert torch.equal(theta, torch.zeros(1))


@pytest.mark.parametrize('n,zero_j', [(0, False), (1, False), (2, False), (5, True), (5, False)])
def test_mir_falls_back_to_seeded_coverage(n, zero_j):
    pool, current, seed, theta, error, j, batch, cfg = scenario(n)
    expected = [i for i, _ in pool.sample(current, seed)]
    # A flat historical reference tests zero sensitivity even with a nonzero virtual step.
    def reference(theta, q):
        return torch.zeros_like(q.observation_history)
    selected, scores = select_mir_history(pool, current, seed, theta, error, j * (not zero_j), batch, reference, cfg)
    assert [i for i, _ in selected] == expected and scores == []


def test_v22_changes_only_effective_planner_sampler():
    directory = Path(__file__).resolve().parents[3] / 'conf/sttt'
    with initialize_config_dir(version_base='1.3', config_dir=str(directory)):
        old, new = [list(compose(config_name=f'calibrate_gerono_v{v}').source_overrides) for v in (21, 22)]
    assert [(a, b) for a, b in zip(old, new, strict=True) if a != b] == [
        ('++path_following.learning.online.trajectory_sampling=kernel_dopt',
         '++path_following.learning.online.trajectory_sampling=mir_planner')]
