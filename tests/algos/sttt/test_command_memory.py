import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from unilab.algos.torch.sttt.path_following.collection import CommandStart, CommandWindow
from unilab.algos.torch.sttt.path_following.planner_samples import window_samples
from unilab.algos.torch.sttt.world_model.trajectory_memory import TrajectoryClip, TrajectoryMemory, segment_tolerances


def test_decision_queries_pair_each_real_observation_with_preceding_source_action():
    start = SimpleNamespace(observation_history=torch.tensor([[[-1.], [10.]]]),
                            action_history=torch.tensor([[[0.], [7.]]]),
                            history_valid_mask=torch.tensor([[False, True]]))
    commands = torch.arange(21.).reshape(3, 7)
    refs = torch.arange(12.).view(3, 2, 2) + 80.
    window = SimpleNamespace(start=start, sequence=dict(observations=torch.tensor([[10.], [11.], [12.], [99.]]),
        source_actions=torch.tensor([[8.], [9.], [100.]]), actions=torch.full((3, 1), -3.), commands=commands),
        references=refs)
    samples = window_samples(window)
    torch.testing.assert_close(samples.observation_history[..., 0], torch.tensor([[-1., 10.], [10., 11.], [11., 12.]]))
    torch.testing.assert_close(samples.action_history[..., 0], torch.tensor([[0., 7.], [7., 8.], [8., 9.]]))
    assert samples.history_valid_mask.tolist() == [[False, True], [True, True], [True, True]]
    torch.testing.assert_close(samples.command, commands)
    torch.testing.assert_close(samples.reference, refs)


def settings(capacity=2, count=2):
    return SimpleNamespace(trajectory_capacity=capacity, planner_batch_windows=count,
                           tracking_tolerances=(.1, .2, .4), velocity_scales=(2., 4., .5))


def windows(cfg, *, first=0, speed=0., legacy=False, split=False, steps=2):
    """Distinct real histories, phases and references on every source tick."""
    result = []
    width, theta = (66 if legacy else 4), torch.tensor([.5])
    for k in range(cfg.planner_batch_windows):
        i = first + k
        observations = torch.arange((steps + 1) * width, dtype=torch.float64).reshape(steps + 1, width) + 1000 * i
        source = torch.linspace(i + .2, i + .7, steps, dtype=torch.float64)[:, None]
        command = observations.new_full((steps, 3 if legacy else 7), speed)
        if not legacy:
            command[:, 3:] = observations[:-1, :4]
        start = CommandStart(torch.stack((observations[0] - 1, observations[0]))[None],
            source.new_full((1, 2, 1), -i - .5), torch.ones(1, 2, dtype=torch.bool), command[:1],
            source.new_zeros(1, 2, 3), torch.zeros(1, 2, 1, dtype=torch.bool), source.new_zeros(1, 2, 1),
            source.new_tensor([2., -4., .25]))
        times = torch.arange(steps + 1, dtype=torch.int64) + (steps + 2) * i
        times[-1] += 2
        segments = ((0, 1), (1, steps)) if split and k == 0 else ((0, steps),)
        motion = source.new_zeros(len(segments), 3)
        poses = [SimpleNamespace(tracking_epoch=7, timestamp_ns=int(t)) for t in times[[0, -1]]]
        seq = dict(observations=observations, commands=command, source_actions=source, timestamps_ns=times)
        result.append(CommandWindow(3, i, start, seq, motion.sum(0), motion.sum(0), 1, theta, *poses,
                                    segments, motion, motion.clone(), observations[:-1, None] + 20))
    return result


def test_clip_keeps_ordered_three_axis_coverage_and_only_real_successful_references():
    cfg = settings(count=4)
    group = windows(cfg, split=True)
    for k, w in enumerate(group):
        w.sequence['commands'][:, :3] = torch.tensor([[2*k-2, 4*k, .5*k], [2*k+2, 4*k, .5*k]])
    w = group[0]
    w.segment_measured[0, 1] = .07  # One tick, but only 1/4 of the real duration: the 5 cm y limit fails.
    w.segment_measured[1, 2], w.segment_targets[1, 2] = .21, .25
    clip = TrajectoryClip.from_windows(group, 19, cfg)
    assert clip.identity == (3, 0)
    assert clip.segments == ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8))
    expected = torch.tensor([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [1, -1, .5]], dtype=torch.float64)
    torch.testing.assert_close(clip.descriptor.view(-1, 3), expected)
    torch.testing.assert_close(clip.tolerances[:2], clip.measured.new_tensor([[.025, .05, .1], [.075, .15, .3]]))
    torch.testing.assert_close(segment_tolerances(w, cfg, clip.measured), clip.tolerances[:2])
    # The failed one-tick interval must not leak into the anchors after the reversal.
    assert clip.anchor_ticks == tuple(range(1, 8))
    real = clip.anchors()
    torch.testing.assert_close(real.reference, torch.cat([x.references for x in group])[1:])
    torch.testing.assert_close(real.command, torch.cat([x.sequence['commands'] for x in group])[1:])
    assert real.action_history[0, -1, 0] == w.sequence['source_actions'][0, 0]
    assert real.observation_history[0, -1, 0] == w.sequence['observations'][1, 0]


def test_clip_rejects_disjoint_episodes_actor_changes_and_missing_start_velocity():
    cfg = settings()
    a, b = windows(cfg)
    assert TrajectoryClip.from_windows([replace(a, start=replace(a.start, velocity=None)), b], 0, cfg) is None
    for discontinuous in (replace(b, actor_version=2), replace(b, sequence_id=4), replace(b, window_id=2),
                          replace(b, start_pose=a.start_pose), replace(b, theta_exec=a.theta_exec + 1)):
        with pytest.raises(ValueError, match='contiguous'):
            TrajectoryClip.from_windows([a, discontinuous], 0, cfg)
    with pytest.raises(ValueError, match='complete group'):
        TrajectoryClip.from_windows([a], 0, cfg)


def test_prediction_reuses_the_source_clock_seed_and_each_subwindow_heading():
    cfg = settings()
    group = windows(cfg, legacy=True)
    clip = TrajectoryClip.from_windows(group, 23, cfg)
    q = math.pi / 2
    motion = torch.tensor([[1, 0, q], [1, 0, 0], [1, 0, 3*q], [0, 1, 0]], dtype=torch.float64, requires_grad=True)
    draws = []

    def run(*, generator, commands, source_phases, observation_history, **history):
        draws.append(torch.rand(3, generator=generator))
        torch.testing.assert_close(commands[0], torch.cat([w.sequence['commands'] for w in group]))
        torch.testing.assert_close(source_phases[0], torch.cat([w.sequence['observations'][:-1, 64:66] for w in group]))
        torch.testing.assert_close(observation_history, group[0].start.observation_history)
        torch.testing.assert_close(history['action_history'], group[0].start.action_history)
        return SimpleNamespace(body_delta=motion[None])

    rollout = SimpleNamespace(spec=SimpleNamespace(family='legacy'), device='cpu', run_command_window=run)
    for _ in range(2):
        out = clip.predict_segments(rollout)
        torch.testing.assert_close(out, motion.new_tensor([[1, 1, q], [2, 0, -q]]))
    torch.testing.assert_close(draws[0], torch.rand(3, generator=torch.Generator().manual_seed(23)))
    torch.testing.assert_close(draws[1], draws[0])
    grad, = torch.autograd.grad(out[1, 0], motion)
    torch.testing.assert_close(grad[3, 1], grad.new_tensor(1.))


def test_composition_resets_heading_at_reversal_after_zero_without_wrapping_a_full_turn():
    cfg = settings(count=4)
    group = windows(cfg, speed=0.)
    for w, turn in zip(group, (1., 1., 0., -1.), strict=True):
        w.sequence['commands'][:, 2] = turn
    clip = TrajectoryClip.from_windows(group, 0, cfg)
    q = math.pi / 2
    motion = torch.tensor([[1., 0., q], [1., 0., q], [1., 0., q], [1., 0., -q]], requires_grad=True)
    result = clip.aggregate_segments(motion)
    torch.testing.assert_close(result, motion.new_tensor([[0., 1., 3*q], [1., 0., -q]]))
    torch.testing.assert_close(clip.run_fractions, clip.measured.new_tensor([3., 1.]))
    grad, = torch.autograd.grad(result[0, 1], motion)
    torch.testing.assert_close(grad[1, 0], grad.new_tensor(1.))


def test_forty_tick_admission_checks_composed_turn_and_lateral_and_each_subwindow():
    cfg = settings(count=4)
    group = windows(cfg, steps=10)
    for w in group:
        w.sequence['commands'][:, 0] = 1.
        w.segment_targets[:, 0] = w.segment_measured[:, 0] = 1.
        w.segment_measured[:, 2] = .2
    # Every local XYZ is within tolerance; four local headings nevertheless drift sideways.
    drifting = TrajectoryClip.from_windows(group, 41, cfg)
    pool = TrajectoryMemory(cfg)
    assert pool.consider(drifting) and drifting.anchors() is None
    # Cancelling local over/under-turn errors cannot justify copying either bad reference.
    for w, turn in zip(group, (.6, -.6, 0., 0.), strict=True):
        w.segment_measured[:, 2] = turn
    clip = TrajectoryClip.from_windows(group, 41, cfg)
    assert clip.anchor_ticks == (20, 24, 29, 30, 34, 39)
    torch.testing.assert_close(clip.anchors().reference, torch.cat([w.references for w in group])[[20, 24, 29, 30, 34, 39]])
    # The right-turn half is independently eligible even when the left-turn half missed its goal.
    for i, w in enumerate(group):
        turn = 1. if i < 2 else -1.
        w.sequence['commands'][:, 2] = w.segment_targets[:, 2] = turn
        w.segment_measured[:, 2] = turn if i >= 2 else 0.
    assert TrajectoryClip.from_windows(group, 41, cfg).anchor_ticks == clip.anchor_ticks


@pytest.mark.parametrize('goal,actual,allowed', [
    ((1., 0.), (.85, 0.), True), ((1., 0.), (.45, 0.), False), ((1., 0.), (-.1, 0.), False),
    ((-.05, 0.), (.01, 0.), False), ((-1., 0.), (-.85, 0.), True),
    ((0., 1.), (0., .9), True), ((0., 1.), (.3, 1.), False),
    ((.05, 0.), (0., 0.), False), ((0., 0.), (.01, .01), True), ((0., 0.), (.11, 0.), False),
])
def test_reference_admission_requires_directional_progress_not_positive_world_x(goal, actual, allowed):
    cfg = settings(count=1)
    group = windows(cfg, steps=10)
    w = group[0]
    w.sequence['commands'][:, :2] = w.segment_targets[:, :2] = w.segment_targets.new_tensor(goal)
    w.segment_measured[:, :2] = w.segment_measured.new_tensor(actual)
    clip = TrajectoryClip.from_windows(group, 42, cfg)
    assert clip.anchor_ticks == ((0, 4, 9) if allowed else ())


def test_replay_draws_uniform_first_and_varied_distant_seconds_with_stable_slot_ids():
    cfg = settings(capacity=8)
    mem = TrajectoryMemory(cfg)
    speeds = [0., .11, .9, 2.3, 5.7, 10.]
    current = TrajectoryClip.from_windows(windows(cfg, speed=9.99), 12, cfg)
    assert mem.sample(current, 9) == ()
    for i, speed in enumerate(speeds):
        mem.consider(TrajectoryClip.from_windows(windows(cfg, first=2*i, speed=speed), i, cfg))
        if i == 0:
            assert mem.sample(None, 9) == ((0, mem.clips[0]),)
            assert mem.sample(mem.clips[0], 9) == ()
    resumed = TrajectoryMemory(cfg)
    resumed.restore(mem.state_dict(), current.theta)
    for context in (None, current):
        pairs = set()
        for seed in range(64):
            (i, first), (j, second) = mem.sample(context, seed)
            assert i != j and first is mem.clips[i] and second is mem.clips[j]
            assert tuple(k for k, _ in resumed.sample(context, seed)) == (i, j)
            eligible = [k for k in range(len(speeds)) if k != i]
            def distance(k):
                d = abs(speeds[k] - speeds[i])
                return d if context is None else min(d, abs(speeds[k] - 9.99))
            assert j in sorted(eligible, key=distance, reverse=True)[:3]
            pairs.add((i, j))
        assert {i for i, _ in pairs} == set(range(len(speeds)))
        assert len(pairs) > len(speeds)  # Not always the single farthest neighbor for a given first.


def test_full_pool_compares_old_old_as_well_as_new_and_refreshes_without_losing_success():
    cfg = settings()
    mem = TrajectoryMemory(cfg)

    def make(first, speed, failed_axes=()):
        group = windows(cfg, first=first, speed=speed)
        for w in group:
            for axis in failed_axes:
                w.segment_measured[:, axis] = 1.
        return TrajectoryClip.from_windows(group, first, cfg)

    a, b, novel = make(0, 0.), make(2, .01), make(4, 4.)
    for clip in (a, b, novel):
        assert mem.consider(clip)
    assert mem.clips == [b, novel]  # The near-duplicate old pair was closest; the newer survived.
    assert not mem.consider(make(6, .011, (2,)))
    refreshed = make(8, .009)
    assert mem.consider(refreshed)
    assert mem.clips == [novel, refreshed]
    # Same rule for partially learned trajectories: the sole x/y success beats x success alone.
    partial = TrajectoryMemory(settings(capacity=1))
    assert partial.consider(make(10, 0., (2,)))
    assert not partial.consider(make(12, 0., (1, 2)))
    assert partial.consider(make(14, 0., (2,)))
    assert partial.clips[0].identity == (3, 14) and partial.clips[0].anchors() is None


def test_pool_checkpoint_validates_before_replacing_evidence_and_restores_eviction_order(tmp_path):
    cfg = settings()
    mem = TrajectoryMemory(cfg)
    for first in (0, 2):
        mem.consider(TrajectoryClip.from_windows(windows(cfg, first=first, legacy=True, split=True), first + 7, cfg))
    path = tmp_path / 'clips.pt'
    torch.save(mem.state_dict(), path)
    saved = torch.load(path, weights_only=True)
    resumed = TrajectoryMemory(cfg)
    resumed.restore(saved, mem.clips[0].theta, dtype=torch.float64)
    for a, b in zip(mem.clips, resumed.clips, strict=True):
        assert a.identity == b.identity and a.seed == b.seed and a.segments == b.segments
        for name in ('source_phases', 'theta', 'target', 'tolerances', 'measured', 'descriptor'):
            torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=0, rtol=0)
        for x, y in zip(a.anchors(), b.anchors(), strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    before = list(resumed.clips)
    row = saved['clips'][1]
    with pytest.raises(ValueError, match='incompatible'):
        resumed.restore({k: v for k, v in saved.items() if k != 'memory_version'}, before[0].theta)
    for field, value in [('segments', ((0, 1), (2, 4))), ('seed', -1), ('velocity', row['velocity'][:2]),
                         ('fractions', row['fractions'] * 2), ('source_phases', None),
                         ('samples', {**row['samples'], 'command': row['samples']['command'] + 1}),
                         ('anchor_ticks', tuple(reversed(row['anchor_ticks']))),
                         ('measured', torch.full_like(row['measured'], torch.nan))]:
        with pytest.raises(ValueError):
            resumed.restore({**saved, 'clips': [saved['clips'][0], {**row, field: value}]}, before[0].theta)
        assert resumed.clips == before
    row['samples']['reference'].fill_(torch.nan)
    assert resumed.clips[1].anchors().reference.isfinite().all()  # No mutable checkpoint aliases.
    new = TrajectoryClip.from_windows(windows(cfg, first=4, speed=5., legacy=True), 99, cfg)
    for m in (mem, resumed):
        assert m.consider(new)
        assert [c.identity for c in m.clips] == [(3, 2), (3, 4)]
