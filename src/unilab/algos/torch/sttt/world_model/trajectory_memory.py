"""One coverage pool of measured, contiguous executions of a single Planner version."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from random import Random

import torch

from ..geometry import wrap_to_pi
from ..path_following.collection import CommandWindow
from ..path_following.planner_samples import PlannerSamples, window_samples
from .kernel_coverage_pool import KernelCoveragePool
from .motion import motion_prefix, window_motion


_HISTORY = ('observation_history', 'action_history', 'history_valid_mask', 'ego_motion', 'ego_valid', 'ego_age_s')


def _short_transport(cfg):
    return getattr(cfg, 'history_objective_mode', None) == 'short_transport'


def _commands_and_clock(windows):
    like = windows[0].start.observation_history
    commands = torch.cat([torch.as_tensor(w.sequence['commands'], device=like.device, dtype=like.dtype)
                          for w in windows])
    phases = None
    if like.shape[-1] == 66 and commands.shape[1] == 3:
        # Each exact start query can have higher precision than the stored sequence.
        phases = torch.cat([piece for w in windows for piece in
                            (w.start.observation_history[0, -1:, 64:66],
                             torch.as_tensor(w.sequence['observations'][1:-1, 64:66],
                                             device=like.device, dtype=like.dtype))])
    return commands, phases


def _predict_segments(rollout, history, commands, phases, bounds, seed):
    motion = rollout.run_command_window(**history, commands=commands[None],
        source_phases=None if phases is None else phases[None],
        generator=torch.Generator(device=rollout.device).manual_seed(seed)).body_delta
    start, end = bounds
    return window_motion(motion, start[None], end[None])[0]


def current_motion_predictor(windows, seed, clip):
    """A missing measured start velocity precludes archiving, not evaluating the current step."""
    if clip is not None and not _short_transport(clip._cfg):
        return clip.predict_segments
    first = windows[0].start
    history = {k: getattr(first, k).detach() for k in _HISTORY}
    commands, phases = _commands_and_clock(windows)
    width = len(windows[0].sequence['commands'])
    bounds = torch.tensor([(i * width + a, i * width + b) for i, w in enumerate(windows)
                           for a, b in w.segments], device=commands.device, dtype=torch.long).T.contiguous()
    return lambda rollout: _predict_segments(rollout, history, commands, phases, bounds, seed)


def _fractions(window, like):
    times = window.sequence['timestamps_ns']
    duration = int(times[-1]) - int(times[0])
    return like.new_tensor([(int(times[b]) - int(times[a])) / duration for a, b in window.segments])


def segment_tolerances(window, cfg, like):
    """Tracking limits are specified per complete physical window, not per reversal."""
    return _fractions(window, like)[:, None] * like.new_tensor(cfg.tracking_tolerances)


def _achieved(measured, target, tolerances):
    error = measured - target
    error[:, 2] = wrap_to_pi(error[:, 2])
    return error.abs() <= tolerances


def _reference_ok(measured, target, limits):
    """Score motion in its start heading, including progress along the target translation."""
    xy = target[:, :2]
    length = torch.linalg.vector_norm(xy, dim=1)
    direction = xy / torch.where(length > 0, length, 1.)[:, None]
    normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
    progress = (measured[:, :2] * direction).sum(1)
    # Up to 20% underspeed is mild; an absolute tolerance alone could admit a stop or reversal.
    # In the opposite direction of error, keep the usual physical tolerance (no fast overshoot).
    moving_ok = ((progress >= .8 * length)
                 & (progress <= length + (limits[:, :2] * direction.abs()).sum(1))
                 & ((measured[:, :2] * normal).sum(1).abs() <= (limits[:, :2] * normal.abs()).sum(1)))
    still_ok = (measured[:, :2].abs() <= limits[:, :2]).all(1)
    return (torch.where(length > 0, moving_ok, still_ok)
            & ((measured[:, 1] - target[:, 1]).abs() <= limits[:, 1])
            & ((measured[:, 2] - target[:, 2]).abs() <= limits[:, 2]))


def _partition(segments, steps, window_count):
    """Every original window is covered once, even if it contains a measured reversal."""
    if steps < window_count or steps % window_count or not isinstance(segments, tuple):
        raise ValueError('invalid trajectory window partition')
    width, previous = steps // window_count, 0
    for interval in segments:
        if not isinstance(interval, tuple) or len(interval) != 2 or any(type(i) is not int for i in interval):
            raise ValueError('invalid trajectory segment indices')
        a, b = interval
        if a != previous or not a < b <= steps or a // width != (b - 1) // width or (a % width and b % width):
            raise ValueError('trajectory segments must partition the original windows')
        previous = b
    if previous != steps:
        raise ValueError('incomplete trajectory partition')


@dataclass(frozen=True, eq=False)
class TrajectoryClip:
    identity: tuple[int, int]  # Source sequence and first window; not a unique key across resumes.
    version: int
    seed: int
    theta: torch.Tensor
    history: dict[str, torch.Tensor]
    commands: torch.Tensor
    source_phases: torch.Tensor | None
    velocity: torch.Tensor
    segments: tuple[tuple[int, int], ...]
    fractions: torch.Tensor       # Measured duration / original window duration, per segment.
    measured: torch.Tensor
    target: torch.Tensor
    _samples: PlannerSamples | None
    _cfg: object
    guard_jacobian: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def from_windows(cls, windows: list[CommandWindow], seed, cfg):
        if len(windows) != cfg.planner_batch_windows or not windows:
            raise ValueError('trajectory requires one complete group of windows')
        first = windows[0]
        if first.start.velocity is None:
            return None  # No observed starting velocity; never substitute the commanded speed or zero.
        width = len(first.sequence['commands'])
        short = _short_transport(cfg)
        if short and width > 10:
            raise ValueError('short transport requires windows of at most ten ticks')
        previous = None
        segments, fractions, measured, targets = [], [], [], []
        like = first.start.observation_history
        velocity = first.start.velocity
        if velocity.shape != (3,) or not bool(velocity.isfinite().all()):
            raise ValueError('trajectory requires a finite observed three-axis starting velocity')
        for k, w in enumerate(windows):
            if (len(w.sequence['commands']) != width or w.sequence_id != first.sequence_id
                    or w.actor_version != first.actor_version or w.window_id != first.window_id + k
                    or w.start_pose.tracking_epoch != w.end_pose.tracking_epoch
                    or (previous is not None and (previous.timestamp_ns != w.start_pose.timestamp_ns
                        or previous.tracking_epoch != w.start_pose.tracking_epoch))
                    or (w.theta_exec is not first.theta_exec and not torch.equal(w.theta_exec, first.theta_exec))):
                raise ValueError('trajectory requires contiguous same-actor windows in one tracking epoch')
            previous = w.end_pose
            _partition(w.segments, width, 1)
            segments.extend((k * width + a, k * width + b) for a, b in w.segments)
            real, goal = (torch.as_tensor(x, device=like.device, dtype=like.dtype)
                          for x in (w.segment_measured, w.segment_targets))
            dt = _fractions(w, like)
            measured.append(real)
            targets.append(goal)
            fractions.append(dt)
        commands, phases = _commands_and_clock(windows)
        clip = cls((first.sequence_id, first.window_id), first.actor_version, seed, first.theta_exec.detach(),
                   {k: (torch.cat([getattr(w.start, k).detach() for w in windows]) if short
                        else getattr(first.start, k).detach()) for k in _HISTORY}, commands,
                   phases, velocity.detach(), tuple(segments), torch.cat(fractions),
                   torch.cat(measured), torch.cat(targets), None, cfg)
        if short:
            return clip
        anchors = []
        for k, ticks in groupby(clip.anchor_ticks, key=lambda t: t // width):
            samples = window_samples(windows[k])
            anchors.extend(samples.row(t % width) for t in ticks)
        if anchors:
            # Finish construction before publication. Keep the already-computed run partition
            # so evaluating the clip inside autodiff never branches on transformed tensors.
            object.__setattr__(clip, '_samples', PlannerSamples.cat(anchors))
        return clip

    @cached_property
    def descriptor(self):
        means = self.commands[:, :3].reshape(self._cfg.planner_batch_windows, -1, 3).mean(1)
        return (torch.cat((means, self.velocity[None])) / means.new_tensor(self._cfg.velocity_scales)).flatten()

    @cached_property
    def normalized_command(self):
        mean = self.commands[:, :3].mean(0)
        return mean / mean.new_tensor(self._cfg.velocity_scales)

    @cached_property
    def d_optimal_features(self):
        u = self.normalized_command
        return torch.cat((u.new_ones(1), u, u[-1:].square()))

    @cached_property
    def tolerances(self):
        return self.fractions[:, None] * self.measured.new_tensor(self._cfg.tracking_tolerances)

    @cached_property
    def _bounds(self):
        return torch.tensor(self.segments, dtype=torch.long, device=self.commands.device).T.contiguous()

    @cached_property
    def _runs(self):
        """Ranges of segment indices without a reversal on any physical command axis."""
        # The collector already splits each window at sign changes. Across windows carry the
        # last nonzero sign on each axis, so a zero command does not hide a later reversal.
        signs = torch.stack([self.commands[a:b, :3].sum(0) for a, b in self.segments]).sign().tolist()
        width = len(self.commands) // self._cfg.planner_batch_windows
        cuts, previous = [0], (0., 0., 0.)
        for i, ((a, _), sign) in enumerate(zip(self.segments, signs, strict=True)):
            if a % width or any(p * s < 0 for p, s in zip(previous, sign)):
                cuts.append(i)
                previous = (0., 0., 0.)
            previous = tuple(s or p for p, s in zip(previous, sign))
        return tuple(zip(cuts, [*cuts[1:], len(signs)]))

    @cached_property
    def run_fractions(self):
        return torch.stack([self.fractions[a:b].sum() for a, b in self._runs])

    def aggregate_segments(self, motion):
        """Compose local XY in each run's initial heading and accumulate yaw without wrapping."""
        return torch.stack([motion[a] if b == a + 1 else motion_prefix(motion[a:b])[-1]
                            for a, b in self._runs])

    @cached_property
    def anchor_ticks(self):
        if _short_transport(self._cfg):
            return ()
        local_ok = _reference_ok(self.measured, self.target, self.tolerances).tolist()
        run_ok = _reference_ok(self.aggregate_segments(self.measured), self.aggregate_segments(self.target),
                               self.run_fractions[:, None] * self.measured.new_tensor(self._cfg.tracking_tolerances))
        ticks = []
        for (first, stop), good in zip(self._runs, run_ok.tolist(), strict=True):
            if good:
                for i in range(first, stop):
                    if local_ok[i]:
                        a, b = self.segments[i]
                        ticks.extend(range(a, b) if b - a < 3 else (a, (a + b - 1) // 2, b - 1))
        return tuple(ticks)

    @cached_property
    def quality(self):
        # Successful component-ticks, not the raw number of segments (reversals would be favoured).
        hits = _achieved(self.measured, self.target, self.tolerances).sum(1)
        return int((hits * (self._bounds[1] - self._bounds[0])).sum()) / len(self.commands)

    @cached_property
    def _short_bounds(self):
        width = len(self.commands) // self._cfg.planner_batch_windows
        return tuple(self._bounds[:, [j for j, (a, _) in enumerate(self.segments) if a // width == i]] - i * width
                     for i in range(self._cfg.planner_batch_windows))

    def predict_segments(self, rollout):
        """Return local segment motions; paired predictions reuse the same seed for each start."""
        if _short_transport(self._cfg):
            width = len(self.commands) // self._cfg.planner_batch_windows
            values = []
            for i, bounds in enumerate(self._short_bounds):
                sl = slice(i * width, (i + 1) * width)
                history = {k: v[i:i + 1] for k, v in self.history.items()}
                phases = None if self.source_phases is None else self.source_phases[sl]
                values.append(_predict_segments(rollout, history, self.commands[sl], phases, bounds, self.seed + i))
            return torch.cat(values)
        return _predict_segments(rollout, self.history, self.commands, self.source_phases, self._bounds, self.seed)

    def anchors(self):
        return self._samples

    def _state(self):
        state = {k: getattr(self, k) for k in ('identity', 'version', 'seed', 'segments', 'anchor_ticks')}
        state.update({k: getattr(self, k).cpu() for k in ('theta', 'commands', 'velocity', 'fractions', 'measured', 'target')})
        state.update(history={k: x.cpu() for k, x in self.history.items()},
                     source_phases=None if self.source_phases is None else self.source_phases.cpu(),
                     samples=None if self._samples is None else {k: x.cpu() for k, x in self._samples._asdict().items()})
        if self.guard_jacobian is not None:
            state['guard_jacobian'] = self.guard_jacobian.cpu()
        return state


class TrajectoryMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.clips: list[TrajectoryClip] = []  # Oldest first, including after restore.
        self.kernel = None
        if cfg.trajectory_sampling in ('kernel_dopt', 'mir_planner', 'kernel_farthest'):
            self.kernel = KernelCoveragePool(cfg.trajectory_capacity, cfg.wm_replay_kernel_sigma)
            self.clips = self.kernel.samples

    def refresh_slot(self, clip):
        """Match ordered command profiles; measured entry velocity belongs to the visit, not its key."""
        if not self.clips or not _short_transport(self.cfg):
            return None
        shapes = torch.stack([c.descriptor.view(-1, 3)[:-1] for c in self.clips])
        query = clip.descriptor.view(-1, 3)[:-1]
        distance = (shapes - query).norm(dim=-1).amax(dim=-1)
        # Opposite ramps represent different visits; ignore jitter in nearly constant commands.
        a, b = shapes.diff(dim=1), query.diff(dim=0)
        opposed = ((a * b < 0) & (a.abs() > 1e-3) & (b.abs() > 1e-3)).any(dim=(1, 2))
        distance.masked_fill_(opposed, torch.inf)
        i = int(distance.argmin())
        return i if distance[i] <= 0.02 else None  # Near-duplicate visit, not kernel coverage width.

    def consider(self, clip: TrajectoryClip) -> bool:
        if self.kernel is not None:
            slot = self.refresh_slot(clip)
            if slot is not None:
                self.kernel.refresh(slot, clip.normalized_command, clip)
                return True
            return self.kernel.consider(clip.normalized_command, clip)
        if len(self.clips) == self.cfg.trajectory_capacity:
            pool = [*self.clips, clip]
            features = torch.stack([c.descriptor for c in pool])
            # Squared Euclidean distance, strict upper triangle, row-major ties (oldest pair first).
            left, right = torch.triu_indices(len(pool), len(pool), 1, device=features.device)
            idx = (features[left] - features[right]).square().sum(1).argmin()
            i, j = int(left[idx]), int(right[idx])
            evict = j if pool[i].quality > pool[j].quality else i
            if evict == len(self.clips):
                return False
            self.clips.pop(evict)
        self.clips.append(clip)
        return True

    def _select_d_optimal(self, current, slots):
        if not slots:
            return ()
        phi = current.d_optimal_features
        matrix = torch.eye(phi.numel(), device=phi.device, dtype=phi.dtype) * self.cfg.d_optimal_epsilon
        matrix.add_(torch.outer(phi, phi))
        features = torch.stack([self.clips[i].d_optimal_features for i in slots])
        selected = []
        for _ in range(min(2, len(slots))):
            scores = (torch.linalg.solve(matrix, features.T).T * features).sum(1)
            if selected:
                scores[selected] = -torch.inf
            index = int(scores.argmax())
            if scores[index] < self.cfg.d_optimal_tau:
                break
            selected.append(index)
            if len(selected) < min(2, len(slots)):
                matrix.add_(torch.outer(features[index], features[index]))
        return tuple((slots[i], self.clips[slots[i]]) for i in selected)

    def sample(self, current_clip, seed):
        """Select physical replay clips without replacing coverage-pool entries."""
        slots = [i for i, c in enumerate(self.clips) if c is not current_clip]
        if self.cfg.trajectory_sampling == 'kernel_farthest' and slots:
            slots.reverse()  # First tied maximum is the most recently admitted visit.
            points = torch.stack([self.clips[i].normalized_command for i in slots])
            center = points[0] if current_clip is None else current_clip.normalized_command
            distance = (points - center).square().sum(1)
            chosen = []
            for k in range(min(6, len(slots))):
                i = 0 if k == 0 and current_clip is None else int(
                    (distance >= distance.max() - 1e-9).to(torch.uint8).argmax())
                chosen.append(slots[i])
                distance = distance.minimum((points - points[i]).square().sum(1))
                distance[i] = -torch.inf
            return tuple((i, self.clips[i]) for i in chosen)
        if self.kernel is not None:
            u = None if current_clip is None else current_clip.normalized_command
            return tuple((i, self.clips[i]) for i in self.kernel.sample_slots(u, Random(seed), slots))
        if self.cfg.trajectory_sampling == 'd_optimal' and current_clip is not None:
            return self._select_d_optimal(current_clip, slots)
        if len(slots) < 2:
            return tuple((i, self.clips[i]) for i in slots)
        rng = Random(seed)
        first = slots.pop(rng.randrange(len(slots)))
        if len(slots) == 1:
            second = slots[0]
        else:
            features = torch.stack([self.clips[i].descriptor for i in slots])
            distance = (features - self.clips[first].descriptor).square().sum(1)
            if current_clip is not None:
                distance = distance.minimum((features - current_clip.descriptor).square().sum(1))
            rank = distance.argsort(descending=True, stable=True)
            second = slots[int(rank[rng.randrange((len(slots) + 1) // 2)])]
        return ((first, self.clips[first]), (second, self.clips[second]))

    def _contract(self):
        return {'memory_version': 3 if _short_transport(self.cfg) else 2,
                'capacity': self.cfg.trajectory_capacity, 'window_count': self.cfg.planner_batch_windows,
                'velocity_scales': tuple(self.cfg.velocity_scales), 'tracking_tolerances': tuple(self.cfg.tracking_tolerances)}

    def state_dict(self):
        return {**self._contract(), 'clips': [clip._state() for clip in self.clips]}

    def restore(self, state, theta, *, sample_shapes=None, dtype=None):
        contract = self._contract()
        if (not isinstance(state, dict) or state.keys() != contract.keys() | {'clips'}
                or any(type(state[k]) is not type(v) or state[k] != v for k, v in contract.items())
                or not isinstance(state['clips'], list) or len(state['clips']) > contract['capacity']):
            raise ValueError('incompatible trajectory memory checkpoint')
        restored = []
        for row in state['clips']:
            clip = self._restore_clip(row, theta, sample_shapes, dtype)
            if restored:
                prev = restored[0]
                if (clip.commands.shape != prev.commands.shape
                        or any(clip.history[k].shape != prev.history[k].shape for k in _HISTORY)):
                    raise ValueError('inconsistent trajectory rollout shapes')
            if sample_shapes is None and clip.anchors() is not None:
                sample_shapes = tuple(x.shape[1:] for x in clip.anchors())
            dtype = clip.commands.dtype
            restored.append(clip)
        if self.kernel is not None:
            kernel = KernelCoveragePool(self.cfg.trajectory_capacity, self.cfg.wm_replay_kernel_sigma)
            for clip in restored:
                kernel.consider(clip.normalized_command, clip)
            self.kernel, restored = kernel, kernel.samples
        self.clips = restored  # Atomic: no partial pool on a malformed later row.

    def _restore_clip(self, row, theta, sample_shapes, dtype):
        keys = {'identity', 'version', 'seed', 'segments', 'theta', 'history', 'commands', 'source_phases',
                'velocity', 'fractions', 'measured', 'target', 'samples', 'anchor_ticks'}
        guard = getattr(self.cfg, 'history_objective_mode', 'transport_replay') == 'nullspace_rls'
        if guard:
            keys.add('guard_jacobian')
        if not isinstance(row, dict) or row.keys() != keys:
            raise ValueError('invalid saved trajectory fields')
        identity, version, seed = row['identity'], row['version'], row['seed']
        if (not isinstance(identity, tuple) or len(identity) != 2 or any(type(v) is not int or v < 0 for v in identity)
                or type(version) is not int or version < 0 or type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError('invalid saved trajectory identity, actor or seed')

        if dtype is None and isinstance(row['commands'], torch.Tensor):
            dtype = row['commands'].dtype

        def tensor(x, *, mask=False, expected=dtype):
            if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or not x.numel()
                    or x.dtype != (torch.bool if mask else expected)
                    or (not mask and (not x.is_floating_point() or not bool(x.isfinite().all())))):
                raise ValueError('invalid saved trajectory tensor')
            return x.detach().to(device=theta.device, copy=True)

        def valid_history(obs, action, mask):
            return (obs.ndim == 3 and action.ndim == 3 and obs.shape[:2] == action.shape[:2] == mask.shape
                    and bool(mask[:, -1].all()) and not bool((mask[:, :-1] & ~mask[:, 1:]).any()))

        if not isinstance(row['history'], dict) or row['history'].keys() != set(_HISTORY):
            raise ValueError('invalid saved trajectory history fields')
        history = {k: tensor(row['history'][k], mask=k in ('history_valid_mask', 'ego_valid')) for k in _HISTORY}
        obs, action, mask, ego, valid, age = history.values()
        starts = self.cfg.planner_batch_windows if _short_transport(self.cfg) else 1
        if (not valid_history(obs, action, mask) or len(obs) != starts or ego.shape != (*mask.shape, 3)
                or age.shape != (*mask.shape, 1) or valid.shape != age.shape or bool((age < 0).any())):
            raise ValueError('invalid saved trajectory rollout history')
        actor = tensor(row['theta'], expected=theta.dtype)
        commands, velocity, dt, measured, target = (tensor(row[k]) for k in
            ('commands', 'velocity', 'fractions', 'measured', 'target'))
        if actor.shape != theta.shape or velocity.shape != (3,) or commands.ndim != 2 or commands.shape[1] < 3:
            raise ValueError('invalid saved trajectory policy, starting velocity or commands')
        segments = row['segments']
        count, steps = self.cfg.planner_batch_windows, len(commands)
        _partition(segments, steps, count)
        width = steps // count
        if _short_transport(self.cfg) and width > 10:
            raise ValueError('invalid saved short transport horizon')
        if (dt.shape != (len(segments),) or bool((dt <= 0).any()) or measured.shape != (len(segments), 3)
                or target.shape != measured.shape):
            raise ValueError('invalid saved trajectory durations or motion labels')
        seg_window = torch.tensor([a // width for a, _ in segments], device=dt.device)
        if not torch.allclose(dt.new_zeros(count).scatter_add_(0, seg_window, dt), dt.new_ones(count)):
            raise ValueError('invalid saved trajectory window durations')
        phases = None if row['source_phases'] is None else tensor(row['source_phases'])
        legacy = obs.shape[-1] == 66 and commands.shape[1] == 3
        if ((phases is not None) != legacy or phases is not None and
                (phases.shape != (steps, 2) or not torch.equal(phases[0], obs[0, -1, 64:66]))):
            raise ValueError('invalid saved trajectory source clock')
        shapes = (obs.shape[1:], action.shape[1:], mask.shape[1:], commands.shape[1:])
        if sample_shapes is not None and shapes != tuple(sample_shapes[:4]):
            raise ValueError('saved trajectory shapes differ from current policy')
        jacobian = tensor(row['guard_jacobian'], expected=theta.dtype) if guard else None
        if guard and jacobian.shape != (3 * len(segments), theta.numel()):
            raise ValueError('invalid saved guard Jacobian shape')
        clip = TrajectoryClip(identity, version, seed, actor, history, commands, phases, velocity, segments,
                              dt, measured, target, None, self.cfg, jacobian)
        ticks = list(clip.anchor_ticks)
        if (not isinstance(row['anchor_ticks'], tuple) or any(type(i) is not int for i in row['anchor_ticks'])
                or row['anchor_ticks'] != clip.anchor_ticks):
            raise ValueError('saved reference ticks differ from measured trajectory admission')
        raw, samples = row['samples'], None
        if not ticks:
            if raw is not None:
                raise ValueError('unsuccessful trajectory may not supply reference anchors')
        else:
            if not isinstance(raw, dict) or raw.keys() != set(PlannerSamples._fields):
                raise ValueError('missing or invalid successful trajectory samples')
            samples = PlannerSamples(*(tensor(raw[k], mask=k == 'history_valid_mask') for k in PlannerSamples._fields))
            qobs, qaction, qmask, command, reference = samples
            if (not valid_history(qobs, qaction, qmask) or any(x.ndim == 0 or len(x) != len(ticks) for x in samples)
                    or tuple(x.shape[1:] for x in samples[:4]) != shapes or reference.ndim != 3
                    or reference.shape[-1] != obs.shape[-1] or not torch.equal(command, commands[ticks])
                    or (sample_shapes is not None and reference.shape[1:] != sample_shapes[4])
                    or (phases is not None and not torch.equal(qobs[:, -1, 64:66], phases[ticks]))):
                raise ValueError('invalid real trajectory reference or decision shapes')
            object.__setattr__(clip, '_samples', samples)
        return clip
