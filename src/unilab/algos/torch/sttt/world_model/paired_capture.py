"""Capture paired physical responses from frozen nominal legacy FADA playback."""
from __future__ import annotations

import fcntl
import random
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.distill.fada.model import FADAPlannerIDMPolicy
from unilab.algos.torch.distill.fada.playback import FADAPlaybackController
from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureQuery
from unilab.training.common import ensure_registries
from unilab.visualization.playback_sessions import FADAPlaybackSession

from ..path_following.command_evaluation import _configuration, _load_check, _session
from ..path_following.command_evaluation_probe import _capture, _playback_copy, _restore
from ..path_following.evaluation import _truth
from .nominal_response import FrozenResponseProbe
from .planner_film import apply_film, film_features
from .sequence_collection import _path_delta

_HISTORY = 30
_TICKS = 40
_ORIGINS = 6
_INPUTS = ('obs', 'source', 'valid', 'ego', 'ego_valid', 'ego_age')
_TARGETS = ('body', 'actions', 'delta')
_JOINTS = slice(6, 35)  # Legacy layout: gyro, gravity, joint position, joint velocity, phase.
_MIN_REF_RAD, _MAX_REF_RAD = .015, .08


@contextmanager
def nominal_session(root: Path, policy: Path, wm: Path, seed: int) -> Iterator[FADAPlaybackSession]:
    """Open a reset CPU MuJoCo session; only the original Tracker and zero-delta Planner act."""
    ensure_registries()
    root = root.resolve()
    files = {name: {'path': str((root / path).resolve(strict=True))}
             for name, path in (('policy', policy), ('wm', wm))}
    cfg = SimpleNamespace(source_overrides=(), pose_source='simulation', payload_kg=0.)
    node = _configuration(cfg, root, files, seed)
    basis_seed = int(np.random.SeedSequence([seed, 19]).generate_state(1)[0])
    OmegaConf.update(node, 'path_following.nominal_probe_basis_seed', basis_seed, force_add=True)
    node.path_following.deployment_gait_frequency_hz = 1.5

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]), ExitStack() as stack:
            # Workers share the source checkpoint; release the lock before any rollouts.
            with Path(files['policy']['path']).open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                sim = stack.enter_context(_session(node, files, root, 'cpu', None, seed))
            owner = sim.controller
            owner.freeze_for_evaluation()
            probe = owner.updater
            playback = _playback_copy(owner.playback)
            spec, actor = playback.spec, playback.policy
            if (not isinstance(probe, FrozenResponseProbe) or not isinstance(playback, FADAPlaybackController)
                    or not isinstance(actor, FADAPlannerIDMPolicy) or probe.rollout.policy is not actor
                    or spec is None or (spec.family, spec.history_length, spec.obs_dim, spec.action_dim, spec.command_dim)
                    != ('legacy', _HISTORY, 66, 29, 3) or actor.config.hidden_dim != 128 or actor.config.planner_layers < 2
                    or sim.official_adapter is not None or sim.command_program is not None or sim.autoreset_enabled
                    or playback.profile.gait_clock_mode != 'continuous' or sim.env.cfg.ctrl_dt != .02
                    or playback.profile.gait_frequency != 1.5 or sim.env.cfg.reward_config.gait_frequency != 1.5):
                raise RuntimeError('paired capture requires plain, fixed-clock nominal legacy FADA playback')
            actor.eval().requires_grad_(False)
            if (not probe.parameters or any(torch.count_nonzero(value) for name, value in probe.parameters.items()
                                            if name.endswith('_B.weight'))):
                raise RuntimeError('nominal Planner LoRA must start with zero B matrices')
            _load_check(sim, 0.)
            sim.bind_controller(playback)
            try:
                yield sim
            finally:
                if (owner.admitted_windows or owner.processed_windows or owner.updated_windows or owner.backlog
                        or not torch.equal(probe.layout.flatten(probe.parameters), probe.before)):
                    raise RuntimeError('paired capture modified or admitted updates to the nominal Planner')
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def run_branch(sim: FADAPlaybackSession, commands: torch.Tensor, weights: torch.Tensor, layer: int,
               *, ego_history: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Advance the bound playback by T ticks, returning origin inputs and post-tick labels.

    ``commands`` is CPU float32 [T,3]; ``weights`` is CPU float32 [6,128].
    At a non-reset start pass ``ego_history`` as CPU float32 [min(step_count,30),3],
    consecutive measured increments ending at the origin, oldest first. Extend it
    for a continuation by appending this branch's ``delta`` and taking the last 30.
    Simulation measures poses at the control boundary, so age is zero and the
    reset frame has no valid preceding increment.
    """
    data, _ = _run_branch(sim, commands, weights, layer, ego_history)
    return data


@torch.no_grad()
def _run_branch(sim: FADAPlaybackSession, commands: torch.Tensor, weights: torch.Tensor, layer: int,
                ego_history: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], FADAFutureQuery]:
    if (commands.ndim != 2 or not len(commands) or commands.shape[1] != 3 or weights.shape != (6, 128)
            or any(x.device.type != 'cpu' or x.dtype != torch.float32 or not torch.isfinite(x).all()
                   for x in (commands, weights)) or layer not in (0, 1)):
        raise ValueError('expected nonempty CPU float32 commands [T,3], weights [6,128], and layer 0 or 1')
    n_history = min(sim.step_count, _HISTORY)
    if ((ego_history is None and n_history) or (ego_history is not None and (
            ego_history.shape != (n_history, 3) or ego_history.device.type != 'cpu'
            or ego_history.dtype != torch.float32 or not torch.isfinite(ego_history).all()))):
        raise ValueError(f'ego_history must contain the last {n_history} measured increments at this origin')
    playback = sim.controller
    if not isinstance(playback, FADAPlaybackController) or sim.autoreset_enabled:
        raise ValueError('run_branch requires nominal_session plain playback with autoreset disabled')

    t = len(commands)
    body = torch.empty(t, 66, dtype=torch.float32)
    actions = torch.empty(t, 29, dtype=torch.float32)
    delta = torch.empty(t, 3, dtype=torch.float32)
    previous = _truth(sim.env)
    initial: FADAFutureQuery | None = None
    transform = playback.future_transform

    def capture(query: FADAFutureQuery) -> torch.Tensor:
        nonlocal initial
        if not torch.equal(query.command[0], commands[tick]):
            raise RuntimeError(f'physical playback changed the prescribed velocity command at tick {tick}')
        if initial is None:
            initial = replace(query, observation_history=query.observation_history.clone(),
                              action_history=query.action_history.clone(), command=query.command.clone(),
                              history_valid_mask=query.history_valid_mask.clone(), planner_future=query.planner_future.clone())
        return query.planner_future

    _load_check(sim, 0.)
    playback.future_transform = capture
    try:
        with apply_film(playback.policy, commands[None], weights[None], torch.tensor([layer], dtype=torch.long)):
            for tick, command in enumerate(commands.detach().numpy()):
                sim.set_external_command(command[None])
                sim.step_once()
                if (sim.env.state.terminated | sim.env.state.truncated).any():
                    raise RuntimeError(f'physical branch terminated or truncated at tick {tick + 1}/{t} '
                                       f'(episode tick {sim.step_count}); no partial capture')
                body[tick].copy_(playback.project_observation(sim.obs)[0])
                env_action = sim.actions
                assert env_action is not None  # step_once builds and records the ENV input.
                actions[tick].copy_(env_action[0])
                current = _truth(sim.env)
                delta[tick].copy_(torch.from_numpy(_path_delta(previous, current)))
                previous = current
    finally:
        playback.future_transform = transform
    if initial is None:
        raise RuntimeError('nominal playback did not expose the physical Planner query at the fork')

    ego = torch.zeros(_HISTORY, 3, dtype=torch.float32)
    ego_valid = torch.zeros(_HISTORY, 1, dtype=torch.bool)
    if ego_history is not None and n_history:
        ego[-n_history:].copy_(ego_history)
        ego_valid[-n_history:] = True
    source = initial.action_history[0]
    if initial.profile.clip_actions is not None:
        source = source.clamp(-initial.profile.clip_actions, initial.profile.clip_actions)
    tilt = torch.rad2deg(torch.acos((-body[:, 5]).clamp(-1., 1.))).amax()
    return dict(obs=initial.observation_history[0], source=source, valid=initial.history_valid_mask[0],
                ego=ego, ego_valid=ego_valid, ego_age=torch.zeros(_HISTORY, 1, dtype=torch.float32),
                body=body, actions=actions, delta=delta, peak_tilt_deg=tilt), initial


def _restore_playback(sim: FADAPlaybackSession, snapshot: tuple) -> None:
    state, playback = snapshot
    _restore(sim, state)
    sim.bind_controller(_playback_copy(playback))


def _snapshot(sim: FADAPlaybackSession) -> tuple:
    return _capture(sim), _playback_copy(sim.controller)


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    return t.square() * (3. - 2. * t)


def _transition(start: torch.Tensor, end: torch.Tensor, length: int) -> torch.Tensor:
    mix = _smoothstep(torch.linspace(1. / length, 1., length, dtype=torch.float32))[:, None]
    return torch.lerp(start, end, mix)


def _block(previous: torch.Tensor, target: torch.Tensor, reverse: bool) -> torch.Tensor:
    commands = target.repeat(_TICKS, 1)
    commands[:10] = _transition(previous, target, 10)
    if reverse:
        opposite = target.clone()
        opposite[2].neg_()
        commands[20:30] = _transition(target, opposite, 10)
        commands[30:] = opposite
    return commands


def _track_schedule(rng: np.random.Generator, bounds: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    speeds = (*rng.uniform(.22, .29, 3), *rng.uniform(.34, .41, 3))
    yaw = min(.8, float(bounds[1, 2]), -float(bounds[0, 2])) * rng.choice((-1., 1.))
    modes = ((0., False), (yaw, False), (-yaw, True), (0., False), (-yaw, False), (yaw, True))
    start = torch.tensor([rng.uniform(.24, .34), 0., rng.uniform(-.28, .28)], dtype=torch.float32)
    end = torch.tensor([rng.uniform(.24, .34), 0., rng.uniform(-.35, .35)], dtype=torch.float32)
    a, b = (int(x) for x in rng.integers(18, 31, 2))
    prefix = torch.cat((start.repeat(a, 1), _transition(start, end, 10), end.repeat(b, 1)))
    prior, blocks = end, []
    for index in rng.permutation(_ORIGINS):
        w, reverse = modes[index]
        target = torch.tensor([speeds[index], 0., w], dtype=torch.float32)
        commands = _block(prior, target, reverse)
        blocks.append(commands)
        prior = commands[-1]
    return prefix, blocks


def _reference_change(query: FADAFutureQuery, future: torch.Tensor) -> float:
    # Relative-pose defaults cancel. Undo the source position scale to measure radians.
    if future.shape != query.planner_future.shape or future.shape[-1] != 66:
        raise RuntimeError('expected legacy 66-channel Planner reference for perturbation calibration')
    scale = float(query.preprocessing['term_scale']['dof_pos'])
    peak = float((future[..., _JOINTS] - query.planner_future[..., _JOINTS]).abs().amax()) / scale
    if not np.isfinite(peak):
        raise RuntimeError('nonfinite nominal Planner joint-reference change')
    return peak


def _within_band(amplitude: float) -> bool:
    return _MIN_REF_RAD <= amplitude <= _MAX_REF_RAD


@torch.no_grad()
def _film_weights(policy: FADAPlannerIDMPolicy, query: FADAFutureQuery, layer: int,
                  generator: torch.Generator, target: float) -> torch.Tensor:
    direction = torch.randn(6, 128, generator=generator, dtype=torch.float32)
    direction /= (film_features(query.command) @ direction).norm()
    layers = torch.tensor([layer], dtype=torch.long)
    gain = 1.
    for attempt in range(8):
        weights = gain * direction
        with apply_film(policy, query.command[:, None], weights[None], layers):
            changed = policy.planner(query.observation_history, query.command)
        amplitude = _reference_change(query, changed)
        if _within_band(amplitude) and (attempt or abs(amplitude - target) < .1 * target):
            return weights
        gain *= min(4., max(.25, target / max(amplitude, 1e-6)))
    raise RuntimeError(f'could not calibrate layer {layer} FiLM joint-reference change (last {amplitude:.4f} rad)')


@torch.no_grad()
def _perturb_commands(policy: FADAPlannerIDMPolicy, query: FADAFutureQuery, base: torch.Tensor,
                      bounds: torch.Tensor, rng: np.random.Generator, target: float) -> torch.Tensor:
    low, high = max(.18, float(bounds[0, 0])), min(.44, float(bounds[1, 0]))
    w_min, w_max = max(-.8, float(bounds[0, 2])), min(.8, float(bounds[1, 2]))
    # Vary speed and turning without clipping the interior of the offset profile.
    neighbors = [(rng.uniform(low, high), rng.uniform(w_min, w_max)),
                 (low, w_min), (low, w_max), (high, w_min), (high, w_max)]
    taper = 1. - _smoothstep(torch.linspace(0., 1., len(base), dtype=torch.float32))[:, None]
    largest = 0.
    for v, w in neighbors:
        desired = base.new_tensor([v, 0., w])
        gain = 1.
        for attempt in range(5):
            first = torch.lerp(base[:1], desired, gain)
            amplitude = _reference_change(query, policy.planner(query.observation_history, first))
            largest = max(largest, amplitude)
            if _within_band(amplitude) and (amplitude <= target or attempt):
                return torch.lerp(base, desired, gain * taper)
            # A neighboring endpoint with too little change cannot set the requested scale.
            new_gain = min(1., gain * min(4., max(.25, target / max(amplitude, 1e-6))))
            if new_gain == gain:
                break
            gain = new_gain
    raise RuntimeError(f'could not calibrate command joint-reference change (max observed {largest:.4f} rad)')


def collect_forks(root: Path, policy: Path, wm: Path, seed: int, tracks: int, out: Path) -> None:
    """Save six baseline-continuing origins and three paired alternatives per trajectory.

    Each file belongs to one worker seed. Assign train/holdout by parent trajectory
    (``origin // 6`` after subtracting the seed's ID offset), never by pairs.
    """
    if type(seed) is not int or not 0 <= seed < 1_000_000:
        raise ValueError('worker seed must be an integer in [0, 1000000)')
    if type(tracks) is not int or not 0 < tracks * _ORIGINS <= 100_000:
        raise ValueError('tracks must be positive and origin IDs must remain inside the seed block')
    # Each worker runs small, single-environment CPU Planner/IDM queries.
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    n = tracks * _ORIGINS * 3
    data = dict(obs=torch.empty(n, _HISTORY, 66, dtype=torch.float32),
                source=torch.empty(n, _HISTORY, 29, dtype=torch.float32),
                valid=torch.empty(n, _HISTORY, dtype=torch.bool),
                ego=torch.empty(n, _HISTORY, 3, dtype=torch.float32),
                ego_valid=torch.empty(n, _HISTORY, 1, dtype=torch.bool),
                ego_age=torch.empty(n, _HISTORY, 1, dtype=torch.float32),
                commands=torch.empty(n, 2, _TICKS, 3, dtype=torch.float32),
                weights=torch.empty(n, 6, 128, dtype=torch.float32),
                layer=torch.empty(n, dtype=torch.long), kind=torch.empty(n, dtype=torch.long),
                origin=torch.empty(n, dtype=torch.long),
                body=torch.empty(n, 2, _TICKS, 66, dtype=torch.float32),
                actions=torch.empty(n, 2, _TICKS, 29, dtype=torch.float32),
                delta=torch.empty(n, 2, _TICKS, 3, dtype=torch.float32))
    zero = torch.zeros(6, 128, dtype=torch.float32)
    measured: dict[int, list[float]] = {0: [], 1: [], 2: []}
    with nominal_session(root, policy, wm, seed) as sim:
        reset = _snapshot(sim)
        actor = sim.controller.policy
        bounds = torch.tensor(sim.env.cfg.commands.vel_limit, dtype=torch.float32)
        for track, track_seed in enumerate(np.random.SeedSequence(seed).spawn(tracks)):
            rng = np.random.default_rng(track_seed)
            generator = torch.Generator().manual_seed(int(track_seed.generate_state(1, dtype=np.uint64)[0]))
            prefix, blocks = _track_schedule(rng, bounds)
            _restore_playback(sim, reset)
            ego = run_branch(sim, prefix, zero, 1)['delta'][-_HISTORY:]
            for ordinal, commands in enumerate(blocks):
                local_origin = track * _ORIGINS + ordinal
                origin = seed * 100_000 + local_origin
                start = _snapshot(sim)
                baseline, query = _run_branch(sim, commands, zero, 1, ego)
                continuation = _snapshot(sim)
                for alt, kind in enumerate((0, 0, int(rng.choice(3, p=(.4, .3, .3))))):
                    layer = 0 if kind == 1 else 1
                    target = float(rng.uniform(.020, .070))
                    if kind == 2:
                        changed_commands = _perturb_commands(actor, query, commands, bounds, rng, target)
                        weights = zero
                    else:
                        changed_commands = commands
                        weights = _film_weights(actor, query, layer, generator, target)
                    _restore_playback(sim, start)
                    branch, changed_query = _run_branch(sim, changed_commands, weights, layer, ego)
                    amplitude = _reference_change(query, changed_query.planner_future)
                    if not _within_band(amplitude):
                        raise RuntimeError(f'origin {origin} kind {kind} physical reference change {amplitude:.4f} rad '
                                           f'is outside [{_MIN_REF_RAD}, {_MAX_REF_RAD}] rad')
                    if any(not torch.equal(baseline[key], branch[key]) for key in _INPUTS):
                        raise RuntimeError(f'origin {origin} kind {kind} did not restore the same causal input history')
                    measured[kind].append(amplitude)
                    row = local_origin * 3 + alt
                    for key in _INPUTS:
                        data[key][row].copy_(baseline[key])
                    for key in _TARGETS:
                        data[key][row, 0].copy_(baseline[key])
                        data[key][row, 1].copy_(branch[key])
                    data['commands'][row, 0].copy_(commands)
                    data['commands'][row, 1].copy_(changed_commands)
                    data['weights'][row].copy_(weights)
                    data['layer'][row], data['kind'][row], data['origin'][row] = layer, kind, origin
                _restore_playback(sim, continuation)
                ego = baseline['delta'][-_HISTORY:]
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix('.part')
    torch.save(data, partial)
    partial.replace(out)
    report = ', '.join(f'kind {kind}: {len(values)} [{min(values):.4f}, {max(values):.4f}] rad'
                       for kind, values in measured.items() if values)
    print(f'paired capture seed {seed}: {n} pairs; initial joint-reference peaks ({report})', flush=True)
