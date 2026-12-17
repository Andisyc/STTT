"""Score paired physical records by factual-action replay and free WM rollout."""
from __future__ import annotations

import numpy as np
import torch

from unilab.algos.torch.sttt.path_following.latent_rollout import _eval_model
from unilab.algos.torch.sttt.path_following.randomized_holdout import _difference
from unilab.algos.torch.sttt.path_following.reference import pose_identity, pose_matrix
from unilab.algos.torch.sttt.world_model.motion import window_motion
from unilab.algos.torch.sttt.world_model.randomized_response import _recorded_inputs

_TICKS = 10
_START_HISTORY = ('observation_history', 'action_history', 'history_valid_mask', 'command',
                  'ego_motion', 'ego_valid', 'ego_age_s')


def _check_track(windows):
    first = windows[0]
    previous = None
    for window in windows:
        seq = window.sequence
        start, end = window.start_pose, window.end_pose
        times = seq['timestamps_ns']
        if (len(seq['commands']) != _TICKS or len(seq['actions']) != _TICKS
                or times.shape != (_TICKS + 1,) or np.any(np.diff(times) <= 0)
                or (times[0], times[-1]) != (start.timestamp_ns, end.timestamp_ns)
                or not np.array_equal(seq['window_start'], [0])
                or not np.array_equal(seq['window_end'], [_TICKS])
                or not np.array_equal(seq['window_valid'], [True]) or seq['terminal'].any()
                or not (start.valid and end.valid and start.frame_id)
                or pose_identity(start) != pose_identity(end) or start.sequence_id != window.sequence_id):
            raise ValueError('scoring requires complete measured 10-tick windows')
        if previous is not None and (window.window_id != previous.window_id + 1
                or start.timestamp_ns != previous.end_pose.timestamp_ns
                or pose_identity(start) != pose_identity(previous.end_pose)):
            raise ValueError('each scoring track must be physically contiguous')
        if previous is not None and not torch.equal(window.theta_exec, first.theta_exec):
            raise ValueError('each scoring track must have one fixed execution policy')
        previous = window


def _check_pair(base, cand, *, legacy):
    _check_track(base)
    _check_track(cand)
    a, b = base[0], cand[0]
    if (pose_identity(a.start_pose) != pose_identity(b.start_pose)
            or not np.array_equal(pose_matrix(a.start_pose), pose_matrix(b.start_pose))
            or not all(torch.equal(getattr(a.start, key), getattr(b.start, key)) for key in _START_HISTORY)):
        raise ValueError('paired tracks must share the first measured pose and policy history')
    for a, b in zip(base, cand, strict=True):
        a, b = a.sequence, b.sequence
        if (not np.array_equal(a['timestamps_ns'], b['timestamps_ns'])
                or not np.array_equal(a['commands'], b['commands'])
                or (legacy and not np.array_equal(a['observations'][:_TICKS, 64:66],
                                                 b['observations'][:_TICKS, 64:66]))):
            raise ValueError('paired tracks must share control timestamps, commands and exogenous phase')


def _replay(model, latent, actions, generator):
    motion = []
    for tick, action in enumerate(actions.unbind(1)):
        motion.append(model.motion(latent, action))
        if tick + 1 < actions.shape[1]:
            latent, _ = model.prior(latent, action, generator=generator)
    return torch.stack(motion, 1)


def _motion_mean(effect):
    mean = effect.mean(axis=0)
    yaw = effect[..., 2]
    mean[..., 2] = np.arctan2(np.sin(yaw).mean(axis=0), np.cos(yaw).mean(axis=0))
    return mean


@torch.no_grad()
def score(u, base_windows, cand_windows, seeds):
    """Return one report row per paired ``CommandWindow`` (exactly ten ticks).

    ``true``, ``open`` and ``closed`` are candidate-minus-base window increments
    [x_m, y_m, yaw_rad], each arm expressed in its own window-entry heading.
    Both forecasts start once, from the shared physical origin, and continue for
    the whole track. Only row zero is a same-origin 10-tick intervention; later
    rows are local increments of already diverged tracks, not new forks.

    Votes are counts over the supplied seeds, or None for a zero physical effect.
    Action diagnostics are per-tick RMS across ENV action channels (and, for the
    closed forecast, across seeds); open-loop actions are recorded by definition.
    """
    base, cand = tuple(base_windows), tuple(cand_windows)
    seeds = tuple(map(int, seeds))
    if not base or len(base) != len(cand) or not seeds:
        raise ValueError('pass nonempty paired tracks of equal length and at least one seed')
    rollout = u.rollout
    _check_pair(base, cand, legacy=rollout.spec.family == 'legacy')
    inputs = _recorded_inputs(u, (base,))
    history = {key: value for key, value in inputs.items() if key not in ('commands', 'source_phases')}
    starts = torch.arange(0, _TICKS * len(base), _TICKS, device=rollout.device)[None]
    ends = starts + _TICKS

    def recorded_actions(windows):
        return torch.as_tensor(np.concatenate([w.sequence['actions'] for w in windows]),
                               device=rollout.device, dtype=rollout.dtype)[None]

    base_actions, cand_actions = recorded_actions(base), recorded_actions(cand)
    true_action_delta = (cand_actions - base_actions)[0]
    true = _difference(np.stack([w.measured_delta for w in cand]),
                       np.stack([w.measured_delta for w in base]))

    open_base, open_cand = [], []
    with _eval_model(rollout.model):
        for seed in seeds:
            generator = u._generator(seed)
            start = rollout.encode_command_start(**history, command=inputs['commands'][:, 0], generator=generator)
            rng_state = generator.get_state()
            motion = _replay(rollout.model, start.latent, base_actions, generator)
            open_base.append(window_motion(motion, starts, ends)[0])
            generator.set_state(rng_state)
            motion = _replay(rollout.model, start.latent, cand_actions, generator)
            open_cand.append(window_motion(motion, starts, ends)[0])
    open_effect = _difference(torch.stack(open_cand).cpu().numpy(), torch.stack(open_base).cpu().numpy())

    def closed(theta):
        u.layout.copy_to_(u._actor, theta)
        motion, actions = [], []
        for seed in seeds:
            out = rollout.run_command_window(**inputs, generator=u._generator(seed))
            motion.append(window_motion(out.body_delta, starts, ends)[0])
            actions.append(out.actions[0])
        return torch.stack(motion).cpu().numpy(), torch.stack(actions)

    restore = u.layout.flatten(u._actor)
    with _eval_model(rollout.policy):
        try:
            closed_base, base_predicted_actions = closed(base[0].theta_exec)
            closed_cand, cand_predicted_actions = closed(cand[0].theta_exec)
        finally:
            u.layout.copy_to_(u._actor, restore)
    closed_effect = _difference(closed_cand, closed_base)
    closed_action_delta = cand_predicted_actions - base_predicted_actions
    action_error = (closed_action_delta - true_action_delta).square().mean(dim=(0, 2)).sqrt().cpu().numpy()
    closed_action_rms = closed_action_delta.square().mean(dim=(0, 2)).sqrt().cpu().numpy()
    true_action_rms = true_action_delta.square().mean(dim=-1).sqrt().cpu().numpy()

    def sign_votes(effect):
        return np.sum(np.sign(effect) == np.sign(true), axis=0)

    open_mean, closed_mean = _motion_mean(open_effect), _motion_mean(closed_effect)
    open_votes, closed_votes = sign_votes(open_effect), sign_votes(closed_effect)
    reports = []
    for i, window in enumerate(base):
        ticks = slice(i * _TICKS, (i + 1) * _TICKS)
        reports.append(dict(
            window_id=window.window_id, ticks=[ticks.start, ticks.stop], shared_origin=i == 0,
            true=true[i].tolist(), open=open_mean[i].tolist(), closed=closed_mean[i].tolist(),
            seeds=list(seeds),
            open_sign_votes=[int(n) if t != 0 else None for n, t in zip(open_votes[i], true[i], strict=True)],
            closed_sign_votes=[int(n) if t != 0 else None for n, t in zip(closed_votes[i], true[i], strict=True)],
            action_delta_rmse=action_error[ticks].tolist(),
            closed_action_delta_rms=closed_action_rms[ticks].tolist(),
            true_action_delta_rms=true_action_rms[ticks].tolist(),
        ))
    return reports


def _static_inputs(u, windows):
    """Make one batch of factual histories, with each window's real starting history."""
    inputs = _recorded_inputs(u, tuple((w,) for w in windows))
    history = {key: value for key, value in inputs.items() if key not in ('commands', 'source_phases')}
    commands = inputs['commands']
    frames = {}
    for key in ('observations', 'actions', 'source_actions', 'ego_motion', 'ego_valid', 'ego_age_s'):
        frames[key] = torch.as_tensor(np.stack([w.sequence[key][:_TICKS] for w in windows]),
                                      device=commands.device,
                                      dtype=torch.bool if key == 'ego_valid' else commands.dtype)

    def queries(prefix, following):
        ledger = torch.cat((prefix, following), dim=1)
        return ledger.unfold(1, prefix.shape[1], 1).movedim(-1, 2).flatten(0, 1)

    observations = queries(history['observation_history'], frames['observations'][:, 1:])
    actions = queries(history['action_history'], frames['source_actions'][:, :-1])
    valid = queries(history['history_valid_mask'],
                    torch.ones_like(frames['ego_valid'][:, 1:, 0]))
    return history, commands, frames, observations, actions, valid


def _observed_latents(rollout, history, commands, frames, generator):
    """Posterior-filter the true frames; never propagate an action from reconstruction."""
    yield (start := rollout.encode_command_start(**history, command=commands[:, 0],
                                                  generator=generator)).latent
    latent = start.latent
    for t in range(1, _TICKS):
        latent, _, _ = rollout.model.posterior(
            latent, frames['actions'][:, t - 1], frames['observations'][:, t], generator=generator,
            **{key: frames[key][:, t] for key in ('ego_motion', 'ego_valid', 'ego_age_s')})
        yield latent


@torch.no_grad()
def score_static(u, base_windows, cand_windows, seeds, *, readout=None):
    """Layer 0: substitute the latest posterior-decoded body in factual policy queries.

    Each query keeps its real history, command and clock. ``true`` is a measured
    motion contrast for the original actions only; the reconstructed actions were
    never physically executed. RMS outputs have one value per tick. If supplied,
    ``readout`` must be a fixed, contract-matched PlannerTrackerRollout on the
    same device and dtype; its own factual state feeds the motion-head proxy.
    """
    base, cand = tuple(base_windows), tuple(cand_windows)
    seeds = tuple(map(int, seeds))
    if not base or len(base) != len(cand) or not seeds:
        raise ValueError('pass nonempty paired tracks of equal length and at least one seed')
    rollout = u.rollout
    if readout is not None and (readout.device != rollout.device or readout.dtype != rollout.dtype):
        raise ValueError('fixed static readout must use the report rollout device and dtype')
    _check_pair(base, cand, legacy=rollout.spec.family == 'legacy')
    true = _difference(np.stack([w.measured_delta for w in cand]),
                       np.stack([w.measured_delta for w in base]))
    proxy_starts = torch.zeros((len(base), 1), device=rollout.device, dtype=torch.long) if readout is not None else None

    def evaluate(windows):
        history, commands, frames, obs, actions, valid = _static_inputs(u, windows)
        u.layout.copy_to_(u._actor, windows[0].theta_exec)
        flat_commands = commands.flatten(0, 1)
        recorded = frames['actions']
        factual_query = rollout.policy_step(obs, actions, valid, flat_commands)[1].reshape_as(recorded)
        body_error, reconstructed, proxy = [], [], []
        decoded_obs = obs.clone()
        for seed in seeds:
            latents = list(_observed_latents(rollout, history, commands, frames, u._generator(seed)))
            new_body = torch.stack([rollout.model.decode(z)[:, :64] for z in latents], dim=1).flatten(0, 1)
            body_error.append((new_body - obs[:, -1, :64]).square().mean(-1).reshape(-1, _TICKS))
            decoded_obs[:, -1, :64] = new_body  # The legacy clock remains factual.
            action = rollout.policy_step(decoded_obs, actions, valid, flat_commands)[1].reshape_as(recorded)
            reconstructed.append(action)
            if readout is not None:
                with _eval_model(readout.model):
                    fixed = (latents if readout is rollout else
                             _observed_latents(readout, history, commands, frames, u._generator(seed)))
                    real_motion, recon_motion = [], []
                    for t, z in enumerate(fixed):
                        real_motion.append(readout.model.motion(z, recorded[:, t]))
                        recon_motion.append(readout.model.motion(z, action[:, t]))
                    proxy.append(tuple(window_motion(torch.stack(motion, 1), proxy_starts, proxy_starts + _TICKS)[:, 0]
                                       for motion in (real_motion, recon_motion)))
        return recorded, factual_query, torch.stack(reconstructed), torch.stack(body_error).mean(0).sqrt(), proxy

    restore = u.layout.flatten(u._actor)
    with _eval_model(rollout.model), _eval_model(rollout.policy):
        try:
            a, qa, ra, ba, pa = evaluate(base)
            b, qb, rb, bb, pb = evaluate(cand)
        finally:
            u.layout.copy_to_(u._actor, restore)

    physical_delta = b - a
    reconstructed_delta = rb - ra
    action_rmse = (reconstructed_delta - physical_delta).square().mean(dim=(0, 3)).sqrt().cpu().numpy()
    query_rmse = ((qb - qa) - physical_delta).square().mean(dim=-1).sqrt().cpu().numpy()
    base_body, cand_body = ba.cpu().numpy(), bb.cpu().numpy()
    proxy_effects = None
    if readout is not None:
        proxy_a = torch.stack([torch.stack(x) for x in pa], dim=1).cpu().numpy()
        proxy_b = torch.stack([torch.stack(x) for x in pb], dim=1).cpu().numpy()
        proxy_effects = _difference(proxy_b, proxy_a)
        proxy_shifts = _difference(proxy_effects[1], proxy_effects[0])

    reports = []
    for i, window in enumerate(base):
        row = dict(
            window_id=window.window_id, ticks=[i * _TICKS, (i + 1) * _TICKS], shared_origin=i == 0,
            seeds=list(seeds), true=true[i].tolist(), reconstructed_motion_measured=False,
            action_delta_rmse=action_rmse[i].tolist(),
            factual_query_action_delta_rmse=query_rmse[i].tolist(),
            base_body_rmse=base_body[i].tolist(), cand_body_rmse=cand_body[i].tolist(),
        )
        if proxy_effects is not None:
            row['fixed_wm_proxy'] = dict(
                kind='motion_head_on_factual_posteriors', measured=False,
                recorded_action_effect=_motion_mean(proxy_effects[0])[i].tolist(),
                reconstructed_action_effect=_motion_mean(proxy_effects[1])[i].tolist(),
                reconstruction_shift=_motion_mean(proxy_shifts)[i].tolist(),
            )
        reports.append(row)
    return reports
