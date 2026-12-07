"""Planner-only state for measured-window calibration; no WM optimizer or replay of dynamics."""
from __future__ import annotations

from time import perf_counter

import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples, window_samples
from .command_planner_step import FunctionalPlannerReference, select_step
from .trajectory_memory import TrajectoryClip, TrajectoryMemory, current_motion_predictor, segment_tolerances
from .trajectory_objective import prepare_history


def _member_tangents(rollouts, windows, parameters, seed, theta):
    rows = [member.linearize_anchored_windows(windows, parameters=parameters,
            generator=torch.Generator(device=member.device).manual_seed(seed))[1].to(theta)
            for member in rollouts]
    return rows[0] if len(rows) == 1 else torch.stack(rows)


def _paired_evaluator(rollouts, predict, layout, parameters, theta):
    """Each physical segment has a paired new-minus-old result from every WM."""
    actor = dict(zip(layout.names, parameters, strict=True))
    baseline = None

    def motion():
        return torch.stack([predict(member).reshape(-1) for member in rollouts]).to(theta)

    @torch.no_grad()
    def evaluate(step):
        nonlocal baseline
        if baseline is None:
            baseline = motion()
        try:
            layout.copy_to_(actor, theta + step)
            return motion() - baseline
        finally:
            layout.copy_to_(actor, theta)

    return evaluate


class AnchoredPlanner:
    def __init__(self, layout, theta, config, rollout, *, member_rollouts=()):
        self.layout, self.theta, self.config, self.rollout = layout, theta.detach(), config, rollout
        self.member_rollouts = tuple(member_rollouts) or (rollout,)
        self.version = 0
        self.memory = TrajectoryMemory(config)
        self.reference = FunctionalPlannerReference(rollout.policy, rollout.spec, layout)
        self._pending = []  # Real windows from one uninterrupted execution of theta; never replay across episodes.

    def process(self, window, seed, parameters, processed_count):
        cfg = self.config
        def pool_ids():
            return [(*clip.identity, clip.version) for clip in self.memory.clips]

        diag = {'algorithm': 'anchored', 'segments': [list(s) for s in window.segments],
                'planner_batch_windows': cfg.planner_batch_windows,
                'memory_kind': 'trajectory_replay_v2', 'trajectory_written': False,
                'trajectory_pool_size': len(self.memory.clips), 'segmented_Jd': [], 'segmented_error': []}
        diag.update(trajectory_pool_ids=pool_ids(), trajectory_evicted_ids=[], trajectory_replay_ids=[],
                    planner_solve_s=None)

        def skip(status):
            diag['status'] = status
            return diag, torch.zeros_like(self.theta)

        if processed_count <= cfg.warmup_windows:
            return skip('warmup')
        if window.actor_version != self.version:
            self._pending.clear()
            return skip('stale')
        if not window.segments:
            self._pending.clear()
            return skip('unsegmented')
        error = self.theta.new_tensor(window.segment_measured) - self.theta.new_tensor(window.segment_targets)
        error[:, 2] = wrap_to_pi(error[:, 2])
        diag['segmented_error'] = error.flatten().tolist()
        if self._pending:
            prior = self._pending[-1][0]
            if (prior.sequence_id != window.sequence_id or prior.window_id + 1 != window.window_id
                    or prior.end_pose.timestamp_ns != window.start_pose.timestamp_ns
                    or prior.end_pose.tracking_epoch != window.start_pose.tracking_epoch):
                self._pending.clear()
        self._pending.append((window, seed, error))
        diag['batch_window_ids'] = [item[0].window_id for item in self._pending]
        if len(self._pending) < cfg.planner_batch_windows:
            return skip('collecting')
        group, self._pending = self._pending, []
        windows = [entry[0] for entry in group]
        first_seed = group[0][1]
        errors = torch.cat([entry[2] for entry in group])
        limits = torch.cat([segment_tolerances(w, cfg, self.theta) for w in windows])
        clip = TrajectoryClip.from_windows(windows, first_seed, cfg)

        def remember():
            if clip is not None:
                diag['trajectory_written'] = self.memory.consider(clip)
                before = diag['trajectory_pool_ids']
                after = pool_ids()
                diag.update(trajectory_pool_ids=after, trajectory_evicted_ids=[key for key in before if key not in after])
                diag['trajectory_pool_size'] = len(self.memory.clips)

        if bool((errors.abs() <= limits).all()):
            remember()
            return skip('on_target')

        started = perf_counter()
        j = _member_tangents(self.member_rollouts, windows, parameters, first_seed, self.theta)
        selected = self.memory.sample(clip, first_seed)
        diag['trajectory_replay_ids'] = [(*sample.identity, sample.version) for _, sample in selected]
        history = prepare_history(self.memory, self.rollout, self.layout, parameters, self.theta, cfg,
                                  selected=selected, member_rollouts=self.member_rollouts,
                                  member_offset=processed_count // cfg.planner_batch_windows)
        evaluator = (_paired_evaluator(self.member_rollouts, current_motion_predictor(windows, first_seed, clip),
                                       self.layout, parameters, self.theta) if j.ndim == 3 else None)
        result = select_step(self.theta, errors.flatten(), j, PlannerSamples.cat(window_samples(w) for w in windows),
            self.reference, history=history, window_count=len(group), axis_weights=cfg.axis_weights,
            cg_iters=cfg.cg_iters, keep_weight=cfg.keep_weight, gamma=cfg.step_ridge, current_limit=cfg.reference_limit,
            max_backtracks=cfg.max_backtracks, candidate_evaluator=evaluator)
        diag['planner_solve_s'] = perf_counter() - started
        effects = j @ result.step
        if j.ndim == 3:
            # The legacy segmented fields describe the applied step, not the last rejected trial.
            current_effects = effects[:, -error.numel():].reshape(len(effects), -1, 3)
            weights = errors.new_tensor(cfg.axis_weights)
            diag['segment_linear_loss_after'] = (.5 * (error + current_effects).square()
                                                  @ weights).mean(0).tolist()
            effects = effects.mean(0)
        diag.update(result.diagnostics, batch_tangent='continuous', batch_segmented_Jd=effects.tolist(),
                    segmented_Jd=effects[-error.numel():].tolist())
        diag['trajectory_replay_motion'] = history.sample_diagnostics(result.step) if history and history.runs else []
        if result.accepted:
            self.theta = (self.theta + result.step).detach()
            self.version += 1
        remember()
        diag['status'] = 'committed' if result.accepted else 'rejected'
        return diag, result.step

    def state_dict(self):
        return {'algorithm': 'anchored', 'version': self.version, 'names': list(self.layout.names),
                'shapes': [list(s) for s in self.layout.shapes], 'theta': self.theta.detach().cpu(),
                'trajectory_memory': self.memory.state_dict()}

    def _actor_state(self, state):
        if (state.get('algorithm') != 'anchored' or state.get('names') != list(self.layout.names)
                or state.get('shapes') != [list(s) for s in self.layout.shapes]):
            raise ValueError('anchored Planner checkpoint layout does not match execution')
        theta, version = state['theta'], state['version']
        if (not isinstance(theta, torch.Tensor) or theta.shape != self.theta.shape or theta.dtype != self.theta.dtype
                or not bool(theta.isfinite().all()) or type(version) is not int or version < 0):
            raise ValueError('invalid anchored Planner state')
        return theta.detach().to(self.theta), version

    def load_frozen_state_dict(self, state):
        self.theta, self.version = self._actor_state(state)
        self._pending.clear()

    def load_state_dict(self, state):
        if set(state) != {'algorithm', 'version', 'names', 'shapes', 'theta', 'trajectory_memory'}:
            raise ValueError('online anchored Planner requires only trajectory memory, not legacy command buckets')
        theta, version = self._actor_state(state)
        spec = self.rollout.spec
        shapes = ((spec.history_length, spec.obs_dim), (spec.history_length, spec.action_dim),
                  (spec.history_length,), (spec.command_dim,), (spec.prediction_horizon, spec.obs_dim))
        self.memory.restore(state['trajectory_memory'], theta, sample_shapes=shapes, dtype=self.rollout.dtype)
        self.theta, self.version = theta, version
        self._pending.clear()
