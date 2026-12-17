"""Planner-only state for measured-window calibration; no WM optimizer or replay of dynamics."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import torch

from unilab.algos.torch.sttt.geometry import wrap_to_pi
from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples, window_samples
from .command_planner_step import FunctionalPlannerReference, select_step
from .lex_memory import LexMemory
from .lex_online import lex_batch, whole_window
from .mir_screen import select_mir_history
from .trajectory_memory import TrajectoryClip, TrajectoryMemory, _fractions, current_motion_predictor, segment_tolerances
from .trajectory_objective import prepare_guard, prepare_history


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


def _on_target(errors, limits, cfg):
    active = errors.new_tensor(cfg.axis_weights) > 0
    return bool((errors.abs()[:, active] <= limits[:, active]).all()) and (not cfg.on_target_check_batch_sum or
        bool((errors.sum(0).abs()[active] <= errors.new_tensor(cfg.tracking_tolerances)[active]).all()))


class AnchoredPlanner:
    def __init__(self, layout, theta, config, rollout, *, member_rollouts=()):
        self.layout, self.theta, self.config, self.rollout = layout, theta.detach(), config, rollout
        self.member_rollouts = tuple(member_rollouts) or (rollout,)
        self.version = 0
        self.lexicographic = getattr(config, 'planner_solver_mode', 'legacy') == 'lexicographic'
        if self.lexicographic:
            self.memory = LexMemory(config.trajectory_capacity)
            self.nominal_theta = self.theta  # Immutable initial adapter: actual A and zero B.
        else:
            self.memory = TrajectoryMemory(config)
        self.reference = FunctionalPlannerReference(rollout.policy, rollout.spec, layout)
        self._pending = []  # Real windows from one uninterrupted execution of theta; never replay across episodes.

    def process(self, window, seed, parameters, processed_count, *, prefit_x=None):
        cfg = self.config
        def pool_ids():
            return [(*clip.identity, clip.version) for clip in self.memory.clips]

        diag = {'algorithm': 'anchored', 'segments': [list(s) for s in window.segments],
                'planner_batch_windows': cfg.planner_batch_windows, 'planner_solve_s': None,
                'segmented_Jd': [], 'segmented_error': []}
        if self.lexicographic:
            diag.update(planner_solver_mode='lexicographic', memory_kind='lex_best')
        else:
            diag.update(memory_kind='trajectory_replay_v2', trajectory_written=False,
                        trajectory_pool_size=len(self.memory.clips), trajectory_pool_ids=pool_ids(),
                        trajectory_evicted_ids=[], trajectory_replay_ids=[])

        def skip(status):
            diag['status'] = status
            return diag, torch.zeros_like(self.theta)

        if processed_count <= cfg.warmup_windows:
            return skip('warmup')
        if window.actor_version != self.version:
            self._pending.clear()
            return skip('stale')
        if self.lexicographic:
            if window.start_pose.tracking_epoch != window.end_pose.tracking_epoch:
                self._pending.clear()
                return skip('tracking_epoch_changed')
            window = whole_window(window)
            diag.update(segments=[list(window.segments[0])], segment_targets=window.segment_targets.tolist(),
                        segment_measured=window.segment_measured.tolist())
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
        prefit_error = (abs(prefit_x - float(window.measured_delta[0]))
                        if cfg.wm_prefit_x_tolerance_m is not None else None)
        self._pending.append((window, seed, error, prefit_error))
        diag['batch_window_ids'] = [item[0].window_id for item in self._pending]
        if len(self._pending) < cfg.planner_batch_windows:
            return skip('collecting')
        group, self._pending = self._pending, []
        windows = [entry[0] for entry in group]
        first_seed = group[0][1]
        errors = torch.cat([entry[2] for entry in group])
        if self.lexicographic:
            started = perf_counter()
            endpoints = None
            if cfg.lex_recovery == 'none':
                j = _member_tangents(self.member_rollouts, windows, parameters, first_seed, self.theta)
            else:
                member, = self.member_rollouts
                rows, j = member.linearize_anchored_windows(windows, parameters=parameters,
                    generator=torch.Generator(device=member.device).manual_seed(first_seed), recovery=cfg.lex_recovery)
                endpoints = rows[12:]
            step = lex_batch(self, windows, parameters, first_seed, errors, j, diag, endpoints=endpoints)
            diag['planner_solve_s'] = perf_counter() - started
            if bool(step.any()):
                self.theta = (self.theta + step).detach()
                self.version += 1
                diag['status'] = 'committed'
            else:
                diag['status'] = 'rejected'
            return diag, step
        limits = torch.cat([segment_tolerances(w, cfg, self.theta) for w in windows])
        clip = TrajectoryClip.from_windows(windows, first_seed, cfg)
        if cfg.history_objective_mode == 'short_transport':
            slot = self.memory.refresh_slot(clip) if clip is not None else None
            old = self.memory.clips[slot] if slot is not None else None
            diag['prior_matching_clip'] = None if old is None else [*old.identity, old.version]
            diag['batch_first_measured_error'] = group[0][2].tolist()
        if cfg.wm_prefit_x_tolerance_m is not None:
            mean_error = sum(entry[3] for entry in group) / len(group)
            diag['wm_prefit_x_mae_m'] = mean_error
            if not mean_error <= cfg.wm_prefit_x_tolerance_m:
                return skip('wm_prefit_unreliable')
        guard = cfg.history_objective_mode == 'nullspace_rls'
        on_target = _on_target(errors, limits, cfg)
        started = perf_counter()
        if not on_target or (guard and clip is not None):
            j = _member_tangents(self.member_rollouts, windows, parameters, first_seed, self.theta)
            if guard and clip is not None:
                clip = replace(clip, guard_jacobian=j.detach())

        def remember():
            if clip is not None:
                diag['trajectory_written'] = self.memory.consider(clip)
                before = diag['trajectory_pool_ids']
                after = pool_ids()
                diag.update(trajectory_pool_ids=after, trajectory_evicted_ids=[key for key in before if key not in after])
                diag['trajectory_pool_size'] = len(self.memory.clips)

        if on_target:
            remember()
            return skip('on_target')

        current = PlannerSamples.cat(window_samples(w) for w in windows)
        if guard:
            selected = tuple(enumerate(self.memory.clips))
        elif cfg.history_objective_mode == 'anchors_only':
            selected = ()
        elif cfg.trajectory_sampling == 'mir_planner':
            t0 = perf_counter()
            selected, scores = select_mir_history(self.memory, clip, first_seed, self.theta, errors.flatten(),
                                                  j, current, self.reference, cfg)
            diag.update(mir_scores=scores, mir_screen_s=perf_counter() - t0)
        else:
            selected = self.memory.sample(clip, first_seed)
        diag['trajectory_replay_ids'] = [(*sample.identity, sample.version) for _, sample in selected]
        if guard:
            history = prepare_guard(self.memory.clips, self.theta, cfg)
        else:
            history = prepare_history(self.memory, self.rollout, self.layout, parameters, self.theta, cfg,
                                      selected=selected, member_rollouts=self.member_rollouts,
                                      member_offset=processed_count // cfg.planner_batch_windows)
        evaluator = (_paired_evaluator(self.member_rollouts, current_motion_predictor(windows, first_seed, clip),
                                       self.layout, parameters, self.theta) if j.ndim == 3 else None)
        forward_guard = None
        if cfg.forward_stall_guard:
            forward_guard = (self.theta.new_tensor([row[0] for w in windows for row in w.segment_targets]),
                             self.theta.new_tensor([row[0] for w in windows for row in w.segment_measured]),
                             torch.cat([_fractions(w, self.theta) for w in windows]))
        result = select_step(self.theta, errors.flatten(), j, current,
            self.reference, history=history, window_count=len(group), axis_weights=cfg.axis_weights,
            cg_iters=cfg.cg_iters, keep_weight=cfg.reference_weight, gamma=cfg.step_ridge, current_limit=cfg.reference_limit,
            max_backtracks=cfg.max_backtracks, candidate_evaluator=evaluator, forward_guard=forward_guard)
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
        actor = {'algorithm': 'anchored', 'version': self.version, 'names': list(self.layout.names),
                 'shapes': [list(s) for s in self.layout.shapes], 'theta': self.theta.detach().cpu()}
        if self.lexicographic:
            return dict(actor, lex_memory=self.memory.state_dict(), nominal_theta=self.nominal_theta.detach().cpu())
        return dict(actor, trajectory_memory=self.memory.state_dict())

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
        if self.lexicographic:
            if set(state) != {'algorithm', 'version', 'names', 'shapes', 'theta', 'lex_memory', 'nominal_theta'}:
                raise ValueError('online lexicographic Planner requires measured slot memory and nominal adapter')
            theta, version = self._actor_state(state)
            nominal, _ = self._actor_state(dict(state, theta=state['nominal_theta']))
            self.memory.load_state_dict(state['lex_memory'], device=theta.device)
            self.theta, self.version, self.nominal_theta = theta, version, nominal
            self._pending.clear()
            return
        if set(state) != {'algorithm', 'version', 'names', 'shapes', 'theta', 'trajectory_memory'}:
            raise ValueError('online anchored Planner requires only trajectory memory, not legacy command buckets')
        theta, version = self._actor_state(state)
        spec = self.rollout.spec
        shapes = ((spec.history_length, spec.obs_dim), (spec.history_length, spec.action_dim),
                  (spec.history_length,), (spec.command_dim,), (spec.prediction_horizon, spec.obs_dim))
        self.memory.restore(state['trajectory_memory'], theta, sample_shapes=shapes, dtype=self.rollout.dtype)
        self.theta, self.version = theta, version
        self._pending.clear()
