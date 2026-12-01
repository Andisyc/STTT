"""Build the fixed supplemental capture configs from a previous paired evaluation, without I/O."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path

from unilab.algos.torch.sttt.world_model.planner_online import PlannerOnlineConfig

from .contract import _integer
from .critic_capture import SourceCommandBounds
from .evaluation import _capture_variants
from .evaluation_metrics import PathFollowingThresholds

_SCENARIOS = ('left_slow', 'left_fast', 'right_slow', 'right_fast')
_SEED_LIMIT = 2**32


def _seed(value: int) -> int:
    seed = _integer(value, 'seed')
    if seed >= _SEED_LIMIT:
        raise ValueError('seed must fit the evaluator uint32 range')
    return seed


def _validate_base(base: dict, cases: Mapping[str, dict], horizon: int) -> None:
    required = {'output_dir', 'policy_checkpoint', 'profile_path', 'response_checkpoint', 'pose_source', 'device',
                'modes', 'conditions', 'seeds', 'duration_s', 'source_overrides', 'thresholds', 'world_model_checkpoint',
                'planner_learning', 'capture_critic_episodes', 'critic_capture'}
    optional = {'critic_checkpoint_path', 'horizon_scan_steps'}
    extra = set(base) - required - optional
    if not required <= base.keys() or extra not in (set(), {'latent_learning', 'pretrained_actor_checkpoint'}):
        raise ValueError('expected the complete resolved Planner evaluation_config, not playback_config or a summary')
    if (base['modes'] != ['planner_wm_frozen'] or base['conditions'] != ['clean'] or base['pose_source'] != 'simulation'
            or base['capture_critic_episodes'] is not True or not isinstance(base['critic_capture'], dict)):
        raise ValueError('the base must be a clean frozen paired simulation capture')
    for key in ('output_dir', 'policy_checkpoint', 'world_model_checkpoint', 'device'):
        if not isinstance(base[key], str) or not base[key].strip():
            raise ValueError(f'base requires explicit {key}')
    if base['profile_path'] is not None and not (isinstance(base['profile_path'], str) and base['profile_path'].strip()):
        raise ValueError('profile_path must specify the original profile or be null for the embedded profile')
    if not isinstance(base['source_overrides'], list) or not all(isinstance(x, str) for x in base['source_overrides']):
        raise ValueError('source_overrides must contain the original Hydra overrides')
    scan = base.get('horizon_scan_steps', [])
    if not isinstance(scan, list) or any(type(x) is not int or x < 1 for x in scan) or len(scan) != len(set(scan)):
        raise ValueError('horizon_scan_steps must contain unique positive integers')
    PathFollowingThresholds(**base['thresholds'])
    learning = base['planner_learning']
    if not isinstance(learning, dict) or set(learning) != {'online'} or not isinstance(learning['online'], dict):
        raise ValueError('planner_learning requires the original online settings')
    planner = PlannerOnlineConfig.from_mapping(learning['online'])
    if planner.trajectory.kind != 'straight':
        raise ValueError('paired capture requires the original straight reference')

    program = base['critic_capture']
    _capture_variants(program)
    if program['return_horizon_steps'] != horizon:
        raise ValueError('requested horizon differs from the original measured return horizon')
    if set(cases) != set(_SCENARIOS):
        raise ValueError(f'expected exactly the four capture scenarios {_SCENARIOS}')
    _capture_variants(dict(program, cases=[cases[name] for name in _SCENARIOS]))
    # Embedded bounds are resolved against the real policy by the evaluator. Never invent them here.
    supplied = program.get('source_command_bounds')
    if supplied is not None:
        digest = supplied.get('policy_sha256') if isinstance(supplied, dict) else None
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('source_command_bounds require the original policy SHA256')
        vx, vy, yaw = SourceCommandBounds.resolve(supplied, {}, digest).ranges
        if (not vx[0] <= planner.trajectory.speed_m_s <= vx[1] or not vy[0] <= 0 <= vy[1]
                or not yaw[0] <= 0 <= yaw[1] or any(not yaw[0] <= case['yaw_rate_rad_s'] <= yaw[1]
                                                    for case in (*program['cases'], *cases.values()))):
            raise ValueError('capture command exceeds the original source_command_bounds')


SUPPLEMENT_DIR = 'supplement_v2'


def measured_fork_batch(config: dict, scenario: str, criteria: Mapping, ctrl_dt: float, output: Path) -> dict:
    """Bind the preregistered state strata to one fixed-seed batch, without changing the intervention."""
    batch = deepcopy(config)
    program = batch['critic_capture']
    case, = program['cases']
    # Half a second either side of the exemplar, clipped so at least one approach command precedes the fork.
    radius = max(1, round(.5 / ctrl_dt))
    step = case['decision_step']
    trigger = {k: criteria[k] for k in ('lateral_band_m', 'crossing_deadband_m', 'slow_max_m_s', 'fast_min_m_s')}
    program['trigger'] = dict(trigger, scenario=scenario,
                              first_step=max(case['approach_start_step'] + 1, step - radius),
                              last_step=step + radius)
    _capture_variants(program)
    batch['output_dir'] = str(output)
    required = program['trigger']['last_step'] + program['return_horizon_steps'] + 1
    batch['duration_s'] = max(batch['duration_s'], required * ctrl_dt)
    return batch


def make_capture_batches(base_cfg: dict, cases: Mapping[str, dict], used_seeds: Iterable[int],
                         split_root: str | Path, ctrl_dt: float, horizon: int, *, criteria: Mapping) -> dict[str, dict]:
    """Return eight independent evaluator configs; relative asset paths retain repo-root semantics.

    ``used_seeds`` is the union of all previous train and validation seeds. Scenario names
    identify the requested approaches; only measured forks can establish their actual class.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError('horizon must be a positive integer control-step count')
    _validate_base(base_cfg, cases, horizon)
    duration = base_cfg['duration_s']
    for value in (duration, ctrl_dt):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError('duration_s and ctrl_dt must be positive and finite')
    ticks = round(duration / ctrl_dt)
    if ticks < 1 or not math.isclose(ticks * ctrl_dt, duration, rel_tol=0, abs_tol=1e-9):
        raise ValueError('original duration_s must be an integer number of control ticks')
    used = {_seed(seed) for seed in used_seeds}
    old = base_cfg['seeds']
    if not isinstance(old, list) or not old or len({_seed(s) for s in old}) != len(old) or not used.issuperset(old):
        raise ValueError('base seeds must be unique and included in used_seeds')
    if _SEED_LIMIT - len(used) < 2 * 2 * len(_SCENARIOS):
        raise ValueError('not enough distinct unused uint32 seeds for the fixed batch')
    fresh = (seed for seed in range(_SEED_LIMIT) if seed not in used)
    batches = {}
    for split in ('train', 'validation'):
        for name in _SCENARIOS:
            # Configs are copied by measured_fork_batch; nothing in the old plan is overwritten.
            cfg = {**base_cfg, 'seeds': [next(fresh), next(fresh)],
                   'critic_capture': dict(base_cfg['critic_capture'], cases=[cases[name]])}
            batches[f'{split}/{name}'] = measured_fork_batch(
                cfg, name, criteria, ctrl_dt, Path(split_root) / split / SUPPLEMENT_DIR / name)
    return batches
