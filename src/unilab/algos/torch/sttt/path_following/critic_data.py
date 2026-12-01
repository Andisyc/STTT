"""Join executed intervals to causal policy inputs; archive frozen-policy simulation evidence."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch

from unilab.algos.torch.sttt.path_following.critic_capture import validate_trigger
from unilab.algos.torch.sttt.path_following.reference import pose_identity
from unilab.algos.torch.sttt.path_following.trajectory import MeasuredTrajectory, PathState, ReferenceTrajectory, TrajectoryConfig
from unilab.algos.torch.sttt.pose_data import PoseRuntimeUpdate


@dataclass(frozen=True, eq=False)
class CriticQuery:
    observation_history: torch.Tensor
    action_history: torch.Tensor  # Actual Tracker query (SOURCE order), including its reset convention.
    history_valid_mask: torch.Tensor
    command: torch.Tensor
    ego_motion: torch.Tensor
    ego_valid: torch.Tensor
    ego_age_s: torch.Tensor
    previous_env_actions: torch.Tensor  # WM encoder history, including its first-slot reset mask.


@dataclass(frozen=True, eq=False)
class RealCriticSample:
    current: CriticQuery
    next: CriticQuery
    path: PathState
    next_path: PathState
    env_action: torch.Tensor
    sequence_id: int
    transition_id: int
    start_ns: int
    end_ns: int
    tracking_epoch: int
    frame_id: str


def _owned_path(state: PathState) -> PathState:
    # The fixed polyline is shared. Neither endpoint tensor belongs to the live progress cache.
    return PathState(state.reference, state.pose.detach().clone(), state.progress.detach().clone())


class AlignedCriticData:
    """Two ordered streams: a delayed pose interval may arrive before *or* after query t+1."""

    def __init__(self, capacity: int, history_length: int):
        self.capacity = capacity
        self.ego = deque(maxlen=history_length)
        self.queries: OrderedDict[int, tuple[Any, CriticQuery]] = OrderedDict()
        self.labels: OrderedDict[int, tuple[Any, PathState, PathState]] = OrderedDict()
        self.watermark = -1

    def reset(self) -> None:
        self.ego.clear()
        self.queries.clear()
        self.labels.clear()
        self.watermark = -1

    def query(self, transition_id, clock, owned, ego, source_to_env) -> RealCriticSample | None:
        """Called at act, before post-step receipts. ``owned`` is the control owner's private copy."""
        obs, actions, valid = owned.observation_history, owned.action_history, owned.history_valid_mask
        self.ego.append(ego)
        history = obs.shape[1]
        motion = np.zeros((1, history, 3), np.float32)
        mask = np.zeros((1, history, 1), bool)
        ages = np.zeros((1, history, 1), np.float32)
        for index, (delta, ok, age) in enumerate(self.ego, start=history-len(self.ego)):
            motion[0, index], mask[0, index, 0], ages[0, index, 0] = delta, ok, age
        previous_valid = torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1]), dim=1)
        env_history = source_to_env(actions).masked_fill(~(valid & previous_valid).unsqueeze(-1), 0.)
        item = CriticQuery(obs, actions, valid, owned.command, obs.new_tensor(motion),
                           torch.as_tensor(mask, device=obs.device), obs.new_tensor(ages), env_history)
        self.queries[transition_id] = clock, item
        # Keep capacity pending transitions plus the one actual successor query.
        if len(self.queries) > self.capacity + 1:
            expired, _ = self.queries.popitem(last=False)
            self.labels.pop(expired, None)
        return self._pair(transition_id - 1)

    def aligned(self, update: PoseRuntimeUpdate, reference: MeasuredTrajectory, records, *, require_truth: bool):
        identity = reference.sequence_id, reference.tracking_epoch, reference.frame_id
        if update.invalidated or update.status == 'lost' or (update.sequence_id, update.tracking_epoch) != identity[:2]:
            raise ValueError('critic alignment changed localization identity')
        for interval in update.aligned:
            control, start, end = interval.control, interval.start_pose, interval.end_pose
            key = control.transition_id
            if key <= self.watermark:
                continue
            self.watermark = key
            if key not in self.queries or key not in records:
                continue
            record = records[key]
            if not np.array_equal(control.action.astype(record['action'].dtype, copy=False), record['action']) or not np.allclose(
                    control.command, record['command'][:3], rtol=0., atol=1e-7):
                raise ValueError('critic pose labels disagree with the executed control')
            if (pose_identity(start) != identity or pose_identity(end) != identity or not start.valid or not end.valid
                    or (start.timestamp_ns, end.timestamp_ns) != (control.start_ns, control.end_ns)):
                raise ValueError('critic interval does not match the reference identity and clock')
            # The collector has already projected both accepted endpoints, in chronological order.
            # A late interval ignored by that owner must not move the live progress backwards.
            first, last = reference.cached_state(control.start_ns), reference.cached_state(control.end_ns)
            if first is None or last is None:
                continue
            if require_truth and (identity[2] != 'world' or any(
                pose.source_timestamps_ns != (pose.timestamp_ns, pose.timestamp_ns) for pose in (start, end)
            )):
                raise ValueError('offline critic labels require direct simulation ground truth, not odometry/interpolation')
            self.labels[key] = interval, _owned_path(first), _owned_path(last)
            sample = self._pair(key)
            if sample is not None:
                yield sample

    def _pair(self, key: int) -> RealCriticSample | None:
        if key not in self.labels or key not in self.queries or key + 1 not in self.queries:
            return None
        interval, path, next_path = self.labels.pop(key)
        clock, current = self.queries.pop(key)
        next_clock, following = self.queries[key + 1]
        c = interval.control
        if ((clock.sequence_id, clock.timestamp_ns, next_clock.sequence_id, next_clock.timestamp_ns)
                != (c.sequence_id, c.start_ns, c.sequence_id, c.end_ns)):
            raise ValueError('critic successor query is not on the executed interval clock')
        return RealCriticSample(current, following, path, next_path, current.command.new_tensor(c.action)[None],
                                c.sequence_id, key, c.start_ns, c.end_ns, interval.start_pose.tracking_epoch,
                                interval.start_pose.frame_id)


@dataclass(frozen=True)
class CriticEpisode:
    episode_id: str
    wm_checkpoint_sha256: str
    policy_checkpoint_sha256: str
    pose_source: str
    outcome: str
    samples: tuple[RealCriticSample, ...]
    wm_updates: int
    planner_updates: int
    provenance: dict[str, Any]


_OUTCOMES = {'recording_cut', 'terminated', 'timeout', 'done_unknown', 'localization_failure', 'runtime_error', 'reset',
             'trigger_missed'}
_FORMAT = 'sttt_closed_loop_critic_episode_v1'


def _episode_id(policy_sha: str, case: dict) -> str:
    encoded = json.dumps([policy_sha, case], sort_keys=True, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def episode_family_id(episode: CriticEpisode) -> str:
    """Group all command/reference variants of one frozen policy's physical reset, including v1 captures."""
    case = episode.provenance
    source = {key: case[key] for key in ('task', 'sim_backend', 'env', 'ctrl_dt', 'torch_seed', 'episode_index')}
    source['training_seed'] = case.get('training_seed')
    return _episode_id(episode.policy_checkpoint_sha256, source)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in '0123456789abcdef' for ch in value)


def _validate_program(program: Any) -> None:
    if (not isinstance(program, dict) or program.get('branch') not in ('continue_turn', 'reduce_turn')
            or type(program.get('decision_step')) is not int or program['decision_step'] < 0):
        raise ValueError('invalid critic capture_program branch or decision_step')
    if 'trigger' in program:
        validate_trigger(program['trigger'], program.get('approach_start_step'), program['decision_step'],
                         program.get('near_line_m'), program.get('yaw_rate_rad_s'))


def _validate_receipt(program: dict, receipt: Any) -> None:
    trigger = program.get('trigger')
    first, last = ((program['decision_step'], program['decision_step']) if trigger is None else
                   (trigger['first_step'], trigger['last_step']))
    if (not isinstance(receipt, dict) or receipt.keys() != {'origin_id', 'branch', 'decision_transition_id'}
            or not _is_sha256(receipt['origin_id']) or receipt['branch'] != program['branch']
            or type(receipt['decision_transition_id']) is not int
            or not first <= receipt['decision_transition_id'] <= last):
        raise ValueError('invalid critic_branch receipt for the immutable capture_program')


def _validate_source(raw: dict) -> None:
    for name in ('policy_checkpoint_sha256', 'wm_checkpoint_sha256'):
        if not _is_sha256(raw[name]):
            raise ValueError(f'invalid critic episode {name}')
    case = dict(raw['provenance'])
    events = case.pop('payload_events')
    if 'capture_program' in case:
        _validate_program(case['capture_program'])
        if 'critic_branch' not in case:
            raise ValueError(f"critic capture ended before the fork ({raw['outcome']}): missing critic_branch receipt")
        _validate_receipt(case['capture_program'], case.pop('critic_branch'))
    if raw['outcome'] == 'trigger_missed':
        raise ValueError('missed critic trigger is not a trainable episode')
    if 'critic_branch' in case:
        raise ValueError('critic_branch receipt requires a capture_program')
    if (case['task'] != 'G1WalkFlat' or case['sim_backend'] != 'mujoco'
            or case['behavior'] != 'frozen_checkpoint_planner_tracker' or case['action_frame'] != 'executed_env_input'
            or type(case['torch_seed']) is not int or type(case['episode_index']) is not int or case['episode_index'] < 0
            or not isinstance(case['env'], dict) or not isinstance(case['trajectory'], dict)
            or not np.isfinite(case['ctrl_dt']) or case['ctrl_dt'] <= 0
            or _episode_id(raw['policy_checkpoint_sha256'], case) != raw['episode_id']):
        raise ValueError('invalid closed-loop episode source or split identity')
    last = -1
    for event in events:
        index, active, mass = event['transition_id'], event['active'], event['added_mass_kg']
        if (type(index) is not int or index <= last or type(active) is not bool or not np.isfinite(mass)
                or mass < 0 or active != (mass > 0)):
            raise ValueError('invalid executed payload event')
        last = index


def _query_dict(query: CriticQuery) -> dict[str, torch.Tensor]:
    return {f.name: getattr(query, f.name).detach().cpu() for f in fields(query)}


class CriticEpisodeWriter:
    """Keep only a small chunk in memory. The final manifest marks a complete recording."""

    def __init__(self, path: Path, *, wm_checkpoint_sha256: str, policy_checkpoint_sha256: str,
                 provenance: dict[str, Any], episode_index: int):
        if 'critic_branch' in provenance or 'payload_events' in provenance:
            raise ValueError('critic_branch and payload_events must be recorded by the writer, not supplied as provenance')
        case = {**deepcopy(provenance), 'episode_index': episode_index}
        if 'capture_program' in case:
            _validate_program(case['capture_program'])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.archive = ZipFile(path, 'x', allowZip64=True)
        self.rows: list[dict] = []
        self.chunks = 0
        self.reference: ReferenceTrajectory | None = None
        self.last_payload: tuple[bool, float] | None = None
        self.payload_available: bool | None = None
        self.metadata = dict(episode_id=_episode_id(policy_checkpoint_sha256, case), wm_checkpoint_sha256=wm_checkpoint_sha256,
                             policy_checkpoint_sha256=policy_checkpoint_sha256, pose_source='simulation',
                             wm_updates=0, planner_updates=0, provenance={**case, 'payload_events': []})

    def set_branch_receipt(self, origin_id: str, branch: str, decision_transition_id: int) -> None:
        case = self.metadata['provenance']
        if 'capture_program' not in case:
            raise ValueError('critic_branch receipt requires a capture_program')
        if 'critic_branch' in case:
            raise ValueError('critic_branch receipt already recorded')
        receipt = dict(origin_id=origin_id, branch=branch, decision_transition_id=decision_transition_id)
        _validate_receipt(case['capture_program'], receipt)
        case['critic_branch'] = receipt

    def payload(self, transition_id: int, info: dict) -> None:
        active_key, mass_key = 'runtime_payload_active', 'runtime_payload_added_mass_kg'
        available = active_key in info and mass_key in info
        if ((active_key in info) != (mass_key in info)
                or self.payload_available is not None and self.payload_available != available):
            raise ValueError('inconsistent simulation payload truth fields')
        self.payload_available = available
        if not available:
            return
        active, mass = np.asarray(info[active_key]).item(), float(np.asarray(info[mass_key]).item())
        if active not in (0, 1) or not np.isfinite(mass) or mass < 0:
            raise ValueError('invalid payload measurement')
        value = bool(active), mass
        if value != self.last_payload:
            self.metadata['provenance']['payload_events'].append(dict(transition_id=transition_id,
                                                                      active=value[0], added_mass_kg=mass))
            self.last_payload = value

    def _save(self, name: str, data: Any) -> None:
        buffer = BytesIO()
        torch.save(data, buffer)
        self.archive.writestr(name, buffer.getbuffer())

    def append(self, row: RealCriticSample) -> None:
        reference = row.path.reference
        if self.reference is None:
            self._save('reference.pt', dict(xy=reference.xy.cpu(), speed=reference.speed.cpu(),
                                           config=asdict(reference.config), command_bounds=reference.command_bounds))
            self.reference = reference
        if row.next_path.reference is not self.reference or reference is not self.reference:
            raise ValueError('one critic episode must use one fixed path')
        self.rows.append(dict(current=_query_dict(row.current), next=_query_dict(row.next),
                              path=(row.path.pose.cpu(), row.path.progress.cpu()),
                              next_path=(row.next_path.pose.cpu(), row.next_path.progress.cpu()),
                              env_action=row.env_action.cpu(), sequence_id=row.sequence_id, transition_id=row.transition_id,
                              start_ns=row.start_ns, end_ns=row.end_ns, tracking_epoch=row.tracking_epoch, frame_id=row.frame_id))
        if len(self.rows) == 64:
            self._flush()

    def _flush(self) -> None:
        if self.rows:
            self._save(f'chunk_{self.chunks}.pt', self.rows)
            self.chunks += 1
            self.rows.clear()

    def finish(self, outcome: str) -> None:
        try:
            if outcome not in _OUTCOMES:
                raise ValueError('unsupported critic episode outcome')
            self._flush()
            self.archive.writestr('manifest.json', json.dumps(dict(format=_FORMAT, chunks=self.chunks,
                                    outcome=outcome, **self.metadata), allow_nan=False))
            case = self.metadata['provenance']
            # Keep the original failure from act()/on_env_step(); loading this incomplete capture still fails.
            if outcome == 'trigger_missed' and ('trigger' not in case.get('capture_program', {}) or 'critic_branch' in case):
                raise ValueError('trigger_missed requires an unmatched dynamic critic trigger')
            if ('capture_program' in case and 'critic_branch' not in case
                    and outcome not in ('runtime_error', 'localization_failure', 'trigger_missed')):
                raise ValueError(f'critic capture ended before the fork ({outcome}): missing critic_branch receipt')
        finally:
            self.archive.close()


def load_critic_episode(path: str | Path) -> CriticEpisode:
    """Read only primitive metadata and weights-only CPU tensors from an entire episode."""
    with ZipFile(path) as archive:
        raw = json.loads(archive.read('manifest.json'))
        if (raw.pop('format') != _FORMAT or raw['pose_source'] != 'simulation' or raw['outcome'] not in _OUTCOMES
                or raw['wm_updates'] != 0 or raw['planner_updates'] != 0):
            raise ValueError('critic training requires frozen-policy closed-loop simulation episodes')
        _validate_source(raw)
        count = raw.pop('chunks')
        if type(count) is not int or count < 0:
            raise ValueError('invalid critic episode chunk count')

        def load(name):
            return torch.load(BytesIO(archive.read(name)), weights_only=True, map_location='cpu')

        samples = []
        if count:
            geometry = load('reference.pt')
            geometry['config'] = TrajectoryConfig(**geometry['config'])
            reference = ReferenceTrajectory(**geometry)
            for i in range(count):
                for row in load(f'chunk_{i}.pt'):
                    for key in ('current', 'next'):
                        row[key] = CriticQuery(**row[key])
                    for key in ('path', 'next_path'):
                        row[key] = PathState(reference, *row[key])
                    sample = RealCriticSample(**row)
                    if (sample.frame_id != 'world' or sample.end_ns <= sample.start_ns
                            or samples and (sample.sequence_id != samples[-1].sequence_id
                            or sample.tracking_epoch != samples[-1].tracking_epoch
                            or sample.transition_id <= samples[-1].transition_id or sample.start_ns < samples[-1].end_ns)):
                        raise ValueError('critic recording must be a monotone simulation episode')
                    samples.append(sample)
    return CriticEpisode(samples=tuple(samples), **raw)
