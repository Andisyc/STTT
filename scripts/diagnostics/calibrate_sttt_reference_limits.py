"""Calibrate v26 limits from nominal captures and previously accepted recorded planner updates only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.distill import load_fada_policy_checkpoint
from unilab.algos.torch.distill.fada.frozen_tracker import checkpoint_digest
from unilab.algos.torch.distill.fada.runtime_policy import get_fada_runtime_spec, invoke_fada_planner
from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters, inject_planner_lora
from unilab.algos.torch.sttt.world_model.nominal_data import inspect_nominal_capture


def histories(start, following):
    return torch.cat((start, following)).unfold(0, len(start), 1).movedim(-1, 1)


def queries(sample):
    h, b = sample['history'], sample['batch']
    obs = histories(h['observation_history'][0], b['observations'][0, 1:-1])
    act = histories(h['action_history'][0], b['source_actions'][0, :-1])
    mask = h['history_valid_mask'][0]
    return obs, act, b['commands'][0], histories(mask, mask.new_ones(len(obs)-1))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--v24-run', type=Path, required=True, help='Directory with both lap checkpoints and sttt.windows.jsonl')
    parser.add_argument('--paired', type=Path, required=True, nargs='+', help='08_paired final checkpoint(s)')
    parser.add_argument('--capture', type=Path, nargs='+', help='Nominal episode directories containing capture.json and sequence_*.npz')
    parser.add_argument('--nominal-references', type=Path, help='Direct reference NPZ from capture_gerono_nominal_references.py')
    parser.add_argument('--physical-floors', type=float, nargs=5, metavar=('GYRO_RAD_S','GRAVITY_G','JOINT_RAD','JOINT_RAD_S','PHASE_UNIT'), help='Explicit strictly positive resolution floors, before recorded preprocessing')
    parser.add_argument('--output', type=Path, help='OmegaConf YAML for the runtime; requires validated nominal data and floors')
    args = parser.parse_args()
    nominal = bool(args.capture or args.nominal_references)
    if args.capture and args.nominal_references:
        parser.error('choose one nominal calibration source')
    if args.output and (not nominal or not args.physical_floors):
        parser.error('--output requires a nominal capture and --physical-floors; no fallback normalization')
    if nominal != bool(args.physical_floors):
        parser.error('provide both nominal evidence and physical floors, or neither for raw evidence only')
    torch.set_num_threads(1)
    digest = checkpoint_digest(args.policy)
    policy = load_fada_policy_checkpoint(args.policy, device='cpu').policy.eval()
    spec = get_fada_runtime_spec(policy)
    if spec.family != 'legacy' or (spec.obs_dim, spec.prediction_horizon) != (66, 6):
        raise ValueError('expected the 66-channel legacy six-frame policy')

    def predict(query):
        return invoke_fada_planner(policy, spec, *query)

    pool, theta, clips = {}, {}, {}
    for path in [args.v24_run/'sttt_lap1.pt', args.v24_run/'sttt_lap2.pt']:
        x = load(path)
        if x['contract']['source']['checkpoint_sha256'] != digest:
            raise ValueError(f'wrong policy: {path}')
        solver = x['solver']
        theta[solver['version']] = solver['theta']
        for s in x['wm_pool']['samples']:
            theta[s['actor_version']] = s['theta_exec']; pool[tuple(s['window_key'])] = s
        for c in solver['trajectory_memory']['clips']:
            theta[c['version']] = c['theta']; clips[c['identity']] = c
    inject_planner_lora(policy, rank=x['config']['lora_rank'], alpha=x['config']['lora_alpha'])
    params = adapter_parameters(policy)

    def set_theta(flat):
        offset = 0
        for name, shape in zip(solver['names'], solver['shapes'], strict=True):
            param = params[name]
            if list(param.shape) != shape:
                raise ValueError('incompatible planner adapter layout')
            param.copy_(flat[offset:offset+param.numel()].view_as(param)); offset += param.numel()
        if offset != flat.numel():
            raise ValueError('incomplete planner adapter')

    # Version zero is the archived frozen starting policy (LoRA B initialized to zero).
    set_theta(theta[0])
    scales = torch.ones(66, dtype=torch.float64)
    nominal_count = 0
    if nominal:
        floor = torch.tensor(args.physical_floors, dtype=torch.float64)
        if not bool(torch.isfinite(floor).all() and (floor > 0).all()):
            raise ValueError('physical floors must be finite and positive')
        pre = x['contract']['source']['preprocessing']['term_scale']
        floor *= floor.new_tensor([pre['base_ang_vel'], pre['projected_gravity'], pre['dof_pos'], pre['dof_vel'], 1])
        floor = torch.repeat_interleave(floor, torch.tensor([3, 3, 29, 29, 2]))
        total = torch.zeros_like(scales); squares = torch.zeros_like(scales)
        if args.nominal_references:
            with np.load(args.nominal_references, allow_pickle=False) as record:
                identity = dict(policy_sha256=digest, payload_kg=0., gait_hz=1.5, seed=0, route='gerono_reference',
                                laps=1, tracker='original', actor_version=0)
                if any(record[k].item() != v for k, v in identity.items()):
                    raise ValueError('nominal reference provenance differs from deployment')
                frames = torch.from_numpy(record['references'])
                if frames.ndim != 3 or frames.shape[1:] != (6,66) or not frames.isfinite().all():
                    raise ValueError('invalid executed reference frames')
                frames = frames.reshape(-1,66).double()
                total, squares, nominal_count = frames.sum(0), frames.square().sum(0), len(frames)
        for directory in args.capture or ():
            _, reason = inspect_nominal_capture(directory)
            if reason: raise ValueError(f'{directory}: {reason}')
            from unilab.algos.torch.sttt.world_model.sequence_data import _manifest
            root, manifest = _manifest(directory)
            source = manifest['contract']['source']
            if source['checkpoint_sha256'] != digest or source['preprocessing'] != x['contract']['source']['preprocessing']:
                raise ValueError(f'{directory}: nominal source or preprocessing differs from deployed planner')
            for name in manifest['sequences']:
                path = root / name
                with np.load(path, allow_pickle=False) as z:
                    obs, commands = (torch.from_numpy(z[k]) for k in ('observations', 'commands'))
                    if obs.shape != (len(commands)+1, 66): raise ValueError(f'incompatible sequence: {path}')
                    # Unpadded real histories only. The legacy planner consumes observations and commands only.
                    h = spec.history_length
                    if len(commands) < h: continue
                    windows = obs[:-1].unfold(0,h,1).movedim(-1,1)
                    for a in range(0,len(windows),128):
                        future = predict((windows[a:a+128], None, commands[h-1+a:h-1+a+128], None)).double().reshape(-1,66)
                        total += future.sum(0); squares += future.square().sum(0); nominal_count += len(future)
        if not nominal_count: raise ValueError('no complete nominal planner histories')
        scales = ((squares / nominal_count - (total / nominal_count).square()).clamp_min(0).sqrt()).maximum(floor)

    steps, slots, complete = [], [], {}
    for (seq, first), clip in sorted(clips.items()):
        samples = [pool.get((seq, first+i)) for i in range(4)]
        if any(s is None or s['actor_version'] != clip['version'] for s in samples): continue
        q = tuple(torch.cat(a) for a in zip(*(queries(s) for s in samples), strict=True))
        set_theta(clip['theta']); complete[(seq, first)] = (clip, q, predict(q))
    records = [json.loads(s) for s in (args.v24_run/'sttt.windows.jsonl').read_text().splitlines()]
    for row in records:
        if not row['planner_step_applied'] or row['new_version'] not in theta: continue
        key = (row['sequence_id'], row['window_id']-3)
        if key not in complete: continue
        c,q,old = complete[key]
        if row['old_version'] != c['version'] or row['new_version'] != c['version']+1: continue
        set_theta(theta[row['new_version']]); delta = ((predict(q)-old).double()/scales).square()
        steps.append(delta.mean((1,2)).max().sqrt().item())
        # Re-query earlier, distinct retained clip inputs at the new version; compare to their own execution.
        for (seq, start),(prior, query, ref) in complete.items():
            if seq == key[0] and start < key[1] and prior['version'] < c['version']:
                slots.append(((predict(query)-ref).double()/scales).square().mean().item())
    paired = []
    for path in args.paired:
        p = load(path); s = p['solver']
        if p['contract']['source']['checkpoint_sha256'] != digest or s['names'] != solver['names'] or p['config']['lora_alpha'] != x['config']['lora_alpha']:
            raise ValueError(f'incompatible paired checkpoint: {path}')
        set_theta(s['theta'])
        for slot in s['memory']['slots']:
            data = slot['samples']
            if data:
                q = tuple(data[k] for k in ('observation_history','action_history','command','history_valid_mask'))
                paired.append(((predict(q)-data['reference']).double()/scales).square().mean().item())
    if not steps or not slots: raise ValueError('not enough true consecutive updates and older complete slots')
    def summary(v): return dict(n=len(v), median=float(np.median(v)), p90=float(np.quantile(v,.9)), maximum=max(v))
    evidence = dict(normalized=nominal, nominal_future_frames=nominal_count, complete_40_tick_clips=len(complete), step_rms=summary(steps), historical_slot_mse=summary(slots), paired_partial_slot_mse=paired)
    print(json.dumps(evidence, allow_nan=False))
    if args.output:
        # Initial budgets: 90th percentile of comparable historical changes, not fitted to closed-loop outcomes.
        OmegaConf.save(OmegaConf.create(dict(lex_reference_scales=scales.tolist(), lex_step_limit=evidence['step_rms']['p90'], lex_slot_limit=evidence['historical_slot_mse']['p90'])), args.output)


if __name__ == '__main__':
    main()
