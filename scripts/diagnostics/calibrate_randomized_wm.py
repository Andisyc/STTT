"""Online randomized WM calibration; both models receive the very same physical trajectory."""
import argparse
import hashlib
import json
import sys
import tarfile
from contextlib import ExitStack
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

from unilab.algos.torch.sttt.path_following.command_evaluation import _gerono_configuration, _load_check, _session
from unilab.algos.torch.sttt.path_following.randomized_holdout import fit_matched_forward, measure_holdout, score_holdout
from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig
from unilab.algos.torch.sttt.world_model.randomized_response import fit_response_group
from unilab.training import ensure_registries

SOURCE = Path('outputs/gerono/08_paired/20261205_072235/shift26')
DIGEST = '0cda3a0f29f0e99f89af9940ad377174c168707b49dc599cf2d9589c3eb0446c'


def paired_planner(root):
    """Load the exact paired solver in the pinned provenance bundle, not the current solver defaults."""
    archive = root / SOURCE / 'metrics/08-source-overlay.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('unexpected 08_paired source archive')
    owners = ('path_following.command_memory', 'world_model.command_planner_step',
              'world_model.turn_memory', 'world_model.anchored_online')
    with tarfile.open(archive) as bundle, ExitStack() as scope:
        def contents(path):
            handle = bundle.extractfile(path)
            if handle is None:
                raise ValueError(f'not a regular archived file: {path}')
            with handle:
                return handle.read()
        settings = OmegaConf.create(contents('conf/sttt/planner_command_online.yaml').decode()).online
        for owner in owners:
            name = 'unilab.algos.torch.sttt.' + owner
            path = 'src/' + name.replace('.', '/') + '.py'
            module = ModuleType(name)
            module.__package__ = name.rpartition('.')[0]
            module.__file__ = str(archive) + ':' + path
            scope.enter_context(patch.dict(sys.modules, {name: module}))
            exec(compile(contents(path), module.__file__, 'exec'), module.__dict__)
        original = sys.modules['unilab.algos.torch.sttt.world_model.anchored_online'].AnchoredPlanner

    class Paired(original):
        def process(self, window, seed, parameters, processed_count, *, prefit_x=None):
            return super().process(window, seed, parameters, processed_count)
    return Paired, settings


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def experiment(root, out, *, seed=0, clips_per_group=8, matched=False):
    if clips_per_group < 2 or clips_per_group % 2:
        raise ValueError('a balanced group requires a positive even number of clips')
    planner, settings = paired_planner(root)
    cfg = OmegaConf.load(root / SOURCE / 'logs/calibration_config/.hydra/config.yaml')
    node, files = _gerono_configuration(cfg, root)
    common = {field.name for field in fields(CommandOnlineConfig)}
    for key, val in settings.items():
        if key in common:
            OmegaConf.update(node, 'path_following.learning.online.' + key, val, force_add=True)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    rng = np.random.default_rng(seed)
    report = {'archive_sha256': DIGEST, 'seed': seed, 'payload_kg': cfg.payload_kg,
              'pose_source': cfg.pose_source, 'gait_hz': cfg.deployment_gait_frequency_hz,
              'assignment': 'paired_common_origin' if matched else 'balanced_random_order',
              'response_label': 'matched_window_x_closed_loop_difference' if matched else 'plus_minus_group_means',
              'checkpoints': files, 'amplitude': .5, 'groups': [], 'heldout': []}
    def save():
        (out/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with _session(node, files, root, 'cpu', None, seed) as live, _session(node, files, root, 'cpu', None, seed) as control:
        ctl = live.controller
        if ctl is None or control.controller is None:
            raise RuntimeError('08 calibration requires a command controller')
        response, factual = ctl.updater, control.controller.updater
        for u in (response, factual):
            u.solver = planner(u.layout, u.solver.theta, settings, u.rollout)
        if any(not torch.equal(v, factual._wm[k]) for k, v in response._wm.items()):
            raise RuntimeError('WM arms did not start identically')
        records, steps = [], []
        ctl.on_window = records.append
        def normal(row, result):
            with torch.inference_mode(False):
                factual.fit_factual_window(row, seed=result.diagnostics['seed'])
            if result.diagnostics['new_version'] != result.diagnostics['old_version']:
                steps.append((row.theta_exec.detach().clone(), ctl.updater.actor_snapshot()[1].clone()))
        ctl.on_update = normal
        def walk(command, n):
            start = len(records)
            for _ in range(n * response.window_steps):
                live.set_external_command(command[None])
                live.step_once()
                _load_check(live, 3.)
                if ctl.collector.at_boundary and ctl.backlog:
                    ctl.flush_learning()
            if len(records) != start+n:
                raise RuntimeError('missing measured window')
            return tuple(records[start:])
        def next_step(cmd):
            n = len(steps)
            for _ in range(40):
                walk(cmd, 1)
                if len(steps) > n:
                    return steps[-1]
            raise RuntimeError('no new accepted 08 update in 40 normal windows')
        trained = []
        comparisons = []
        for group, (vx, wz) in enumerate(((.29, .36), (.29, -.36))):
            cmd = np.array((vx, 0., wz), np.float32)
            previous, base = next_step(cmd)
            d = base - previous
            trained.append(d)
            version = response.published_version
            signs = rng.permutation([1, -1] * (clips_per_group // 2)).tolist()
            clips = []
            for j, z in enumerate(signs):
                if matched:
                    candidate = base + .5*d
                    pair = measure_holdout(live, base-.5*d, candidate, np.repeat(cmd[None], 40, axis=0),
                                           seed=seed+1000+group*clips_per_group+j)
                    comparisons.append((pair, candidate))
                signed = base + z*.5*d
                with ctl.identification_actor(signed):
                    clip = walk(cmd, 4)
                for w in clip:
                    if w.actor_version != -1 or not torch.equal(w.theta_exec, signed):
                        raise RuntimeError('measured trajectory has incorrect execution provenance')
                    sample_seed = response.config.rollout_seed + response.wm_updates
                    for u in (response, factual):
                        u.fit_factual_window(w, seed=sample_seed)
                clips.append(clip)
            if response.published_version != version or response.solver._pending:
                raise RuntimeError('signed samples reached the formal Planner')
            metrics = (fit_matched_forward(response, comparisons) if matched else
                       fit_response_group(response, base, d, .5, clips, signs, seed=seed + 1000 + group))
            response.publish()
            report['groups'].append({'group': group, 'base_version': version, 'base_sha256': digest(base),
                'direction_sha256': digest(d), 'direction_norm': d.norm().item(), 'command': cmd.tolist(),
                'signs': signs, 'clips': [[w.window_id for w in c] for c in clips], 'fit': metrics})
            torch.save({'base': base.cpu(), 'direction': d.cpu(), 'amplitude': .5, 'signs': signs,
                        'clips': [[response._pack_pending(w, 0, torch.as_tensor(w.measured_delta-w.command_delta), None)
                                   ['window'] for w in c] for c in clips]}, out/f'group{group}.pt')
            save()
            print('trained group', group, 'signs', signs, flush=True)
        # Preassigned evaluation sequence; the two WM snapshots do not train on held-out branches or starts.
        arms = {'factual': factual, 'response': response}
        locked = {name: {k:p.detach().clone() for k,p in u._wm.items()} for name,u in arms.items()}
        for probe, wz in enumerate((.48, -.48)):
            cmd = np.array((.30, 0., wz), np.float32)
            base, candidate = next_step(cmd)
            d = candidate-base
            cos = [torch.nn.functional.cosine_similarity(t, d, dim=0).item() for t in trained]
            if any(abs(c) > .99999 for c in cos):
                raise RuntimeError('held-out direction duplicates a trained direction')
            commands = np.repeat(cmd[None], 40, axis=0)
            held = measure_holdout(live, base, candidate, commands, seed=seed+2000+probe)
            scores = {}
            for name,u in arms.items():
                later = {k:p.detach().clone() for k,p in u._wm.items()}
                def install(values):
                    with torch.no_grad():
                        for k,p in u._wm.items():
                            p.copy_(values[k])
                install(locked[name])
                try:
                    scores[name] = score_holdout(u, held, base, candidate, seed=held.seed)
                finally:
                    install(later)
            report['heldout'].append({'command': cmd.tolist(), 'base_sha256': digest(base),
                'candidate_sha256':digest(candidate), 'direction_cosines': cos, 'origin':held.window_sha256,
                'seed':held.seed, **scores})
            save()
            print('scored heldout', probe, {k:v['delta_mae'] for k,v in scores.items()}, flush=True)
        report.update(factual_windows=response.wm_updates, shadow_factual_windows=factual.wm_updates,
                      formal_planner_commits=response.published_version, physical_windows=ctl.completed_windows,
                      response_steps=sum(g['fit']['response_steps'] for g in report['groups']))
        save()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--matched', action='store_true', help='fit anchored forward Jd to same-origin forks')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output or root/'outputs/gerono/randomized_wm'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    ensure_registries()
    torch.set_num_threads(1)
    print('results:', out, flush=True)
    experiment(root, out, matched=args.matched)
