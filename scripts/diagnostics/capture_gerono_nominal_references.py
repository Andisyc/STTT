"""Record one unadapted, 0 kg closed Gerono lap for reference calibration; no video or learning."""
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.distill.fada.frozen_tracker import checkpoint_digest
from unilab.algos.torch.sttt.path_following.command_evaluation import _configuration, _gerono_route, _load_check, _session
from unilab.training import ensure_registries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, type=Path)
    p.add_argument('--wm', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.create(dict(payload_kg=0.0, pose_source='simulation', seed=0,
        source_overrides=['++path_following.nominal_probe_basis_seed=0'],
        figure_eight=dict(source='gerono_reference', width_m=4., height_m=2., speed_m_s=.3, segment_duration_s=.8)))
    files = {k: {'path': str(v.resolve(strict=True))} for k, v in [('policy', args.policy), ('wm', args.wm)]}
    ensure_registries(); torch.set_num_threads(1)
    node = _configuration(cfg, root, files, 0)
    node.path_following.deployment_gait_frequency_hz = 1.5
    with _session(node, files, root, 'cpu', None, 0) as session:
        ctl = session.controller
        ctl.freeze_for_evaluation()
        route = _gerono_route(session, cfg)
        refs = np.empty((route.total_control_steps, 6, 66), dtype=np.float32)
        count = 0
        def record(q):
            nonlocal count
            refs[count] = q.planner_future.detach().cpu().numpy()[0]
            count += 1
            return q.planner_future
        ctl.playback.future_transform = record
        session.bind_controller(ctl.playback)
        if session.env.cfg.reward_config.gait_frequency != 1.5: raise ValueError('nominal gait clock mismatch')
        for tick in range(route.total_control_steps):
            session.set_external_command(route.command_at_control_step(tick)[None,:]); session.step_once()
            _load_check(session, 0.)
        if count != len(refs) or not np.isfinite(refs).all(): raise ValueError('invalid reference capture')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as out:
            np.savez_compressed(out, references=refs, policy_sha256=checkpoint_digest(args.policy), payload_kg=0.,
                gait_hz=1.5, seed=0, route='gerono_reference', laps=1, tracker='original', actor_version=0)
        print(f'{args.output}: {count} executed decisions, six 66-channel reference frames each')


if __name__ == '__main__': main()
