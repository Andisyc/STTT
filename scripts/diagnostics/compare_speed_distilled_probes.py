"""Do speed-command-distilled Planner probes produce sustained physical forward contrasts?"""

import json
from collections import deque
from datetime import datetime
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

import compare_paired_step_wm as paired
from compare_action_screened_wm import comparable, physical_branch

from unilab.algos.torch.sttt.path_following import command_evaluation as ev
from unilab.algos.torch.sttt.path_following import randomized_holdout as hold
from unilab.algos.torch.sttt.path_following.action_probes import fit_speed_probe
from unilab.algos.torch.sttt.path_following.command_runtime import CommandTrackingController
from unilab.algos.torch.sttt.path_following.planner_samples import PlannerSamples, window_samples
from unilab.training import ensure_registries


def main():
    torch.set_num_threads(1)
    ensure_registries()
    cfg = OmegaConf.load(paired.ROOT / 'outputs/gerono/11_trajectory_pool/20261206_224617/logs/calibration_config/.hydra/config.yaml')
    node, files = ev._gerono_configuration(cfg, paired.ROOT)
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    out = paired.D / ('speed_distilled_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print('OUTPUT', out, flush=True)
    report: dict[str, Any] = dict(origins=[], teacher_vx_offset_m_s={'slow': -.05, 'fast': .05}, fit_ticks=[540, 580], seed=0,
                  payload_kg=cfg.payload_kg, gait_hz=cfg.deployment_gait_frequency_hz, files=files, relative_fit_mse={})
    with ev._session(node, files, paired.ROOT, 'cpu', None, 0) as s:
        ctl = s.controller
        assert isinstance(ctl, CommandTrackingController)
        ctl.freeze_for_evaluation()
        history = deque(maxlen=4)
        ctl.on_window = history.append
        u = ctl.updater
        route = ev._gerono_route(s, cfg)

        def commands(t, n):
            return np.stack([route.command_at_control_step(i) for i in range(t, t+n)])

        hold._advance(s, commands(0, 580))
        ev._load_check(s, 3.)
        samples = PlannerSamples.cat([window_samples(w) for w in history])
        assert len(samples.command) == 40
        _, base = u.actor_snapshot()
        versions = {'base': base}
        for name, offset in report['teacher_vx_offset_m_s'].items():
            versions[name], report['relative_fit_mse'][name] = fit_speed_probe(u.rollout, u.layout, samples, base, offset, seed=0)
        torch.save(versions, out / 'planners.pt')
        for t in (580, 620, 660):
            cmd = commands(t, 40)
            runs = {name: physical_branch(s, theta, cmd, 2000+t//10) for name, theta in versions.items()}
            measured = {}
            labels = {}
            for name in ('fast', 'slow'):
                comparable(runs['base'], runs[name])
                dx = np.array([1000*(b.measured_delta[0]-a.measured_delta[0]) for a,b in zip(runs['base'], runs[name], strict=True)])
                measured[name] = dx.tolist()
                labels[name] = 'more' if (dx > 0).all() else 'less' if (dx < 0).all() else 'mixed'
            row = dict(window=t//10, delta_x_mm=measured, sustained=labels)
            report['origins'].append(row)
            torch.save({name: [u._pack_pending(w, 0, torch.as_tensor(w.measured_delta-w.command_delta), None)['window'] for w in windows] for name, windows in runs.items()}, out/f'w{t//10}.pt')
            print(row, flush=True)
            if t < 660:
                hold._advance(s, cmd)
        assert u.wm_updates == 0 and ctl.updated_windows == 0
        report.update(wm_updates=u.wm_updates, submitted_planner_updates=ctl.updated_windows)
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('relative_fit_mse', report['relative_fit_mse'], flush=True)


if __name__ == '__main__':
    main()
