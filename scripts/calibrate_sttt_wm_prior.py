"""Calibrate ensemble prior scale from saved 0 kg windows; write <wm stem>.prior.json."""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig
from unilab.algos.torch.sttt.world_model.command_prior_calibration import calibrate_nominal_prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wm', required=True, type=Path)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--capture', action='append', type=Path,
                        help='Nominal capture directory; default: saved pretraining split from sibling last.pt')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] /
                        'conf/sttt/planner_command_online.yaml')
    args = parser.parse_args()
    mapping = OmegaConf.to_container(OmegaConf.load(args.config).online, resolve=True)
    if not isinstance(mapping, dict):
        parser.error('expected an online configuration mapping')
    settings = CommandOnlineConfig.from_mapping(mapping)
    captures = args.capture
    if not captures:
        state = torch.load(args.wm.with_name('last.pt'), map_location='cpu', weights_only=True)['training_state']
        paths = [Path(record['path']) for record in state['data_sources'] if record['split'] == 'validation']
        if not paths or not all(path.is_dir() for path in paths):
            parser.error('recorded validation paths are not available; pass --capture for a local nominal capture')
        captures = [paths[i] for i in torch.linspace(0, len(paths) - 1, min(8, len(paths))).long().tolist()]
    report = calibrate_nominal_prior(args.wm, args.policy, captures, settings)
    path = args.wm.with_suffix('.prior.json')
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(encoded + '\n', encoding='utf-8')
    print(f'{path}: scale={report["prior_scale"]:g}  axis/tolerance={report["tolerance_ratio"]}  '
          f'paired response std [m,m,rad]={report["response_delta_std"]}')
    if not report['in_band']:
        raise SystemExit('No tested scalar put all three axes in the requested nominal range; report retained.')


if __name__ == '__main__':
    main()
