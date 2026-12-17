"""Calibrate on four measured arcs; freeze the accepted actor for closed Gerono evaluation."""
import argparse
import json
from pathlib import Path

from hydra import compose, initialize_config_dir

from evaluate_frozen_gerono import evaluate
from unilab.algos.torch.sttt.path_following.command_evaluation import _gerono_configuration, _session
from unilab.algos.torch.sttt.path_following.physical_trials import calibrate
from unilab.training import ensure_registries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('order', choices=('original', 'shift26'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    ensure_registries()
    with initialize_config_dir(config_dir=str(root/'conf/sttt'), version_base='1.3'):
        cfg = compose(config_name='calibrate_gerono_v26')
    cfg.lex_calibration_path = None
    cfg.source_overrides = ['++path_following.learning.online.wm_ensemble_size=1']
    node, files = _gerono_configuration(cfg, root)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output/'sttt.pt'
    with _session(node, files, root, 'cpu', None, 0) as session:
        calibration = calibrate(session, args.order == 'shift26', checkpoint)
    (args.output/'calibration.json').write_text(json.dumps(calibration, indent=2)+'\n')
    metrics = evaluate(checkpoint if calibration['accepted_updates'] else None, args.output/'frozen')
    print('RESULT', args.order, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
