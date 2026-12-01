"""Recover a saved paired Critic capture plan; never collect unless explicitly requested."""
from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from unilab.algos.torch.sttt.path_following.evaluation import run_path_following_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='existing per-batch evaluator YAML')
    parser.add_argument('--collect-missing', action='store_true', help='also run branches that have no recording directory')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if not isinstance(cfg, DictConfig):
        parser.error('expected a paired evaluator configuration')
    result = run_path_following_evaluation(cfg, root_dir=Path(__file__).resolve().parents[1],
                                           capture_action='resume' if args.collect_missing else 'recover')
    runs = result['runs']
    print(f"{len(runs)}/{result['requested_cases']} branches accounted for; "
          f"{result['valid_pairs']} valid pairs, {result['missed_pairs']} missed pairs; "
          f"batch {'published' if result['complete'] else 'not published'}.")
    if not result['complete'] and (args.collect_missing or runs and runs[-1]['stop_reason'] not in ('horizon', 'trigger_missed')):
        raise SystemExit(f"Capture failed; evidence retained at {cfg.output_dir}")


if __name__ == '__main__':
    main()
