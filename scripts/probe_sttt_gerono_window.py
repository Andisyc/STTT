"""Measure one logged Planner update in matched MuJoCo forks; never export calibration state."""
import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from unilab.algos.torch.sttt.path_following.command_evaluation import probe_gerono_window
from unilab.training import ensure_registries


@hydra.main(version_base='1.3', config_path='../conf/sttt', config_name='probe_gerono_window')
def main(cfg: DictConfig) -> None:
    ensure_registries()
    result = probe_gerono_window(cfg, root_dir=Path(__file__).resolve().parents[1])
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
