"""Adapt STTT on one Gerono cycle, then export without recording a demo."""
from pathlib import Path

import hydra
from omegaconf import DictConfig

from unilab.algos.torch.sttt.path_following.command_evaluation import calibrate_gerono_lap
from unilab.training import ensure_registries


@hydra.main(version_base='1.3', config_path='../conf/sttt', config_name='calibrate_gerono')
def main(cfg: DictConfig) -> None:
    ensure_registries()
    path = calibrate_gerono_lap(cfg, root_dir=Path(__file__).resolve().parents[1])
    print(f'Exported: {path}', flush=True)


if __name__ == '__main__':
    main()
