"""Run the matched nominal WM continuation and six-condition Planner comparison."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from unilab.algos.torch.sttt.world_model.paired_training import run_experiment


@hydra.main(version_base="1.3", config_path="../conf/sttt", config_name="paired_world_model")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg, root=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
