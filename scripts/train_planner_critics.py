"""Fit and validate full twin cost critics on frozen Planner–Tracker captures."""
from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from unilab.algos.torch.sttt.path_following.critic_pretraining import train_planner_critics


@hydra.main(version_base="1.3", config_path="../conf/sttt", config_name="planner_critic_pretraining")
def main(cfg: DictConfig) -> None:
    report = train_planner_critics(cfg, root_dir=Path(__file__).resolve().parents[1])
    print(json.dumps(report, allow_nan=False, indent=2))
    if not report["eligible"]:
        raise SystemExit("Held-out validation did not qualify both critic heads; no checkpoint exported.")


if __name__ == "__main__":
    main()
