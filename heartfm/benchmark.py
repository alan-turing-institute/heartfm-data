from __future__ import annotations

import argparse
from pathlib import Path
import json
from typing import Any, Dict
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter

from heartfm.models import ModelConfig, build_model_backend
from heartfm.datasets import DataConfig, build_dataloaders
from heartfm.pipelines import BenchmarkLogger
from heartfm.pipelines.pretrain_runner import PretrainRunner
from heartfm.core.config import load_config


class BenchmarkSuite:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.output_dir = Path(config.get("output_dir", "outputs/benchmarks"))

    def run(self, dry_run: bool = False, only: list[str] | None = None) -> None:
        experiments = self.config["experiments"]
        if only:
            experiments = [exp for exp in experiments if exp["name"] in only]
        for exp in experiments:
            if dry_run:
                print(f"[DRY RUN] {exp['name']}")
            else:
                self.run_experiment(exp)

    def run_experiment(self, exp_cfg: dict[str, Any]) -> None:
        model_cfg = ModelConfig(**exp_cfg["model"])
        data_cfg = DataConfig(**exp_cfg["data"])
        dl = build_dataloaders(data_cfg)
        device = torch.device(exp_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        resources = exp_cfg.get("resources")
        model = build_model_backend(model_cfg, resources=resources)
        optim_cfg = exp_cfg.get("optim", {"lr": 1e-4})
        optimizer = torch.optim.AdamW(model.parameters(), lr=optim_cfg.get("lr", 1e-4))
        exp_dir = self.output_dir / exp_cfg["name"]
        exp_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir = exp_dir / "artifacts"
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        tb_dir = exp_dir / "tensorboard" / timestamp
        writer = SummaryWriter(log_dir=str(tb_dir))
        runner = PretrainRunner(
            model,
            optimizer,
            device,
            BenchmarkLogger(exp_dir, exp_cfg["name"]),
            writer=writer,
            artifact_dir=artifact_dir,
        )
        metrics = runner.fit(dl.train, dl.val, epochs=exp_cfg.get("epochs", 1))
        writer.close()
        self.persist_metrics(exp_cfg, metrics)

    def persist_metrics(self, exp_cfg: dict[str, Any], metrics: Dict[str, float]) -> None:
        out_dir = self.output_dir / exp_cfg["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="HeartFM benchmark runner")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dry-run", action="store_true", help="List experiments without running")
    parser.add_argument("--only", nargs="*", help="Run only the selected experiments")
    args = parser.parse_args()

    config = load_config(args.config)
    suite = BenchmarkSuite(config)
    suite.run(dry_run=args.dry_run, only=args.only)


if __name__ == "__main__":
    main()
