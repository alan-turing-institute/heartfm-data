from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
import json
from collections.abc import Callable

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from heartfm.models.base import ModelBackend, Stage, ForwardOutput


@dataclass(slots=True)
class BenchmarkLogger:
    logdir: Path
    experiment: str
    metrics_path: Path | None = None

    def __post_init__(self) -> None:
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.logdir / f"{self.experiment}_metrics.jsonl"

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        record = {"step": step, **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record) + "\n")


class BaseRunner:
    def __init__(
        self,
        model: ModelBackend,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        logger: BenchmarkLogger | None = None,
        writer: SummaryWriter | None = None,
        callbacks: dict[str, Callable[[int, Mapping[str, float]], None]] | None = None,
        artifact_dir: Path | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.logger = logger
        self.writer = writer
        self.callbacks = callbacks or {}
        self.artifact_dir = artifact_dir
        self.model.prepare(device)

    def run_epoch(self, loader: DataLoader, train: bool = True) -> Mapping[str, float]:
        raise NotImplementedError

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 1,
    ):
        for epoch in range(epochs):
            print(f"[Epoch {epoch + 1}/{epochs}] Starting training...")
            train_metrics = self.run_epoch(train_loader, train=True)
            if self.logger:
                self.logger.log_metrics(
                    {f"train/{k}": v for k, v in train_metrics.items()},
                    epoch,
                )
            if self.writer:
                for k, v in train_metrics.items():
                    self.writer.add_scalar(f"train/{k}", v, epoch)
            if "train" in self.callbacks:
                self.callbacks["train"](epoch, train_metrics)
            train_msg = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                for k, v in train_metrics.items()
            )
            if val_loader is not None:
                val_metrics = self.run_epoch(val_loader, train=False)
                if self.logger:
                    self.logger.log_metrics(
                        {f"val/{k}": v for k, v in val_metrics.items()},
                        epoch,
                    )
                if self.writer:
                    for k, v in val_metrics.items():
                        self.writer.add_scalar(f"val/{k}", v, epoch)
                if "val" in self.callbacks:
                    self.callbacks["val"](epoch, val_metrics)
                val_msg = ", ".join(
                    f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in val_metrics.items()
                )
            else:
                val_metrics = None
                val_msg = None
            epoch_idx = epoch + 1
            if val_msg:
                print(f"[Epoch {epoch_idx}/{epochs}] train: {train_msg} | val: {val_msg}")
            else:
                print(f"[Epoch {epoch_idx}/{epochs}] train: {train_msg}")
        return train_metrics

    def _persist_output(
        self,
        stage: Stage,
        batch: Any,
        output: ForwardOutput,
        step: int,
    ) -> None:
        if not self.artifact_dir:
            return
        stage_dir = self.artifact_dir / stage.name.lower()
        stage_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_outputs(batch, output, stage_dir, stage, step)
