from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Mapping, Protocol
from pathlib import Path

import torch
import torch.nn as nn


class Stage(Enum):
    TRAIN = auto()
    EVAL = auto()
    TEST = auto()


@dataclass(slots=True)
class ForwardOutput:
    loss: torch.Tensor | None
    preds: torch.Tensor | Mapping[str, torch.Tensor] | None
    extra: Mapping[str, Any] | None = None


@dataclass(slots=True)
class ModelConfig:
    name: str
    params: Mapping[str, Any] | None = None
    target: str | None = None


class ModelBackend(Protocol):
    config: ModelConfig

    def setup(self, resources: Mapping[str, Any] | None = None) -> None: ...

    def prepare(self, device: torch.device) -> None: ...

    def train_step(self, batch: Any, stage: Stage = Stage.TRAIN) -> ForwardOutput: ...

    def eval_step(self, batch: Any, stage: Stage = Stage.EVAL) -> ForwardOutput: ...

    def save_outputs(
        self,
        batch: Any,
        output: ForwardOutput,
        output_dir: Path,
        stage: Stage,
        step: int,
    ) -> None: ...

    def state_dict(self) -> Mapping[str, Any]: ...

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> None: ...

    def to(self, device: torch.device | str) -> ModelBackend: ...

    def parameters(self): ...


class BaseModelBackend(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.device = torch.device("cpu")
        self.resources: Mapping[str, Any] = {}

    def setup(self, resources: Mapping[str, Any] | None = None) -> None:
        self.resources = resources or {}

    def prepare(self, device: torch.device) -> None:
        self.device = device
        self.to(device)

    def train_step(self, batch: Any, stage: Stage = Stage.TRAIN) -> ForwardOutput:
        raise NotImplementedError

    def eval_step(self, batch: Any, stage: Stage = Stage.EVAL) -> ForwardOutput:
        raise NotImplementedError

    def save_outputs(
        self,
        batch: Any,
        output: ForwardOutput,
        output_dir: Path,
        stage: Stage,
        step: int,
    ) -> None:
        return None

