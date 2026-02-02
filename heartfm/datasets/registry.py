from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping
import json
from pathlib import Path

from torch.utils.data import DataLoader


@dataclass(slots=True)
class DatasetSpec:
    name: str
    modalities: tuple[str, ...]
    splits: tuple[str, ...]
    task: str = "pretrain"
    description: str | None = None
    input_shape: tuple[int, ...] | None = None
    normalization: str | None = None
    metadata: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modalities": list(self.modalities),
            "splits": list(self.splits),
            "task": self.task,
            "description": self.description,
            "input_shape": list(self.input_shape) if self.input_shape else None,
            "normalization": self.normalization,
            "metadata": dict(self.metadata) if self.metadata else {},
        }


@dataclass(slots=True)
class DataConfig:
    name: str
    root: str
    split_names: tuple[str, str, str] = ("train", "val", "test")
    params: Mapping[str, object] | None = None

    def __post_init__(self):
        if isinstance(self.split_names, list):
            self.split_names = tuple(self.split_names)


@dataclass(slots=True)
class Dataloaders:
    train: DataLoader | None
    val: DataLoader | None
    test: DataLoader | None
    spec: DatasetSpec | None = None


DATASET_REGISTRY: Dict[str, Callable[[DataConfig], Dataloaders]] = {}
DATASET_SPEC_REGISTRY: Dict[str, Callable[[DataConfig], DatasetSpec]] = {}


def register_dataset(name: str):
    def decorator(builder: Callable[[DataConfig], Dataloaders]):
        if name in DATASET_REGISTRY:
            raise ValueError(f"Dataset '{name}' already registered")
        DATASET_REGISTRY[name] = builder
        return builder

    return decorator


def register_dataset_spec(name: str):
    def decorator(factory: Callable[[DataConfig], DatasetSpec]):
        if name in DATASET_SPEC_REGISTRY:
            raise ValueError(f"Dataset spec '{name}' already registered")
        DATASET_SPEC_REGISTRY[name] = factory
        return factory

    return decorator


def build_dataset_spec(config: DataConfig) -> DatasetSpec | None:
    factory = DATASET_SPEC_REGISTRY.get(config.name)
    if not factory:
        return None
    return factory(config)


def build_dataloaders(config: DataConfig) -> Dataloaders:
    if config.name not in DATASET_REGISTRY:
        raise KeyError(
            f"Dataset '{config.name}' is not registered. Available: {list(DATASET_REGISTRY)}"
        )
    loaders = DATASET_REGISTRY[config.name](config)
    if loaders.spec is None:
        loaders.spec = build_dataset_spec(config)
    return loaders


def get_dataset_spec(name: str, config: DataConfig | None = None) -> DatasetSpec | None:
    if config is None:
        dummy = DataConfig(name=name, root="")
        return build_dataset_spec(dummy)
    return build_dataset_spec(config)


def save_dataset_spec(spec: DatasetSpec, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(spec.to_dict(), fp, indent=2)
