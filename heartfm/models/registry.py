from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Dict, Mapping

from heartfm.models.base import ModelBackend, ModelConfig

MODEL_REGISTRY: Dict[str, Callable[[ModelConfig], ModelBackend]] = {}
TARGET_REGISTRY: Dict[str, str] = {}


def register_model(name: str, target: str | None = None):
    def decorator(factory: Callable[[ModelConfig], ModelBackend]):
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' already registered")
        MODEL_REGISTRY[name] = factory
        if target:
            TARGET_REGISTRY[name] = target
        return factory

    return decorator


def _load_target(target: str) -> Callable[[ModelConfig], ModelBackend]:
    module_name, attr = target.rsplit(".", 1)
    module = import_module(module_name)
    return getattr(module, attr)


def build_model_backend(config: ModelConfig, resources: Mapping[str, Any] | None = None) -> ModelBackend:
    if config.name in MODEL_REGISTRY:
        backend = MODEL_REGISTRY[config.name](config)
    elif config.target:
        factory = _load_target(config.target)
        backend = factory(config)
    else:
        raise KeyError(
            f"Model '{config.name}' is not registered. Available: {list(MODEL_REGISTRY)}."
        )
    backend.setup(resources)
    return backend


def get_registered_models() -> Mapping[str, Callable[[ModelConfig], ModelBackend]]:
    return MODEL_REGISTRY.copy()
