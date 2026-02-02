from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from omegaconf import ListConfig, OmegaConf


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = OmegaConf.load(str(path))
    if not OmegaConf.is_config(cfg):
        raise ValueError("Config must be a mapping")
    required_root_keys = {"experiments"}
    missing = required_root_keys - set(cfg.keys())
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    experiments = cfg["experiments"]
    if not isinstance(experiments, (list, ListConfig)) or len(experiments) == 0:
        raise ValueError("'experiments' must be a non-empty list")
    required_exp_keys = {"name", "model", "data", "optim", "epochs"}
    for idx, exp in enumerate(experiments):
        if not isinstance(exp, Mapping):
            raise ValueError(f"Experiment {idx} must be a mapping")
        missing_keys = required_exp_keys - set(exp.keys())
        if missing_keys:
            raise ValueError(f"Experiment {idx} missing keys: {missing_keys}")
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]

