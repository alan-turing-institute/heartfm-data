from __future__ import annotations

from typing import Any
from pathlib import Path

from cinema.mae.mae import get_model
from omegaconf import OmegaConf

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/cinema_pretrain.yaml"
MODEL_KEYS = {
    "size",
    "views",
    "ckpt_path",
    "patch_size",
    "scale_factor",
    "enc_conv_chans",
    "enc_conv_n_blocks",
}


def _merge_section(section, overrides):
    if overrides is None:
        return section
    override_cfg = OmegaConf.create(overrides)
    return OmegaConf.merge(section, override_cfg)


def build_cinema_model(params: dict[str, Any] | None = None):
    params = params or {}
    cfg_path = Path(params.get("config_path", DEFAULT_CONFIG))
    cfg = OmegaConf.load(str(cfg_path))

    for key in MODEL_KEYS:
        if key in params:
            cfg.model[key] = params[key]

    if "enc_mask_ratio" in params:
        cfg.train.enc_mask_ratio = params["enc_mask_ratio"]

    if "train_overrides" in params:
        cfg.train = _merge_section(cfg.train, params["train_overrides"])

    if "data_overrides" in params:
        cfg.data = _merge_section(cfg.data, params["data_overrides"])

    if "data" in params:
        cfg.data = _merge_section(cfg.data, params["data"])

    return get_model(cfg)
