import pytest
import yaml

from heartfm.core.config import load_config
from heartfm.models import ModelConfig
from heartfm.datasets import get_dataset_spec, DataConfig


def test_load_config_valid(tmp_path):
    cfg_path = tmp_path / "bench.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiments": [
                    {
                        "name": "exp1",
                        "model": {
                            "name": "vit_mae",
                            "params": {"img_size": 32, "patch_size": 8, "embed_dim": 64},
                        },
                        "data": {
                            "name": "mm",
                            "root": "data",
                            "split_names": ["train", "val", "test"],
                            "params": {"batch_size": 2},
                        },
                        "optim": {"lr": 1e-4},
                        "epochs": 1,
                        "resources": {"checkpoint": "ckpt.pt"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    exp = cfg["experiments"][0]
    assert exp["model"]["params"]["img_size"] == 32
    assert exp["data"]["params"]["batch_size"] == 2
    assert exp["resources"]["checkpoint"] == "ckpt.pt"


def test_load_config_missing_key(tmp_path):
    cfg_path = tmp_path / "invalid.yaml"
    cfg_path.write_text("experiments: []", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(cfg_path)


def test_load_config_requires_experiments(tmp_path):
    cfg_path = tmp_path / "no_experiments.yaml"
    cfg_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(cfg_path)


def test_dataset_spec_can_be_loaded(tmp_path):
    cfg = DataConfig(name="mm", root="/tmp")
    spec = get_dataset_spec("mm", cfg)
    assert spec is not None
    assert spec.name == "mm"
