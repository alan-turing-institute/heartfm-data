import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path

import pytest

from heartfm.models import ModelConfig, build_model_backend
from heartfm.pipelines.pretrain_runner import PretrainRunner
from heartfm.datasets import get_dataset_spec, DataConfig


class RandomImageDataset(Dataset):
    def __init__(self, num_samples: int, img_size: int = 32):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx):
        return torch.rand(1, self.img_size, self.img_size)


def _run_epoch(model_cfg: ModelConfig, loader: DataLoader, resources: dict | None = None, tmp_path: Path | None = None):
    model = build_model_backend(model_cfg, resources=resources)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    artifact_dir = None
    if tmp_path:
        spec = get_dataset_spec("mm", DataConfig(name="mm", root=""))
        artifact_dir = tmp_path / (spec.name if spec else "artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)
    runner = PretrainRunner(model, optimizer, torch.device("cpu"), logger=None, artifact_dir=artifact_dir)
    return runner.fit(loader, loader, epochs=1)


def test_vit_runs_one_epoch(tmp_path):
    dataset = RandomImageDataset(num_samples=4, img_size=32)
    loader = DataLoader(dataset, batch_size=2)
    model_cfg = ModelConfig(
        name="vit_mae",
        params={
            "img_size": 32,
            "patch_size": 16,
            "embed_dim": 64,
            "encoder_depth": 2,
            "encoder_heads": 4,
            "decoder_dim": 32,
            "decoder_depth": 1,
            "mask_ratio": 0.5,
        },
    )
    metrics = _run_epoch(model_cfg, loader, resources={"checkpoint": None}, tmp_path=tmp_path)
    assert "loss" in metrics


class DummyCinemaDataset(Dataset):
    def __init__(self, num_samples: int):
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx):
        return {"sax": torch.rand(1, 16, 16, 4)}


class DummyCinemaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch, enc_mask_ratio):
        loss = batch["sax"].mean() * self.scale
        metrics = {"dummy": loss.detach()}
        return loss, None, None, metrics


@pytest.fixture
def cinema_model_patch(monkeypatch):
    monkeypatch.setattr(
        "heartfm.models.cinema_factory.build_cinema_model",
        lambda params: DummyCinemaModel(),
    )


def test_cinema_runs_one_epoch(cinema_model_patch, tmp_path):
    dataset = DummyCinemaDataset(num_samples=4)
    loader = DataLoader(dataset, batch_size=2)
    model_cfg = ModelConfig(name="cinema", params={"enc_mask_ratio": 0.5})
    metrics = _run_epoch(model_cfg, loader, resources={"checkpoint": None}, tmp_path=tmp_path)
    assert "loss" in metrics
