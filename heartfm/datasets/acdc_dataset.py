from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import DataLoader, RandomSampler

from heartfm.data import ACDCDataset, get_transforms, patient_collate_fn
from heartfm.datasets.registry import DataConfig, Dataloaders, register_dataset


@dataclass(slots=True)
class ACDCDatasetParams:
    batch_size: int = 64
    num_workers: int = 4
    patch_size: int = 192
    sample_slices: int | None = None
    shuffle: bool = True


@register_dataset("acdc")
def build_acdc_dataloaders(config: DataConfig) -> Dataloaders:
    root = Path(config.root)
    params = ACDCDatasetParams(**(config.params or {}))
    train_t, val_t = get_transforms(params.patch_size)
    train_dir, val_dir, test_dir = config.split_names
    train_ds = ACDCDataset(root / train_dir, transform=train_t, sample_slices=params.sample_slices)
    val_ds = ACDCDataset(root / val_dir, transform=val_t, sample_slices=params.sample_slices)
    test_ds = ACDCDataset(root / test_dir, transform=val_t, sample_slices=params.sample_slices)

    train_sampler = RandomSampler(train_ds) if params.shuffle else None
    train_loader = DataLoader(
        train_ds,
        batch_size=params.batch_size,
        num_workers=params.num_workers,
        collate_fn=patient_collate_fn,
        sampler=train_sampler,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params.batch_size,
        num_workers=params.num_workers,
        collate_fn=patient_collate_fn,
        sampler=None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=params.batch_size,
        num_workers=params.num_workers,
        collate_fn=patient_collate_fn,
        sampler=None,
    )
    return Dataloaders(train_loader, val_loader, test_loader)
