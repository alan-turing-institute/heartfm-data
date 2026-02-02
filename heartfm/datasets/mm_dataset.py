from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from heartfm.datasets.registry import DataConfig, Dataloaders, register_dataset, register_dataset_spec, DatasetSpec
from heartfm.datasets.mm_dataset_impl import MMDataset, get_transforms, patient_collate_fn


@dataclass(slots=True)
class MMDatasetParams:
    batch_size: int = 64
    num_workers: int = 4
    patch_size: int = 192
    sample_slices: int | None = None
    shuffle: bool = True


@register_dataset("mm")
def build_mm_dataloaders(config: DataConfig) -> Dataloaders:
    root = Path(config.root)
    params = MMDatasetParams(**(config.params or {}))
    train_t, val_t = get_transforms(params.patch_size)
    train_dir, val_dir, test_dir = config.split_names
    train_ds = MMDataset(root / train_dir, transform=train_t, sample_slices=params.sample_slices)
    val_ds = MMDataset(root / val_dir, transform=val_t, sample_slices=params.sample_slices)
    test_ds = MMDataset(root / test_dir, transform=val_t, sample_slices=params.sample_slices)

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
        sampler=SequentialSampler(val_ds),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=params.batch_size,
        num_workers=params.num_workers,
        collate_fn=patient_collate_fn,
        sampler=SequentialSampler(test_ds),
    )
    spec = build_mm_spec(config)
    return Dataloaders(train_loader, val_loader, test_loader, spec=spec)


@register_dataset_spec("mm")
def build_mm_spec(config: DataConfig) -> DatasetSpec:
    params = config.params or {}
    patch = params.get("patch_size", 192)
    sample_slices = params.get("sample_slices")
    return DatasetSpec(
        name="mm",
        modalities=("sax",),
        splits=config.split_names,
        description="Multimodal short-axis slices used for MAE pretraining",
        input_shape=(1, patch, patch),
        normalization="[0,1] percentile clipping",
        metadata={
            "patch_size": patch,
            "sample_slices": sample_slices,
            "num_workers": params.get("num_workers", 4),
        },
    )
