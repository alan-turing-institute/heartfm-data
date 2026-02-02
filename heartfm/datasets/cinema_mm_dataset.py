from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re

import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import Compose, RandZoomd, ScaleIntensityd, SpatialPadd
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from heartfm.datasets.registry import DataConfig, Dataloaders, register_dataset, DatasetSpec, register_dataset_spec

_FRAME_PATTERN = re.compile(r"_frame\d+\.nii\.gz$")


class CinemaMMDataset(Dataset):
    def __init__(self, root: Path | str, transform=None, sample_slices: int | None = None):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory {self.root} does not exist")
        self.transform = transform
        self.sample_slices = sample_slices
        self.patient_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        if not self.patient_dirs:
            raise RuntimeError(f"No patient folders found in {self.root}")
        self.patient_slices = self._build_slice_index()
        self.patient_ids = list(self.patient_slices.keys())

    def _build_slice_index(self):
        patient_slices: dict[str, list[tuple[str, int]]] = {}
        reader = sitk.ImageFileReader()
        for patient_dir in self.patient_dirs:
            frame_files = [f for f in patient_dir.glob("*_frame*1*.nii.gz") if _FRAME_PATTERN.search(str(f))]
            for frame_path in frame_files:
                reader.SetFileName(str(frame_path))
                reader.ReadImageInformation()
                size = list(reader.GetSize())
                z_dim = 2
                num_slices = size[z_dim]
                indices = list(range(num_slices))
                if self.sample_slices and self.sample_slices < num_slices:
                    indices = sorted(random.sample(indices, self.sample_slices))
                frame = frame_path.stem.split("_")[-1]
                patient_id = f"{patient_dir.name}_{frame}"
                slots = patient_slices.setdefault(patient_id, [])
                for idx in indices:
                    slots.append((str(frame_path), idx))
        if not patient_slices:
            raise RuntimeError(f"No NIfTI slices found in {self.root}")
        return patient_slices

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        slices = self.patient_slices[patient_id]
        reader = sitk.ImageFileReader()
        volume_slices = []
        for vol_path, slice_idx in slices:
            reader.SetFileName(vol_path)
            reader.ReadImageInformation()
            size = list(reader.GetSize())
            extract_size = size[:-1] + [1]
            reader.SetExtractIndex([0, 0, slice_idx])
            reader.SetExtractSize(extract_size)
            image = np.transpose(sitk.GetArrayFromImage(reader.Execute()))
            image = np.squeeze(image, axis=-1)
            tensor = torch.from_numpy(image).float().unsqueeze(0)
            volume_slices.append(tensor)
        volume = torch.stack(volume_slices).permute(1, 2, 3, 0)
        sample = {"sax": volume}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


@dataclass(slots=True)
class CinemaDataParams:
    batch_size: int = 8
    num_workers: int = 4
    sample_slices: int | None = None
    patch_size: tuple[int, int, int] = (192, 192, 16)
    transform_prob: float = 0.5


def _build_transform(params: CinemaDataParams, train: bool) -> Compose:
    prob = params.transform_prob if train else 0.0
    transforms = [
        RandZoomd(keys=["sax"], prob=prob, mode="trilinear", padding_mode="constant", lazy=False),
        ScaleIntensityd(keys=["sax"]),
        SpatialPadd(keys=["sax"], spatial_size=params.patch_size, method="end", lazy=False),
    ]
    return Compose(transforms)


def _maybe_dataset(path: Path, transform, params: CinemaDataParams):
    if not path.exists() or not any(path.iterdir()):
        return None
    try:
        return CinemaMMDataset(path, transform=transform, sample_slices=params.sample_slices)
    except RuntimeError:
        return None


def _build_loader(dataset: CinemaMMDataset | None, params: CinemaDataParams, train: bool):
    if dataset is None:
        return None
    sampler = SequentialSampler(dataset)
    return DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=params.batch_size,
        drop_last=train,
        pin_memory=True,
        num_workers=params.num_workers,
    )


@register_dataset("cinema_mm")
def build_cinema_mm_dataloaders(config: DataConfig) -> Dataloaders:
    params = CinemaDataParams(**(config.params or {}))
    root = Path(config.root)
    train_dir, val_dir, test_dir = config.split_names
    train_dataset = _maybe_dataset(root / train_dir, _build_transform(params, True), params)
    val_dataset = _maybe_dataset(root / val_dir, _build_transform(params, False), params)
    test_dataset = _maybe_dataset(root / test_dir, _build_transform(params, False), params)
    if val_dataset is None:
        val_dataset = test_dataset
    spec = build_cinema_spec(config)
    return Dataloaders(
        train=_build_loader(train_dataset, params, True),
        val=_build_loader(val_dataset, params, False),
        test=_build_loader(test_dataset, params, False),
        spec=spec,
    )


@register_dataset_spec("cinema_mm")
def build_cinema_spec(config: DataConfig) -> DatasetSpec:
    params = config.params or {}
    patch_size = params.get("patch_size", [192, 192, 16])
    patch_tuple = tuple(patch_size) if isinstance(patch_size, (list, tuple)) else (patch_size,)
    return DatasetSpec(
        name="cinema_mm",
        modalities=("sax",),
        splits=config.split_names,
        description="3D cardiac cine volumes prepared for Cinema MAE",
        input_shape=patch_tuple,
        normalization="monai::ScaleIntensityd",
        metadata={
            "patch_size": patch_tuple,
            "transform_prob": params.get("transform_prob", 0.0),
            "sample_slices": params.get("sample_slices"),
        },
    )
