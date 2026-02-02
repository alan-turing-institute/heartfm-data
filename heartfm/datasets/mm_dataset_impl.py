from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose,
    RandAdjustContrast,
    RandAffine,
    RandSpatialCrop,
    ScaleIntensity,
    SpatialPad,
    Transform,
)
from torch.utils.data import Dataset


class MMDataset(Dataset):
    def __init__(self, root: Path | str, transform: Transform | None = None, sample_slices: int | None = None):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory {self.root} does not exist")
        self.transform = transform
        self.sample_slices = sample_slices
        self.patient_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        if not self.patient_dirs:
            raise RuntimeError(f"No patient subdirectories found in {self.root}")
        self.slice_index = self._build_index()
        self.patient_ids = list(self.slice_index.keys())

    def _build_index(self):
        pattern = re.compile(r"_frame\d+\.nii\.gz$")
        index: dict[str, list[tuple[str, int, int]]] = {}
        for patient_dir in self.patient_dirs:
            frame_files = [f for f in patient_dir.glob("*_frame*1.nii.gz") if pattern.search(str(f))]
            for frame_path in frame_files:
                data = self._load_nifti(frame_path)
                if data.ndim != 3:
                    raise RuntimeError(f"Unexpected NIfTI shape {data.shape} for {frame_path}")
                axis = int(np.argmin(data.shape))
                num_slices = data.shape[axis]
                slices = list(range(num_slices))
                if self.sample_slices and self.sample_slices < num_slices:
                    slices = sorted(random.sample(slices, self.sample_slices))
                frame = frame_path.stem.split("_")[-1]
                patient_id = f"{patient_dir.name}_{frame}"
                slots = index.setdefault(patient_id, [])
                for s in slices:
                    slots.append((str(frame_path), s, axis))
        if not index:
            raise RuntimeError(f"No NIfTI slices found in {self.root}")
        return index

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        slices = self.slice_index[patient_id]
        tensors = []
        for vol_path, slice_idx, axis in slices:
            data = self._load_nifti(vol_path)
            slice_img = self._extract_slice(data, slice_idx, axis)
            slice_img = self._normalize_slice(slice_img)
            tensor = torch.from_numpy(slice_img).float().unsqueeze(0)
            if self.transform is not None:
                tensor = self.transform(tensor)
            tensors.append(tensor)
        return torch.stack(tensors)

    @staticmethod
    def _extract_slice(volume: np.ndarray, slice_idx: int, axis: int) -> np.ndarray:
        return np.take(volume, slice_idx, axis=axis)

    @staticmethod
    def _normalize_slice(img: np.ndarray) -> np.ndarray:
        img = np.nan_to_num(img, nan=0.0)
        p1 = np.percentile(img, 1)
        p99 = np.percentile(img, 99)
        if p99 - p1 < 1e-3:
            res = img - p1
        else:
            res = (img - p1) / (p99 - p1)
        return np.clip(res, 0.0, 1.0)

    @staticmethod
    def _load_nifti(path: Path) -> np.ndarray:
        return nib.load(str(path)).get_fdata(dtype=np.float32)


class ACDCDataset(Dataset):
    def __init__(self, root: Path | str, transform: Transform | None = None, sample_slices: int | None = None):
        self.root = Path(root)
        self.transform = transform
        self.sample_slices = sample_slices
        self.vol_paths = sorted(self.root.glob("*.nii*"))
        if not self.vol_paths:
            raise RuntimeError(f"No volumes found in {self.root}")
        self.index = self._build_index()

    def _build_index(self):
        index: list[tuple[Path, int]] = []
        for path in self.vol_paths:
            data = nib.load(str(path)).get_fdata()
            n_slices = data.shape[-1]
            slices = list(range(n_slices))
            if self.sample_slices and self.sample_slices < n_slices:
                slices = sorted(random.sample(slices, self.sample_slices))
            for s in slices:
                index.append((path, s))
        return index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, s = self.index[idx]
        data = nib.load(str(path)).get_fdata()
        slice_img = data[:, :, s]
        slice_img = self._normalize(slice_img)
        tensor = torch.from_numpy(slice_img).unsqueeze(0).float()
        if self.transform:
            tensor = self.transform(tensor)
        return tensor

    @staticmethod
    def _normalize(img: np.ndarray) -> np.ndarray:
        p1, p99 = np.percentile(img, [1, 99])
        return np.clip((img - p1) / (p99 - p1), 0, 1)


def patient_collate_fn(batch):
    return torch.cat(batch, dim=0)


def get_transforms(
    patch_size: int,
    rotate_range: Sequence[float] = (0, 0, 180),
    translate_range: Sequence[float] | float | None = (60, 60, 0),
    scale_range: float = 0.2,
    prob: float = 0.5,
    gamma: Sequence[float] | float = (0.5, 1.5),
) -> tuple[Transform, Transform]:
    train_transforms = [
        RandAdjustContrast(prob=prob, gamma=gamma),
        RandAdjustContrast(prob=prob),
        RandAffine(
            mode="bilinear",
            prob=prob,
            rotate_range=tuple(r / 180 * np.pi for r in rotate_range),
            translate_range=translate_range,
            scale_range=scale_range,
            padding_mode="zeros",
            lazy=True,
        ),
        RandSpatialCrop(roi_size=patch_size, lazy=True),
        ScaleIntensity(),
        SpatialPad(spatial_size=patch_size, method="end", lazy=True),
    ]
    val_transforms = [
        ScaleIntensity(),
        SpatialPad(spatial_size=patch_size, method="end", lazy=True),
    ]
    return Compose(train_transforms), Compose(val_transforms)
