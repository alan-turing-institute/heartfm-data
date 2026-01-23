from torch.utils.data import DataLoader, RandomSampler
import re
import torch.nn.functional as F
import pandas as pd

# mmms2_frame_data.py
from pathlib import Path
from typing import List, Optional, Sequence
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
import random
from monai.transforms import (
    Compose,
    RandAdjustContrast,
    RandAffine,
    RandGaussianNoise,
    RandSpatialCrop,
    ScaleIntensity,
    SpatialPad,
    Transform,
)


def patient_collate_fn(batch):
    # Batch is a list of (imgs, labels) tuples
    # imgs = [item[0] for item in batch]  # List of tensors
    imgs = torch.cat(batch, dim=0)  # Concatenate all images
    return imgs


def get_transforms(
    patch_size: int,
    rotate_range: tuple[float, float] = [0, 0, 180],
    translate_range: Sequence[tuple[float, float] | float] | float | None = [60, 60, 0],
    scale_range: float = 0.2,
    prob: float = 0.5,
    gamma: tuple[float, float] | float = (0.5, 1.5),
) -> tuple[Transform, Transform]:
    """Get the data augmentation transforms for classification and regression.

    Args:
        patch_size: Patch size for the view.
        rotate_range: Rotation range (in degrees).
        translate_range: Translation range for augmentation.
        scale_range: Scaling range for augmentation.
        prob: Probability for applying augmentations.
        gamma: Gamma value for contrast adjustment.

    Returns:
        train_transforms: Transforms for training.
        val_transforms: Transforms for validation.
    """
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


class MMDataset(Dataset):
    """Loads M&M NIfTI volumes and returns 2D short-axis slices.
    For MAE pretraining we only need images; for finetune we use labels CSV.

    Args:
        data_root: Path to the root directory containing patient subdirectories.
            (Deprecated: use `root` instead)
        root: Path to the root directory containing patient subdirectories.
        transform: Optional transform to be applied on a sample.
        sample_slices: Number of slices to randomly sample from each volume.
            If None, all slices are used.
        max_subjects: Maximum number of subjects to load. If None, all subjects
            are loaded. Useful for debugging with a smaller dataset.
    """

    def __init__(
        self,
        data_root=None,
        *,
        root=None,
        transform=None,
        sample_slices=None,
        max_subjects=None,
    ):
        if data_root is None and root is None:
            raise ValueError("Either data_root or root must be provided.")
        if data_root is not None and root is not None:
            raise ValueError("Provide only one of data_root or root, not both.")
        self.data_root = Path(data_root if data_root is not None else root)
        self.transform = transform
        self.sample_slices = sample_slices
        self.max_subjects = max_subjects

        # Collect all patient directories
        self.patient_dirs = sorted([p for p in self.data_root.iterdir() if p.is_dir()])
        if not self.patient_dirs:
            raise RuntimeError(f"No patient subdirectories found in {self.data_root}")

        # Limit number of subjects in debug mode
        if self.max_subjects is not None:
            self.patient_dirs = self.patient_dirs[: self.max_subjects]

        # Collect all frame files under each patient
        self.vol_paths = []
        for patient_dir in self.patient_dirs:
            frame_files = [
                p
                for p in patient_dir.glob("*_frame*.nii.gz")
                if re.search(r"_frame\d+\.nii\.gz$", str(p))
            ]
            # frame_files = [p for p in patient_dir.glob("*_frame01.nii.gz") if re.search(r"_frame\d+\.nii\.gz$", str(p))]
            for f in frame_files:
                self.vol_paths.append((patient_dir.name, f))

        if len(self.vol_paths) == 0:
            raise RuntimeError(f"No NIfTI files found in {data_root}.")

        self.patient_slices = {}  # Group slices by patient
        for p in self.vol_paths:
            data = self.load_nifti(str(p[1]))
            if data.ndim != 3:
                raise RuntimeError(
                    "Unexpected NIfTI dimensionality: " + str(data.shape)
                )
            # Determine slice axis and indices
            if data.shape[2] < max(data.shape[0], data.shape[1]):
                num_slices = data.shape[2]
                saxis = 2
            elif data.shape[0] < max(data.shape[1], data.shape[2]):
                num_slices = data.shape[0]
                saxis = 0
            else:
                num_slices = data.shape[1]
                saxis = 1

            slice_indices = list(range(num_slices))
            if self.sample_slices and self.sample_slices < num_slices:
                slice_indices = sorted(random.sample(slice_indices, self.sample_slices))

            frame = str(p[1]).split(".")[0].split("_")[-1]
            ## making data independent at the frame level
            patient_id = p[0] + "_" + frame

            if patient_id not in self.patient_slices:
                self.patient_slices[patient_id] = []
            for s in slice_indices:
                self.patient_slices[patient_id].append((str(p[1]), int(s), int(saxis)))

        self.patient_ids = list(self.patient_slices.keys())

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        slices = self.patient_slices[patient_id]
        imgs = []
        for vol_path, sidx, saxis in slices:
            data = self.load_nifti(vol_path)
            if saxis == 0:
                slice_img = data[sidx, :, :]
            elif saxis == 1:
                slice_img = data[:, sidx, :]
            else:
                slice_img = data[:, :, sidx]

            slice_img = self._normalize_slice(slice_img)
            slice_img = np.expand_dims(slice_img, axis=0)  # 1,H,W
            img_tensor = torch.from_numpy(slice_img).float()

            if self.transform is not None:
                img_tensor = self.transform(img_tensor)

            imgs.append(img_tensor)

        imgs = torch.stack(imgs)  # Stack slices into a single tensor
        return imgs

    @staticmethod
    def _normalize_slice(img):
        img = np.nan_to_num(img, nan=0.0)
        p1 = np.percentile(img, 1)
        p99 = np.percentile(img, 99)
        if p99 - p1 < 1e-3:
            out = img - p1
        else:
            out = (img - p1) / (p99 - p1)
        out = np.clip(out, 0.0, 1.0)
        return out

    @staticmethod
    def load_nifti(path: Path) -> np.ndarray:
        """Load a NIfTI file as float32 numpy array."""
        return nib.load(str(path)).get_fdata(dtype=np.float32)


class ACDCDataset(Dataset):
    def __init__(self, root, transform=None, sample_slices=None):
        self.root = Path(root)
        self.transform = transform
        self.vol_paths = sorted(self.root.glob("*.nii*"))
        self.sample_slices = sample_slices
        self.index = self._build_index()

    def _build_index(self):
        index = []
        for p in self.vol_paths:
            data = nib.load(str(p)).get_fdata()
            n_slices = data.shape[-1]
            slices = range(n_slices)
            if self.sample_slices:
                slices = sorted(random.sample(slices, self.sample_slices))
            for s in slices:
                index.append((p, s))
        return index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        path, s = self.index[i]
        data = nib.load(str(path)).get_fdata()
        slice_img = data[:, :, s]
        slice_img = self._normalize(slice_img)
        img = torch.from_numpy(slice_img).unsqueeze(0).float()  # 1,H,W
        if self.transform:
            img = self.transform(img)
        return img

    @staticmethod
    def _normalize(img):
        p1, p99 = np.percentile(img, [1, 99])
        img = np.clip((img - p1) / (p99 - p1), 0, 1)
        return img


# .py
