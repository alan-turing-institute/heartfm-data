from torch.utils.data import DataLoader, RandomSampler
import re
import torch.nn.functional as F
import pandas as pd
# mmms2_frame_data.py
from pathlib import Path
from typing import List, Optional
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
import random

def patient_collate_fn(batch):
    # Batch is a list of (imgs, labels) tuples
    #imgs = [item[0] for item in batch]  # List of tensors
    imgs = torch.cat(batch, dim=0)  # Concatenate all images
    return imgs

def get_transforms(img_size):
    def train_transform(tensor):
        tensor = F.interpolate(tensor.unsqueeze(0), size=(img_size, img_size), mode='bilinear', align_corners=False).squeeze(0)
        if random.random() > 0.5:
            tensor = tensor.flip(-1)
        if random.random() > 0.5:
            tensor = tensor.flip(-2)
        mean = tensor.mean(); std = tensor.std()
        if std.item() < 1e-6: std = 1.0
        tensor = (tensor - mean) / (std + 1e-6)
        return tensor
    def val_transform(tensor):
        tensor = F.interpolate(tensor.unsqueeze(0), size=(img_size, img_size), mode='bilinear', align_corners=False).squeeze(0)
        mean = tensor.mean(); std = tensor.std()
        if std.item() < 1e-6: std = 1.0
        tensor = (tensor - mean) / (std + 1e-6)
        return tensor
    return train_transform, val_transform

class MMDataset(Dataset):
    """Loads M&M NIfTI volumes and returns 2D short-axis slices.
    For MAE pretraining we only need images; for finetune we use labels CSV.
    """
    def __init__(self, data_root, transform=None, sample_slices=None):
        self.data_root = Path(data_root)
        self.transform = transform
        self.sample_slices = sample_slices

        # Collect all patient directories
        self.patient_dirs = sorted([p for p in self.data_root.iterdir() if p.is_dir()])
        if not self.patient_dirs:
            raise RuntimeError(f"No patient subdirectories found in {self.data_root}")

        # Collect all frame files under each patient
        self.vol_paths = []
        for patient_dir in self.patient_dirs:
            frame_files = [p for p in patient_dir.glob("*_frame*.nii.gz") if re.search(r"_frame\d+\.nii\.gz$", str(p))]
           #frame_files = [p for p in patient_dir.glob("*_frame01.nii.gz") if re.search(r"_frame\d+\.nii\.gz$", str(p))]
            for f in frame_files:
                self.vol_paths.append((patient_dir.name, f))

        if len(self.vol_paths) == 0:
            raise RuntimeError(f'No NIfTI files found in {data_root}.')

        self.patient_slices = {}  # Group slices by patient
        for p in self.vol_paths:
            data = self.load_nifti(str(p[1]))
            if data.ndim != 3:
                raise RuntimeError('Unexpected NIfTI dimensionality: ' + str(data.shape))
            # Determine slice axis and indices
            if data.shape[2] < max(data.shape[0], data.shape[1]):
                num_slices = data.shape[2];
                saxis = 2
            elif data.shape[0] < max(data.shape[1], data.shape[2]):
                num_slices = data.shape[0];
                saxis = 0
            else:
                num_slices = data.shape[1];
                saxis = 1

            slice_indices = list(range(num_slices))
            if self.sample_slices and self.sample_slices < num_slices:
                slice_indices = sorted(random.sample(slice_indices, self.sample_slices))

            patient_id = p[0]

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
        self.vol_paths = sorted(self.root.glob('*.nii*'))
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
