import torch
import numpy as np
import nibabel as nib
from pathlib import Path
from torch.utils.data import Dataset
import random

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
