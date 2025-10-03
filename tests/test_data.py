import torch
import numpy as np
import nibabel as nib
from pathlib import Path
from heartfm.data import ACDCDataset

def test_acdc_dataset_loading(tmp_path):
    # Create fake NIfTI volumes
    for i in range(3):
        arr = np.random.rand(128, 128, 10).astype(np.float32) * 1000
        nifti = nib.Nifti1Image(arr, affine=np.eye(4))
        nib.save(nifti, tmp_path / f"patient_{i}.nii.gz")

    # Instantiate dataset
    ds = ACDCDataset(root=tmp_path, sample_slices=5)
    assert len(ds) == 3 * 5  # 3 volumes × 5 slices

    # Check first item
    img = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.ndim == 3
    assert img.shape[0] == 1  # single channel
    assert 0.0 <= img.min() and img.max() <= 1.0  # normalized

    # Test slicing and normalization
    for img in ds:
        assert not torch.isnan(img).any()

def test_transform_is_applied(tmp_path):
    arr = np.random.rand(64, 64, 5).astype(np.float32)
    nifti = nib.Nifti1Image(arr, affine=np.eye(4))
    nib.save(nifti, tmp_path / "sample.nii.gz")

    called = {}
    def dummy_transform(x):
        called["ok"] = True
        return x * 2

    ds = ACDCDataset(root=tmp_path, transform=dummy_transform)
    out = ds[0]
    assert called["ok"]
    assert torch.allclose(out, ds[0])
