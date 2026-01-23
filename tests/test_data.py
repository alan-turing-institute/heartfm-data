import torch
import numpy as np
import nibabel as nib
from heartfm.data import MMDataset


def test_mm_dataset_loading(tmp_path):
    # Create fake NIfTI volumes laid out as the training data expects
    for i in range(3):
        arr = np.random.rand(128, 128, 10).astype(np.float32) * 1000
        nifti = nib.Nifti1Image(arr, affine=np.eye(4))
        patient_dir = tmp_path / f"patient_{i}"
        patient_dir.mkdir()
        nifti_path = patient_dir / f"patient_{i}_frame01.nii.gz"
        nib.save(nifti, nifti_path)

    ds = MMDataset(data_root=tmp_path)
    assert len(ds.patient_ids) == 3

    # Each dataset item returns all slices for a patient stacked along dim0
    patient_stack = ds[0]
    assert isinstance(patient_stack, torch.Tensor)
    assert patient_stack.ndim == 4
    assert patient_stack.shape[1] == 1
    assert 0.0 <= patient_stack.min() <= patient_stack.max() <= 1.0
    assert not torch.isnan(patient_stack).any()


def test_transform_is_applied(tmp_path):
    arr = np.random.rand(64, 64, 5).astype(np.float32)
    nifti = nib.Nifti1Image(arr, affine=np.eye(4))
    patient_dir = tmp_path / "patient"
    patient_dir.mkdir()
    nib.save(nifti, patient_dir / "patient_frame01.nii.gz")

    called = {}

    def dummy_transform(x):
        called["ok"] = True
        return x * 2

    ds = MMDataset(data_root=tmp_path, sample_slices=1, transform=dummy_transform)
    first = ds[0]
    assert called["ok"]
    assert torch.allclose(first, ds[0])
