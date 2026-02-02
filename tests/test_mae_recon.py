"""Tests for MAE reconstruction utilities."""

from pathlib import Path
import numpy as np
import pytest
import torch
import matplotlib.pyplot as plt

from heartfm.cinema_scripts.utils.mae_recon import (
    plot_mae_reconstruction,
    reconstruct_images,
)


def test_reconstruct_images_basic():
    """Test that reconstruct_images handles tensors correctly and produces valid outputs."""
    # Create mock batch data with simple dimensions
    batch_size = 1
    channels = 1
    height, width, depth = 64, 64, 8
    patch_h, patch_w, patch_d = 16, 16, 8

    # Calculate grid size and number of patches (3D grid to match 3D patch)
    grid_h, grid_w, grid_d = height // patch_h, width // patch_w, depth // patch_d
    num_patches = grid_h * grid_w * grid_d  # 4 x 4 x 1 = 16 patches
    patch_dim = patch_h * patch_w * patch_d  # 16 * 16 * 8 = 2048

    # Create input batch
    batch = {"sax": torch.rand(batch_size, channels, height, width, depth)}

    # Create encoder mask (simulate 75% masking - 12 out of 16 patches masked)
    enc_mask = torch.zeros(batch_size, num_patches, dtype=torch.bool)
    enc_mask[0, :12] = True  # Mask first 12 patches
    enc_mask_dict = {"sax": enc_mask}

    # Create predictions only for masked patches
    num_masked = enc_mask.sum().item()
    pred_dict = {"sax": torch.rand(num_masked, patch_dim)}

    # Patch and grid size dicts (must have same dimensions)
    patch_size_dict = {"sax": (patch_h, patch_w, patch_d)}
    grid_size_dict = {"sax": (grid_h, grid_w, grid_d)}

    # Number of SAX slices to extract
    sax_slices = 6

    # Run reconstruction
    reconstructed_dict, masks_dict = reconstruct_images(
        batch=batch,
        pred_dict=pred_dict,
        enc_mask_dict=enc_mask_dict,
        patch_size_dict=patch_size_dict,
        grid_size_dict=grid_size_dict,
        sax_slices=sax_slices,
    )

    # Check output structure
    assert "sax" in reconstructed_dict
    assert "sax" in masks_dict

    # Check output types
    assert isinstance(reconstructed_dict["sax"], np.ndarray)
    assert isinstance(masks_dict["sax"], np.ndarray)

    # Check output shapes (should be spatial dimensions × sax_slices)
    assert reconstructed_dict["sax"].shape == (height, width, sax_slices)
    assert masks_dict["sax"].shape == (height, width, sax_slices)

    # Check that masks are binary (0 or 1)
    unique_mask_values = np.unique(masks_dict["sax"])
    assert set(unique_mask_values).issubset({0.0, 1.0})

    # Check that reconstructed values are reasonable (not NaN or inf)
    assert not np.isnan(reconstructed_dict["sax"]).any()
    assert not np.isinf(reconstructed_dict["sax"]).any()

    # Check that at least some regions are masked (mask should have 1s)
    assert np.sum(masks_dict["sax"]) > 0


def test_plot_mae_reconstruction_multiple_slices(tmp_path):
    """Test plotting with different numbers of SAX slices."""
    for num_slices in [2, 5, 8]:
        image_dict = {"sax": np.random.rand(64, 64, num_slices)}
        reconstructed_dict = {"sax": np.random.rand(64, 64, num_slices)}
        masks_dict = {"sax": np.random.rand(64, 64, num_slices)}

        filepath = tmp_path / f"test_recon_{num_slices}_slices.png"

        fig = plot_mae_reconstruction(
            image_dict=image_dict,
            reconstructed_dict=reconstructed_dict,
            masks_dict=masks_dict,
            filepath=filepath,
            fig_suptitle=f"Test with {num_slices} slices",
        )

        # Check correct number of subplots and file creation
        assert len(fig.axes) == num_slices * 4
        assert filepath.exists()
        assert filepath.stat().st_size > 0

        plt.close(fig)
