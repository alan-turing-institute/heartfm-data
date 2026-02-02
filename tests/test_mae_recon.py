"""Tests for MAE reconstruction utilities."""

from pathlib import Path
import numpy as np
import pytest
import matplotlib.pyplot as plt

from heartfm.cinema_scripts.utils.mae_recon import plot_mae_reconstruction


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
