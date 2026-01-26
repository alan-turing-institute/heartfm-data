"""Example script to reconstruct masked patches for M&Ms dataset (SAX only)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk  # noqa: N813
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd

from cinema import patchify, unpatchify
from cinema.mae.mae_mnm import CineMA, get_model
from omegaconf import OmegaConf
from safetensors.torch import load_file


def plot_mae_reconstruction_sax(
    image: np.ndarray,
    reconstructed: np.ndarray,
    mask: np.ndarray,
    filepath: Path,
) -> None:
    """Plot MAE reconstruction for SAX images only.

    Args:
        image: Original SAX image (x, y, z)
        reconstructed: Reconstructed SAX image (x, y, z)
        mask: Binary mask showing masked regions (x, y, z)
        filepath: path to save the PNG file.
    """
    n_slices = image.shape[-1]
    n_cols = 4
    n_rows = n_slices

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3), dpi=150)

    # Make axs 2D even if there's only one slice
    if n_slices == 1:
        axs = axs[np.newaxis, :]

    for slice_idx in range(n_slices):
        img_slice = image[..., slice_idx]
        recon_slice = reconstructed[..., slice_idx]
        mask_slice = mask[..., slice_idx]

        # Masked image: show only unmasked regions
        masked_slice = (1 - mask_slice) * img_slice

        # Error: absolute difference
        error_slice = np.abs(recon_slice - img_slice)

        # Plot columns: Original | Masked | Reconstructed | Error
        axs[slice_idx, 0].imshow(img_slice, cmap="gray", vmin=0, vmax=1)
        axs[slice_idx, 0].set_ylabel(f"Slice {slice_idx}", fontsize=10)

        axs[slice_idx, 1].imshow(masked_slice, cmap="gray", vmin=0, vmax=1)
        axs[slice_idx, 2].imshow(recon_slice, cmap="gray", vmin=0, vmax=1)
        axs[slice_idx, 3].imshow(error_slice, cmap="hot", vmin=0, vmax=0.5)

        # Column titles only on first row
        if slice_idx == 0:
            axs[slice_idx, 0].set_title("Original", fontsize=12)
            axs[slice_idx, 1].set_title("Masked (75%)", fontsize=12)
            axs[slice_idx, 2].set_title("Reconstructed", fontsize=12)
            axs[slice_idx, 3].set_title("Error", fontsize=12)

        # Remove ticks
        for col_idx in range(n_cols):
            axs[slice_idx, col_idx].set_xticks([])
            axs[slice_idx, col_idx].set_yticks([])

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reconstruction visualization to {filepath}")


def reconstruct_sax_image(
    batch: dict[str, torch.Tensor],
    pred_dict: dict[str, torch.Tensor],
    enc_mask_dict: dict[str, torch.Tensor],
    patch_size: tuple[int, ...],
    grid_size: tuple[int, ...],
    original_n_slices: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct SAX image from predicted patches.

    Args:
        batch: Dictionary with 'sax' key containing image tensor
        pred_dict: Dictionary with 'sax' key containing predicted patches
        enc_mask_dict: Dictionary with 'sax' key containing mask
        patch_size: Patch size for SAX (e.g., (4, 4, 1))
        grid_size: Grid size for SAX
        original_n_slices: Original number of slices before padding

    Returns:
        Tuple of (reconstructed_image, mask) as numpy arrays
    """
    view = "sax"

    # Patchify the original image
    patches = patchify(image=batch[view], patch_size=patch_size)

    # Replace masked patches with predictions
    patches[enc_mask_dict[view]] = pred_dict[view]

    # Create binary mask showing which patches were masked
    masks = torch.zeros_like(patches)
    masks[enc_mask_dict[view]] = 1
    masks = unpatchify(masks, patch_size=patch_size, grid_size=grid_size)

    # Reconstruct full image
    reconstructed = unpatchify(patches, patch_size=patch_size, grid_size=grid_size)

    # Convert to numpy and remove padding
    reconstructed_np = reconstructed.detach().to(torch.float32).cpu().numpy()[0, 0]
    mask_np = masks.detach().to(torch.float32).cpu().numpy()[0, 0]

    # Crop to original number of slices
    reconstructed_np = reconstructed_np[..., :original_n_slices]
    mask_np = mask_np[..., :original_n_slices]

    return reconstructed_np, mask_np


def run(
    ckpt_path: Path,
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    frame_idx: int = 0,
    enc_mask_ratio: float = 0.75,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> None:
    """Run MAE reconstruction on M&Ms data.

    Args:
        ckpt_path: Path to checkpoint file (e.g., ckpt_0.safetensors)
        config_path: Path to config file
        data_path: Path to M&Ms SAX NIfTI file (e.g., patient_id_sax_t.nii.gz)
        output_dir: Directory to save output visualizations
        frame_idx: Which time frame to reconstruct
        enc_mask_ratio: Masking ratio (default 0.75 = 75% masked)
        device: Device to run on
        dtype: Data type for computation
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config and model
    print(f"Loading model from {ckpt_path}")
    config = OmegaConf.load(config_path)
    model = get_model(config)

    # Load SafeTensors format
    checkpoint = load_file(ckpt_path, device="cpu")
    # SafeTensors directly returns the state dict
    model.load_state_dict(checkpoint)

    model.eval()
    model.to(device)
    print(f"Model loaded successfully on {device}")

    # Define transforms (same as training)
    transform = Compose(
        [
            ScaleIntensityd(keys="sax"),
            SpatialPadd(keys="sax", spatial_size=(192, 192, 16), method="end"),
        ]
    )

    # Load M&Ms SAX image
    print(f"Loading M&Ms image from {data_path}")
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(data_path))
    reader.ReadImageInformation()

    size = list(reader.GetSize())  # (x, y, z, t)
    n_frames = size[-1]

    if frame_idx >= n_frames:
        print(f"Warning: frame_idx {frame_idx} >= n_frames {n_frames}, using frame 0")
        frame_idx = 0

    # Extract single frame
    size[-1] = 1
    reader.SetExtractIndex([0, 0, 0, frame_idx])
    reader.SetExtractSize(size)
    image = reader.Execute()

    # Convert to numpy and torch
    image_np = np.transpose(sitk.GetArrayFromImage(image))  # (x, y, z, 1) -> (x, y, z)
    image_np = image_np[..., 0]  # Remove singleton time dimension
    original_n_slices = image_np.shape[-1]

    print(f"Loaded image with shape {image_np.shape} (frame {frame_idx}/{n_frames-1})")

    # Prepare batch
    batch = {"sax": torch.from_numpy(image_np[None, ...])}  # Add channel dim
    batch = transform(batch)
    batch = {k: v[None, ...].to(device=device, dtype=dtype) for k, v in batch.items()}

    print(f"Input shape after padding: {batch['sax'].shape}")

    # Forward pass
    print(f"Running inference with {enc_mask_ratio*100}% masking...")
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()),
    ):
        _, pred_dict, enc_mask_dict, _ = model(batch, enc_mask_ratio=enc_mask_ratio)

    # Get grid size from model
    grid_size = model.enc_down_dict["sax"].patch_embed.grid_size
    patch_size = model.dec_patch_size_dict["sax"]

    print(f"Patch size: {patch_size}, Grid size: {grid_size}")

    # Reconstruct
    reconstructed_np, mask_np = reconstruct_sax_image(
        batch=batch,
        pred_dict=pred_dict,
        enc_mask_dict=enc_mask_dict,
        patch_size=patch_size,
        grid_size=grid_size,
        original_n_slices=original_n_slices,
    )

    # Get original image for comparison
    original_np = batch["sax"].detach().to(torch.float32).cpu().numpy()[0, 0]
    original_np = original_np[..., :original_n_slices]

    # Visualize
    patient_id = data_path.stem.replace("_sax_t", "")
    output_path = output_dir / f"mae_reconstruction_{patient_id}_frame{frame_idx}.png"

    plot_mae_reconstruction_sax(
        image=original_np,
        reconstructed=reconstructed_np,
        mask=mask_np,
        filepath=output_path,
    )

    print(f"Done! Reconstruction saved to {output_path}")


if __name__ == "__main__":
    # Setup device
    dtype, device = torch.float32, torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16

    # Define paths - ADJUST THESE TO YOUR SETUP
    ckpt_path = Path("pretrain_mae_mnms/ckpt/ckpt_2.safetensors")  # Your checkpoint
    config_path = Path("cinema/mae/config_mnm_mae.yaml")  # Your config
    data_dir = Path(
        "./cinema_datasets/MnM/processed_all_frames/all_data"
    )  # Your processed data
    output_dir = Path("mae_reconstructions_mnms")  # Where to save outputs

    # Pick a patient to visualize
    # Example: use the first patient in the directory
    patient_dirs = list(data_dir.glob("*/"))
    if not patient_dirs:
        print(f"No patient directories found in {data_dir}")
        exit(1)

    patient_dir = patient_dirs[0]
    patient_id = patient_dir.name
    data_path = patient_dir / f"{patient_id}_sax_t.nii.gz"

    if not data_path.exists():
        print(f"Data file not found: {data_path}")
        exit(1)

    print(f"Using patient: {patient_id}")

    # Run reconstruction on multiple frames for this patient
    for frame_idx in [0, 5, 10]:  # ED, mid, ES frames (adjust based on your data)
        run(
            ckpt_path=ckpt_path,
            config_path=config_path,
            data_path=data_path,
            output_dir=output_dir,
            frame_idx=frame_idx,
            enc_mask_ratio=0.75,
            device=device,
            dtype=dtype,
        )
