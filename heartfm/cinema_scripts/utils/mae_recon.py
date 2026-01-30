"""Example script to reconstruct masked patches from M&M dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk  # noqa: N813
from omegaconf import OmegaConf
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd

from cinema import CineMA, patchify, unpatchify
from cinema.mae.mae import get_model
import argparse
from safetensors.torch import load_file


def prepare_for_recon_and_plotting(
    model: CineMA,
    batch: dict[str, torch.Tensor],
    pred_dict: dict[str, torch.Tensor],
    enc_mask_dict: dict[str, torch.Tensor],
    sax_slices: int,
    filepath: Path,
    fig_suptitle: str,
) -> plt.Figure:
    """Prepare model for reconstruction and plotting."""

    # If the directory for the filepath does not exist, create it
    if not filepath.parent.exists():
        filepath.parent.mkdir(parents=True, exist_ok=True)

    grid_size_dict = {
        k: v.patch_embed.grid_size for k, v in model.enc_down_dict.items()
    }
    reconstructed_dict, masks_dict = reconstruct_images(
        batch,
        pred_dict,
        enc_mask_dict,
        model.dec_patch_size_dict,
        grid_size_dict,
        sax_slices,
    )
    batch = {
        k: v.detach().to(torch.float32).cpu().numpy()[0, 0] for k, v in batch.items()
    }
    batch["sax"] = batch["sax"][..., :sax_slices]

    # visualize
    fig = plot_mae_reconstruction(
        batch,
        reconstructed_dict,
        masks_dict,
        filepath,
        fig_suptitle=fig_suptitle,
    )
    # plt.show(block=True)

    return fig


def plot_mae_reconstruction(
    image_dict: dict[str, torch.Tensor],
    reconstructed_dict: dict[str, torch.Tensor],
    masks_dict: dict[str, torch.Tensor],
    filepath: Path,
    fig_suptitle: str,
) -> plt.Figure:
    """Plot MAE reconstruction.

    Args:
        image_dict: Dictionary of original images
        reconstructed_dict: Dictionary of reconstructed images
        masks_dict: Dictionary of masks
        filepath: path to save the PNG file.
        fig_suptitle: Title for the figure.

    Returns:
        The matplotlib figure object for use with TensorBoard or other logging
    """
    sax_slices = image_dict["sax"].shape[-1]
    n_rows = sax_slices
    n_cols = 4
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2), dpi=300)

    # Add title with checkpoint path
    if fig_suptitle is not None:
        fig.suptitle(fig_suptitle, fontsize=10, y=0.995)

    for i, view in enumerate(["sax"]):
        reconstructed = reconstructed_dict[view]
        image = image_dict[view]
        masked = (1 - masks_dict[view]) * image
        error = np.abs(reconstructed - image)

        if view == "sax":
            for j in range(sax_slices):
                axs[j, 0].set_ylabel(f"SAX slice {j}")
                axs[j, 0].imshow(image[..., j], cmap="gray")
                axs[j, 1].imshow(masked[..., j], cmap="gray")
                axs[j, 2].imshow(reconstructed[..., j], cmap="gray")
                axs[j, 3].imshow(error[..., j], cmap="gray")

            if i == 0:
                axs[i, 0].set_title("Original")
                axs[i, 1].set_title("Masked")
                axs[i, 2].set_title("Reconstructed")
                axs[i, 3].set_title("Error")
    # remove the x and y ticks
    for i in range(n_rows):
        for j in range(n_cols):
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    return fig


def reconstruct_images(
    batch: dict[str, torch.Tensor],
    pred_dict: dict[str, torch.Tensor],
    enc_mask_dict: dict[str, torch.Tensor],
    patch_size_dict: dict[str, tuple[int, ...]],
    grid_size_dict: dict[str, tuple[int, ...]],
    sax_slices: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reconstruct images from predicted patches."""
    reconstructed_dict = {}
    masks_dict = {}
    for view in ["sax"]:
        patches = patchify(image=batch[view], patch_size=patch_size_dict[view])
        patches[enc_mask_dict[view]] = pred_dict[view]
        masks = torch.zeros_like(patches)
        masks[enc_mask_dict[view]] = 1
        masks = unpatchify(
            masks, patch_size=patch_size_dict[view], grid_size=grid_size_dict[view]
        )
        reconstructed = unpatchify(
            patches,
            patch_size=patch_size_dict[view],
            grid_size=grid_size_dict[view],
        )
        reconstructed_dict[view] = (
            reconstructed.detach().to(torch.float32).cpu().numpy()[0, 0]
        )
        masks_dict[view] = masks.detach().to(torch.float32).cpu().numpy()[0, 0]
    reconstructed_dict["sax"] = reconstructed_dict["sax"][..., :sax_slices]
    masks_dict["sax"] = masks_dict["sax"][..., :sax_slices]
    return reconstructed_dict, masks_dict


def run(
    ckpt_path: Path,
    config_path: Path,
    img_path: Path,
    output_dir: Path,
    patient_id: str,
    frame_idx: int = 0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> None:
    """Run MAE reconstruction on M&Ms data.

    Args:
        ckpt_path: Path to checkpoint file (e.g., ckpt_0.safetensors)
        config_path: Path to config file
        data_path: Path to M&Ms SAX NIfTI file (e.g., patient_id_sax_t.nii.gz)
        output_dir: Directory to save output visualizations
        patient_id: Patient ID to include in output filename
        frame_idx: Which time frame to reconstruct
        device: Device to run on
        dtype: Data type for computation
    """

    # Get the epoch number from the checkpoint filename
    epoch_num = ckpt_path.stem.split("_")[-1]
    print(f"Reconstructing frame {frame_idx} using model from epoch {epoch_num}")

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

    # (x, y, z, t) for SAX and (x, y, 1, t) for LAX
    sax_image = np.transpose(sitk.GetArrayFromImage(sitk.ReadImage(img_path)))

    image_dict = {
        "sax": sax_image[None, ...],
    }
    batch = {k: torch.from_numpy(v) for k, v in image_dict.items()}

    # forward
    sax_slices = batch["sax"].shape[-1]
    batch = transform(batch)
    batch = {k: v[None, ...].to(device=device, dtype=dtype) for k, v in batch.items()}
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()),
    ):
        _, pred_dict, enc_mask_dict, _ = model(batch, enc_mask_ratio=0.75)

    filepath = (
        output_dir / f"mae_recon_{patient_id}_epoch_{epoch_num}_frame{frame_idx}.png"
    )
    fig_suptitle = "Checkpoint:" + ckpt_path.name

    prepare_for_recon_and_plotting(
        model=model,
        batch=batch,
        pred_dict=pred_dict,
        enc_mask_dict=enc_mask_dict,
        sax_slices=sax_slices,
        filepath=filepath,
        fig_suptitle=fig_suptitle,
    )


if __name__ == "__main__":
    dtype, device = torch.float32, torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16

    parser = argparse.ArgumentParser(description="Run MAE reconstruction")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="outputs/cinema/pretrain/2026-01-25_06-59-07/checkpoints/ckpt_49.safetensors",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./datasets/processed_camila/MnM/test/",
        help="Path to processed data directory",
    )
    parser.add_argument(
        "--patient_id",
        type=str,
        default="A5P5W0",
        help="Patient ID to process",
    )

    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_path)
    config_path = ckpt_path.parent.parent / ".hydra" / "config.yaml"
    data_dir = Path(args.data_dir)  # Your processed data
    output_dir = ckpt_path.parent.parent / "recon"  # Where to save outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run reconstruction on multiple frames for this patient
    for frame_idx in [0, 5, 10]:

        # Pick a patient to visualize
        img_path = (
            data_dir
            / args.patient_id
            / f"{args.patient_id}_frame{frame_idx:02d}.nii.gz"
        )

        if not img_path.exists():
            print(f"Data file not found: {img_path}")
            exit(1)

        print(f"Using patient: {args.patient_id}")

        run(
            ckpt_path=ckpt_path,
            config_path=config_path,
            img_path=img_path,
            output_dir=output_dir,
            patient_id=args.patient_id,
            frame_idx=frame_idx,
            device=device,
            dtype=dtype,
        )
