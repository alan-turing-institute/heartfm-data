from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import torch


def visualize_reconstruction(imgs: torch.Tensor, preds: torch.Tensor, mask: torch.Tensor, patch_size: int, save_path: Path) -> None:
    bsz, _, height, width = imgs.shape
    grid = height // patch_size
    preds = preds.view(bsz, grid, grid, patch_size, patch_size).permute(0, 1, 3, 2, 4)
    preds = preds.reshape(bsz, 1, height, width)
    mask = mask.view(bsz, grid, grid).unsqueeze(1)
    mask = mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    for idx in range(min(2, bsz)):
        original = imgs[idx].cpu().numpy().squeeze()
        reconstructed = preds[idx].cpu().detach().numpy().squeeze()
        blend = original * (1 - mask[idx].cpu().numpy().squeeze()) + reconstructed * mask[idx].cpu().numpy().squeeze()
        plt.figure(figsize=(12, 4))
        for col, data, title in ((1, original, "Original"), (2, blend, "Masked/Reconstructed"), (3, reconstructed, "Reconstruction")):
            plt.subplot(1, 3, col)
            plt.title(title)
            plt.imshow(data, cmap="gray")
            plt.axis("off")
        plt.savefig(str(save_path.with_name(f"{save_path.name}_image_{idx}.png")))
        plt.close()


def decode_predictions(preds: torch.Tensor, patch_size: int, channels: int = 1) -> torch.Tensor:
    bsz, num_patches, patch_dim = preds.shape
    grid = int(math.sqrt(num_patches))
    if grid * grid != num_patches:
        raise ValueError("Number of patches must be a perfect square")
    expected_dim = channels * patch_size * patch_size
    if patch_dim != expected_dim:
        raise ValueError("Patch dimension does not match channels * patch_size^2")
    patches = preds.view(bsz, num_patches, channels, patch_size, patch_size)
    patches = patches.view(bsz, grid, grid, channels, patch_size, patch_size)
    patches = patches.permute(0, 3, 1, 4, 2, 5)
    return patches.reshape(bsz, channels, grid * patch_size, grid * patch_size)
