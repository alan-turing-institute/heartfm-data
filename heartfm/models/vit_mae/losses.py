from __future__ import annotations

import torch
from torch.nn import functional as F


def mae_reconstruction_loss(preds: torch.Tensor, imgs: torch.Tensor, mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Compute MAE reconstruction loss over masked patches only."""
    bsz, channels, height, width = imgs.shape
    patches = imgs.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.contiguous().view(bsz, channels, height // patch_size, width // patch_size, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(bsz, -1, channels * patch_size * patch_size)
    mask = mask.bool()
    if mask.sum() == 0:
        return torch.zeros((), device=imgs.device)
    pred_masked = preds[mask]
    target_masked = patches[mask]
    return F.mse_loss(pred_masked, target_masked)

