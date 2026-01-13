import torch
from torch.nn import functional as F


# ---------------------- Training / Finetune utilities ----------------------
def mae_reconstruction_loss(preds, imgs, mask, patch_size):
    # preds: B, N, patch_px
    # imgs: B, C, H, W
    B, C, H, W = imgs.shape
    p = patch_size
    gh = H // p
    gw = W // p
    # unfold imgs into patches (B, N, patch_px)
    patches = imgs.unfold(2, p, p).unfold(3, p, p)
    patches = patches.contiguous().view(B, C, gh, gw, p, p)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(B, gh * gw, C * p * p)
    # compute loss only on masked patches
    mask = mask.bool()
    if mask.sum() == 0:
        return torch.tensor(0.0, device=imgs.device)
    pred_masked = preds[mask]
    target_masked = patches[mask]
    loss = F.mse_loss(pred_masked, target_masked)
    return loss
