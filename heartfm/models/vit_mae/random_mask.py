from __future__ import annotations

import torch


def get_batch_random_patch_mask(batch_size: int, n_patches: int, mask_ratio: float, device: torch.device | str) -> torch.Tensor:
    if mask_ratio < 0:
        raise ValueError(f"mask_ratio must be positive, got {mask_ratio}")
    if mask_ratio == 0:
        return torch.zeros((batch_size, n_patches), dtype=torch.bool, device=device)
    noise = torch.rand(batch_size, n_patches, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    n_keep = int(n_patches * (1 - mask_ratio))
    mask = torch.ones([batch_size, n_patches], device=device, dtype=torch.bool)
    mask[:, :n_keep] = 0
    return torch.gather(mask, dim=1, index=ids_restore)

