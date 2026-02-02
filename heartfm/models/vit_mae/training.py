from __future__ import annotations

from pathlib import Path

import torch

from heartfm.models.vit_mae.losses import mae_reconstruction_loss
from heartfm.models.vit_mae.visualize import visualize_reconstruction


def pretrain_one_epoch(model, loader, optimizer, device, patch_size, save_path: Path | None = None):
    model.train()
    total_loss = 0.0
    count = 0
    visualized = False
    for imgs in loader:
        imgs = imgs.to(device)
        optimizer.zero_grad()
        preds, mask = model(imgs)
        loss = mae_reconstruction_loss(preds, imgs, mask, patch_size)
        loss.backward()
        optimizer.step()
        batch = imgs.size(0)
        total_loss += loss.item() * batch
        count += batch
        if save_path and not visualized:
            visualize_reconstruction(imgs, preds, mask, patch_size, save_path)
            visualized = True
    return total_loss / max(1, count)


def evaluate(model, loader, device, patch_size, save_path: Path | None = None):
    model.eval()
    total_loss = 0.0
    count = 0
    visualized = False
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device)
            preds, mask = model(imgs)
            loss = mae_reconstruction_loss(preds, imgs, mask, patch_size)
            batch = imgs.size(0)
            total_loss += loss.item() * batch
            count += batch
            if save_path and not visualized:
                visualize_reconstruction(imgs, preds, mask, patch_size, save_path)
                visualized = True
    return total_loss / max(1, count)

