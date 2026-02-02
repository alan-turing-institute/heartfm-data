from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any, Mapping

import torch

from heartfm.models.vit_mae.losses import mae_reconstruction_loss
from heartfm.models.vit_mae.model import MAE
from heartfm.models.base import BaseModelBackend, ForwardOutput, ModelConfig, Stage
from heartfm.models.registry import register_model


@dataclass(slots=True)
class ViTMAEParams:
    img_size: int = 192
    patch_size: int = 16
    embed_dim: int = 256
    encoder_depth: int = 8
    encoder_heads: int = 8
    decoder_dim: int = 256
    decoder_depth: int = 4
    mask_ratio: float = 0.75
    in_chans: int = 1
    checkpoint: str | None = None


@register_model("vit_mae")
class ViTMAEBackend(BaseModelBackend):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        params = ViTMAEParams(**(config.params or {}))
        self.model = MAE(
            img_size=params.img_size,
            patch_size=params.patch_size,
            in_chans=params.in_chans,
            embed_dim=params.embed_dim,
            encoder_depth=params.encoder_depth,
            encoder_heads=params.encoder_heads,
            decoder_dim=params.decoder_dim,
            decoder_depth=params.decoder_depth,
            mask_ratio=params.mask_ratio,
        )
        self.patch_size = params.patch_size
        self.mask_ratio = params.mask_ratio
        self.checkpoint = params.checkpoint

    def setup(self, resources: Mapping[str, Any] | None = None) -> None:
        super().setup(resources)
        ckpt = self.checkpoint
        if not ckpt and self.config.params:
            ckpt = self.config.params.get("checkpoint")
        if not ckpt and self.resources:
            ckpt = self.resources.get("checkpoint")
        if ckpt:
            path = Path(ckpt)
            if path.is_file():
                state = torch.load(path, map_location="cpu")
                self.model.load_state_dict(state)

    def train_step(self, batch: torch.Tensor, stage: Stage = Stage.TRAIN) -> ForwardOutput:
        self.model.train()
        images = batch.to(self.device)
        preds, mask = self.model(images)
        loss = mae_reconstruction_loss(preds, images, mask, self.patch_size)
        recon = self.decode_visible_patches(preds, mask, self.patch_size)
        return ForwardOutput(loss=loss, preds={"recon": recon}, extra={"mask_ratio": self.mask_ratio})

    def eval_step(self, batch: torch.Tensor, stage: Stage = Stage.EVAL) -> ForwardOutput:
        self.model.eval()
        with torch.no_grad():
            images = batch.to(self.device)
            preds, mask = self.model(images)
            loss = mae_reconstruction_loss(preds, images, mask, self.patch_size)
            recon = self.decode_visible_patches(preds, mask, self.patch_size)
        return ForwardOutput(loss=loss, preds={"recon": recon}, extra={"mask_ratio": self.mask_ratio})

    def save_outputs(
        self,
        batch: Any,
        output: ForwardOutput,
        output_dir: Path,
        stage: Stage,
        step: int,
    ) -> None:
        if not output.preds or "recon" not in output.preds:
            return
        recon = output.preds["recon"].detach().cpu()
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "recon": recon,
                "stage": stage.name,
                "step": step,
            },
            output_dir / f"{stage.name.lower()}_recon_{step:05d}.pt",
        )

    def state_dict(self) -> Mapping[str, Any]:
        return self.model.state_dict()

    @staticmethod
    def decode_visible_patches(preds, mask, patch_size):
        batch, seq_len, patch_dim = preds.shape
        num_patches = mask.shape[1]
        grid = int(sqrt(num_patches))
        device = preds.device

        recon = torch.zeros(batch, 1, grid * patch_size, grid * patch_size, device=device)
        mask_flat = (~mask.bool()).view(batch, num_patches)

        for b in range(batch):
            pred_idx = 0
            visible_positions = mask_flat[b].nonzero(as_tuple=False).flatten()
            for pos in visible_positions:
                i = int(pos.item() // grid)
                j = int(pos.item() % grid)
                patch = preds[b, pred_idx].view(1, patch_size, patch_size)
                h_start, w_start = i * patch_size, j * patch_size
                recon[b, :, h_start : h_start + patch_size, w_start : w_start + patch_size] = patch
                pred_idx += 1
        return recon
