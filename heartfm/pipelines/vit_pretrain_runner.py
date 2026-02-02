from __future__ import annotations

from typing import Mapping

import torch
from torch.utils.tensorboard import SummaryWriter

from heartfm.models.base import Stage
from heartfm.pipelines.base_runner import BaseRunner


def _move_to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_move_to_device(v, device) for v in batch)
    return batch


def _batch_size(batch) -> int:
    if torch.is_tensor(batch):
        return batch.size(0)
    if isinstance(batch, dict):
        for v in batch.values():
            return _batch_size(v)
    if isinstance(batch, (list, tuple)) and batch:
        return _batch_size(batch[0])
    raise ValueError("Unable to infer batch size")


class ViTPretrainRunner(BaseRunner):
    def _log_images(self, stage: str, epoch: int, batch, output):
        if not self.writer:
            return
        images = batch if torch.is_tensor(batch) else next(iter(batch.values()))
        recon = output.preds.get("recon") if output.preds else None
        if recon is None:
            return
        self.writer.add_images(f"{stage}/input", images[:2], epoch)
        self.writer.add_images(f"{stage}/recon", recon[:2], epoch)

    def run_epoch(self, loader, train: bool = True) -> Mapping[str, float]:
        total_loss = 0.0
        n = 0
        for batch in loader:
            batch = _move_to_device(batch, self.device)
            if train:
                self.optimizer.zero_grad()
                output = self.model.train_step(batch, Stage.TRAIN)
                output.loss.backward()
                self.optimizer.step()
                self._log_images("train", 0, batch, output)
            else:
                output = self.model.eval_step(batch, Stage.EVAL)
                self._log_images("val", 0, batch, output)
            size = _batch_size(batch)
            total_loss += float(output.loss.detach().cpu().item()) * size
            n += size
        return {"loss": total_loss / max(1, n)}
