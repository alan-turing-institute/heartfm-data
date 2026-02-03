from __future__ import annotations

from typing import Mapping

import torch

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


class PretrainRunner(BaseRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_step = 0
        self._val_step = 0

    def _log_images(self, stage: str, batch, output, epoch: int) -> None:
        if not self.writer or not output.preds or "recon" not in output.preds:
            return
        images = batch
        if isinstance(images, dict):
            images = next(iter(images.values()))
        if not torch.is_tensor(images):
            return
        recon = output.preds["recon"]
        if isinstance(recon, dict):
            recon = next(iter(recon.values()))
        if not torch.is_tensor(recon):
            return
        recon = recon.detach().cpu()
        images = images.detach().cpu()
        self.writer.add_images(f"{stage}/input", images[:2], epoch)
        self.writer.add_images(f"{stage}/recon", recon[:2], epoch)

    def run_epoch(self, loader, train: bool = True) -> Mapping[str, float]:
        total_loss = 0.0
        n = 0
        num_batches = len(loader)
        stage_name = "Train" if train else "Val"
        for i, batch in enumerate(loader):
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  [{stage_name}] Batch {i + 1}/{num_batches}, loss: {total_loss / max(1, n):.4f}")
            batch = _move_to_device(batch, self.device)
            if train:
                self.optimizer.zero_grad()
                output = self.model.train_step(batch, Stage.TRAIN)
                output.loss.backward()
                self.optimizer.step()
                self._log_images("train", batch, output, self._train_step)
                self._persist_output(Stage.TRAIN, batch, output, self._train_step)
                self._train_step += 1
            else:
                output = self.model.eval_step(batch, Stage.EVAL)
                self._log_images("val", batch, output, self._val_step)
                self._persist_output(Stage.EVAL, batch, output, self._val_step)
                self._val_step += 1
            size = _batch_size(batch)
            total_loss += float(output.loss.detach().cpu().item()) * size
            n += size
        return {"loss": total_loss / max(1, n)}
