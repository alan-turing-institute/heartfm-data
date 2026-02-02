from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from heartfm.models.base import BaseModelBackend, ForwardOutput, ModelConfig, Stage
from heartfm.models.registry import register_model


@register_model("cinema")
class CinemaBackend(BaseModelBackend):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        params = config.params or {}
        self.mask_ratio = float(params.get("enc_mask_ratio", params.get("mask_ratio", 0.75)))
        self.views = params.get("views", ["sax"])
        self.checkpoint = params.get("checkpoint")
        self._ensure_dependencies()
        from heartfm.models.cinema_factory import build_cinema_model

        self.model = build_cinema_model(params)

    def _ensure_dependencies(self) -> None:
        try:
            import cinema  # noqa: F401
        except ImportError as exc:  # pragma: no cover - handled during runtime
            raise RuntimeError(
                "Cinema backend requires the 'cinema' package. Install extras or check PYTHONPATH."
            ) from exc

    def setup(self, resources: Mapping[str, Any] | None = None) -> None:
        super().setup(resources)
        ckpt = self.checkpoint or (self.config.params or {}).get("checkpoint")
        if not ckpt and self.resources:
            ckpt = self.resources.get("checkpoint")
        if ckpt:
            path = Path(ckpt)
            if path.is_file():
                state = torch.load(path, map_location="cpu")
                self.model.load_state_dict(state, strict=False)

    def train_step(self, batch: Any, stage: Stage = Stage.TRAIN) -> ForwardOutput:
        self.model.train(True)
        loss, recon, _, metrics = self.model(batch, self.mask_ratio)
        loss = loss.mean()
        preds = self._format_recon(batch, recon)
        return ForwardOutput(loss=loss, preds=preds, extra=metrics)

    def eval_step(self, batch: Any, stage: Stage = Stage.EVAL) -> ForwardOutput:
        self.model.eval()
        with torch.no_grad():
            loss, recon, _, metrics = self.model(batch, self.mask_ratio)
            loss = loss.mean()
        preds = self._format_recon(batch, recon)
        return ForwardOutput(loss=loss, preds=preds, extra=metrics)

    def save_outputs(
        self,
        batch: Any,
        output: ForwardOutput,
        output_dir: Path,
        stage: Stage,
        step: int,
    ) -> None:
        if not output.preds:
            return
        payload = {k: v.detach().cpu() for k, v in output.preds.items() if torch.is_tensor(v)}
        if not payload:
            return
        torch.save(
            {
                "preds": payload,
                "metrics": output.extra or {},
                "stage": stage.name,
                "step": step,
            },
            output_dir / f"{stage.name.lower()}_cinema_outputs_{step:05d}.pt",
        )

    def _format_recon(self, batch: Any, recon: Any) -> dict[str, torch.Tensor] | None:
        if recon is None:
            return None
        if isinstance(recon, dict):
            return {
                k: (v.detach() if torch.is_tensor(v) else torch.as_tensor(v)).float()
                for k, v in recon.items()
            }
        key = self.views[0] if self.views else "recon"
        tensor = (recon if torch.is_tensor(recon) else torch.as_tensor(recon)).float()
        return {key: tensor}
