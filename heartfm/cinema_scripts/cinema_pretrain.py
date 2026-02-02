"""A minimalist script to perform pretraining on UKB dataset."""

from __future__ import annotations

from csv import reader
import os
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import matplotlib.pyplot as plt
import nibabel as nib
import random
import re
import numpy as np
import SimpleITK as sitk  # noqa: N813
import torch
from monai.data import Dataset
from monai.transforms import (
    Compose,
    RandZoomd,
    RandZoom,
    ScaleIntensityd,
    ScaleIntensity,
    SpatialPadd,
    SpatialPad,
)
from safetensors.torch import save_file
from timm.optim import param_groups_weight_decay
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.tensorboard import SummaryWriter

from cinema import UKB_N_FRAMES
from cinema.device import get_amp_dtype_and_device
from cinema.log import get_logger
from cinema.mae.mae import CineMA, get_model
from cinema.optim import (
    GradScaler,
    adjust_learning_rate,
)

from heartfm.cinema_scripts.utils.mae_recon import (
    reconstruct_images,
    plot_mae_reconstruction,
    prepare_for_recon_and_plotting,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig
logger = get_logger(__name__)
logger.propagate = True  # Allow Hydra to capture logs
# logger.setLevel("DEBUG")


class MMDataset(Dataset):
    """Loads M&M NIfTI volumes and returns 2D short-axis slices.
    For MAE pretraining we only need images; for finetune we use labels CSV.
    """

    def __init__(
        self, data_root, transform=None, sample_slices=None, max_subjects=None
    ):
        self.data_root = Path(data_root)
        self.transform = transform
        self.sample_slices = sample_slices
        self.max_subjects = max_subjects

        # Collect all patient directories
        self.patient_dirs = sorted([p for p in self.data_root.iterdir() if p.is_dir()])
        if not self.patient_dirs:
            raise RuntimeError(f"No patient subdirectories found in {self.data_root}")

        # Limit number of subjects in debug mode
        if self.max_subjects is not None:
            self.patient_dirs = self.patient_dirs[: self.max_subjects]
            logger.info(f"Debug mode: Limited to {len(self.patient_dirs)} subjects")

        # Collect all frame files under each patient
        self.vol_paths = []

        for patient_dir in self.patient_dirs:
            frame_files = [
                p
                for p in patient_dir.glob("*_frame*.nii.gz")
                if re.search(r"_frame\d+\.nii\.gz$", str(p))
            ]
            # frame_files = [p for p in patient_dir.glob("*_frame01.nii.gz") if re.search(r"_frame\d+\.nii\.gz$", str(p))]
            for f in frame_files:
                self.vol_paths.append((patient_dir.name, f))

        if len(self.vol_paths) == 0:
            raise RuntimeError(f"No NIfTI files found in {data_root}.")

        self.patient_slices = {}  # Group slices by patient

        reader = sitk.ImageFileReader()
        for p in self.vol_paths:
            reader.SetFileName(str(p[1]))
            reader.ReadImageInformation()
            size = list(reader.GetSize())
            # logger.debug(f"1. Image size from SimpleITK: {size}.")
            z_dim = 2
            num_slices = size[z_dim]

            slice_indices = list(range(num_slices))
            if self.sample_slices and self.sample_slices < num_slices:
                slice_indices = sorted(random.sample(slice_indices, self.sample_slices))

            frame = str(p[1]).split(".")[0].split("_")[-1]
            ## making data independent at the frame level
            patient_id = p[0] + "_" + frame

            if patient_id not in self.patient_slices:
                self.patient_slices[patient_id] = []
            for s in slice_indices:
                self.patient_slices[patient_id].append(
                    (str(p[1]), int(s), int(z_dim))
                )  # (file_path, slice_index, slice_axis)

        self.patient_ids = list(self.patient_slices.keys())

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        slices = self.patient_slices[patient_id]
        imgs = []
        reader = sitk.ImageFileReader()
        for vol_path, sidx, saxis in slices:
            # data= self.load_nifti(vol_path)
            # if saxis == 0:
            #     slice_img = data[sidx, :, :]
            # elif saxis == 1:
            #     slice_img = data[:, sidx, :]
            # else:
            #     slice_img = data[:, :, sidx]

            # slice_img = self._normalize_slice(slice_img)
            # slice_img = np.expand_dims(slice_img, axis=0)  # (C=1, H, W)
            # img_tensor = torch.from_numpy(slice_img).float()
            # logger.debug(f"2.1 Tensor shape after loading and normalization: {img_tensor.shape}.")
            # # imgs.append(img_tensor)

            reader.SetFileName(str(vol_path))
            reader.ReadImageInformation()
            size = list(reader.GetSize())
            desired_size = size[:-1] + [1]
            reader.SetExtractIndex([0, 0, sidx])
            reader.SetExtractSize(desired_size)

            image = np.transpose(sitk.GetArrayFromImage(reader.Execute()))  # HWD=1
            image = np.squeeze(image, axis=-1)  # H, W
            img_tensor2 = torch.from_numpy(image).float().unsqueeze(0)  # (C=1, H, W)
            imgs.append(img_tensor2)

        # Stack slices into (D, C, H, W) then permute to (C, H, W, D) for volume format
        imgs = torch.stack(imgs)  # (D, C, H, W)
        imgs = imgs.permute(1, 2, 3, 0)  # -> (C, H, W, D)
        # logger.debug(f"3. Prepared Volume shape after stacking slices: {imgs.shape}.")

        # If dict-based transforms are provided, they expect and return a dict keyed by 'sax'
        if self.transform is not None:
            transformed = self.transform({"sax": imgs})
            if not isinstance(transformed, dict) or "sax" not in transformed:
                raise RuntimeError(
                    "Expected dict with key 'sax' from dict-based transforms"
                )
            imgs = transformed["sax"]

        # return a dict keyed by view name so RandZoomd / SpatialPadd (keys=('sax',)) work
        return {"sax": imgs}

    # @staticmethod
    # def _normalize_slice(img):
    #     img = np.nan_to_num(img, nan=0.0)
    #     p1 = np.percentile(img, 1)
    #     p99 = np.percentile(img, 99)
    #     if p99 - p1 < 1e-3:
    #         out = img - p1
    #     else:
    #         out = (img - p1) / (p99 - p1)
    #     out = np.clip(out, 0.0, 1.0)
    #     return out

    # @staticmethod
    # def load_nifti(path: Path) -> np.ndarray:
    #     """Load a NIfTI file as float32 numpy array."""
    #     return nib.load(str(path)).get_fdata(dtype=np.float32)


def get_dataloader(config: DictConfig, split: str = "train") -> DataLoader:
    """Get the dataloader for train or test split.

    Args:
        config: configuration
        split: either 'train' or 'test'
    """

    # Convert to Path object if it's a string
    root_path = Path(config.data.root)

    if split == "train":
        data_dir = root_path / "train"
    elif split == "test":
        data_dir = root_path / "test"
    else:
        raise ValueError(f"Unknown split: {split}")

    sax_paths = [
        f for f in data_dir.glob("**/*.nii.gz") if not str(f).endswith("_gt.nii.gz")
    ]

    transform = Compose(
        [
            RandZoomd(
                keys=["sax"],
                prob=(
                    config.transform.prob if split == "train" else 0.0
                ),  # No augmentation for test
                mode="trilinear",
                padding_mode="constant",
                lazy=False,
            ),
            ScaleIntensityd(keys=["sax"]),
            SpatialPadd(
                keys=["sax"],
                spatial_size=config.data.sax.patch_size,
                method="end",
                lazy=False,
            ),
        ]
    )

    # Add max_subjects parameter for debug mode
    max_subjects = (
        config.get("debug_n_subjects") if config.get("debug", False) else None
    )

    dataset = MMDataset(data_dir, transform=transform, max_subjects=max_subjects)
    sampler = SequentialSampler(dataset)
    dataloader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=config.train.batch_size,
        drop_last=True if split == "train" else False,
        pin_memory=True,
        num_workers=config.train.n_workers,
    )
    return dataloader


def pretrain_one_epoch(
    model: CineMA,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    config: DictConfig,
    epoch: int,
    writer: SummaryWriter,
    save_recon_every: int = 5,
) -> None:
    """Train one epoch.

    Args:
        model: model.
        dataloader: dataloader.
        optimizer: optimizer.
        loss_scaler: loss scaler.
        device: device.
        amp_dtype: dtype for automatic mixed precision.
        config: config.
        epoch: current epoch.
        writer: TensorBoard SummaryWriter.
        save_recon_every: int = 5, save reconstruction every n epochs.
    """
    enc_mask_ratio = config.train.enc_mask_ratio
    clip_grad = config.train.clip_grad if config.train.clip_grad > 0 else None

    total_loss = 0.0
    n_batches = 0

    for i, batch in enumerate(dataloader):
        logger.debug(f"Epoch {epoch} | Iteration {i} | Batch: {batch.keys()}.")
        if i == 0:
            print("device:", device)
            print("amp_dtype:", amp_dtype)
        # sample a tensor and a model param dtype
        # if isinstance(batch, dict):
        #     sample_input = next(iter(batch.values()))
        # else:
        #     sample_input = batch
        # print("input dtype:", sample_input.dtype, "input device:", sample_input.device)
        # p = next(model.parameters())
        # print("model param dtype:", p.dtype, "param device:", p.device)
        lr = adjust_learning_rate(
            optimizer=optimizer,
            step=i / len(dataloader) + epoch,
            warmup_steps=config.train.n_warmup_epochs,
            max_n_steps=config.train.n_epochs,
            lr=config.train.lr,
            min_lr=config.train.min_lr,
        )
        with torch.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            loss, pred_dict, enc_mask_dict, metrics = model(
                {k: v.to(device) for k, v in batch.items()}, enc_mask_ratio
            )

        if (epoch + 1) % save_recon_every == 0 and i == 0:

            sax_slices = batch["sax"].shape[-1]

            # Create new dicts for reconstruction (first sample only)
            batch_recon = {k: v[0:1].detach() for k, v in batch.items()}
            pred_recon = {k: v[0:1].detach() for k, v in pred_dict.items()}
            mask_recon = {k: v[0:1].detach() for k, v in enc_mask_dict.items()}

            fig_suptitle = f"Epoch {epoch} Reconstruction"

            filepath = (
                Path(writer.log_dir).parent / "recon" / f"recon_train_epoch_{epoch}.png"
            )

            fig = prepare_for_recon_and_plotting(
                model=model,
                batch=batch_recon,
                pred_dict=pred_recon,
                enc_mask_dict=mask_recon,
                sax_slices=sax_slices,
                filepath=filepath,
                fig_suptitle=fig_suptitle,
            )

            # Send figure to TensorBoard
            writer.add_figure(
                f"Reconstruction/train_epoch_{epoch}", fig, global_step=epoch
            )

        metrics = {k: v.item() for k, v in metrics.items()}

        if torch.isnan(loss).any():
            logger.error(f"Got NaN loss, metrics are {metrics}.")
            continue

        # Accumulate loss
        total_loss += loss.item()
        n_batches += 1

        grad_norm = loss_scaler(
            loss=loss,
            optimizer=optimizer,
            clip_grad=clip_grad,
            parameters=model.parameters(),
            update_grad=True,
        )
        optimizer.zero_grad()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        metrics.update(
            {
                "grad_norm": grad_norm.item(),
                "lr": lr,
            },
        )

        # Log metrics to TensorBoard
        global_step = epoch * len(dataloader) + i
        for metric_name, metric_value in metrics.items():
            writer.add_scalar(f"train/{metric_name}", metric_value, global_step)

        writer.add_scalar("Learning_Rate", lr, global_step)

    # Calculate and log average loss for the epoch
    avg_loss = total_loss / n_batches if n_batches > 0 else float("nan")
    writer.add_scalar("Loss/train", avg_loss, epoch)
    logger.info(f"Epoch {epoch} Train Average Loss: {avg_loss:.4f}")


def evaluate_one_epoch(
    model: CineMA,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    enc_mask_ratio: float,
    epoch: int,
    writer: SummaryWriter,
    save_recon_every: int = 5,
) -> dict:
    """Evaluate model on test/validation set.

    Args:
        model: model.
        dataloader: dataloader.
        device: device.
        amp_dtype: dtype for automatic mixed precision.
        enc_mask_ratio: encoder mask ratio.
        epoch: current epoch.
        writer: TensorBoard SummaryWriter.
        save_recon_every: int = 5, save reconstruction every n epochs.

    Returns:
        Dictionary of averaged metrics.
    """
    model.eval()
    total_loss = 0.0
    all_metrics = {}
    n_batches = 0

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            with torch.autocast(
                "cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()
            ):
                loss, pred_dict, enc_mask_dict, metrics = model(
                    {k: v.to(device) for k, v in batch.items()}, enc_mask_ratio
                )

            if (epoch + 1) % save_recon_every == 0 and i == 0:
                sax_slices = batch["sax"].shape[-1]

                # Create new dicts for reconstruction (first sample only)
                batch_recon = {k: v[0:1].detach() for k, v in batch.items()}
                pred_recon = {k: v[0:1].detach() for k, v in pred_dict.items()}
                mask_recon = {k: v[0:1].detach() for k, v in enc_mask_dict.items()}

                fig_suptitle = f"Epoch {epoch} Test Reconstruction"

                filepath = (
                    Path(writer.log_dir).parent
                    / "recon"
                    / f"recon_test_epoch_{epoch}.png"
                )

                fig = prepare_for_recon_and_plotting(
                    model=model,
                    batch=batch_recon,
                    pred_dict=pred_recon,
                    enc_mask_dict=mask_recon,
                    sax_slices=sax_slices,
                    filepath=filepath,
                    fig_suptitle=fig_suptitle,
                )

                # Send figure to TensorBoard
                writer.add_figure(
                    f"Reconstruction/test_epoch_{epoch}", fig, global_step=epoch
                )
                # Close the figure to free memory
                plt.close(fig)

            if not torch.isnan(loss).any():
                total_loss += loss.item()
                n_batches += 1

                for k, v in metrics.items():
                    if k not in all_metrics:
                        all_metrics[k] = 0.0
                    all_metrics[k] += v.item()

    # Average metrics
    avg_metrics = (
        {k: v / n_batches for k, v in all_metrics.items()} if n_batches > 0 else {}
    )
    avg_metrics["loss"] = total_loss / n_batches if n_batches > 0 else float("nan")

    model.train()
    return avg_metrics


@hydra.main(
    version_base=None, config_path="../../configs", config_name="cinema_pretrain"
)
def run(config: DictConfig) -> None:
    """Launch pre-training."""
    amp_dtype, device = get_amp_dtype_and_device()
    torch.manual_seed(config.seed)

    save_recon_every = config.logging.get("save_recon_every", 5)

    # Get Hydra's output directory
    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)

    # Set up paths relative to Hydra output dir
    ckpt_dir = output_dir / "checkpoints"
    tb_dir = output_dir / "tensorboard"
    metrics_file = output_dir / "metrics.csv"

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir=str(tb_dir))

    logger.info(f"Using device {device} with AMP dtype {amp_dtype}.")
    # logger.info(f"Config: {config}.")
    logger.info(f"TensorBoard logs will be saved to {tb_dir}.")
    logger.info(f"Metrics log will be saved to {metrics_file}.")

    train_dataloader = get_dataloader(config, split="train")
    test_dataloader = get_dataloader(config, split="test")
    logger.info(
        f"Train dataset size: {len(train_dataloader.dataset)}, batches: {len(train_dataloader)}"
    )
    logger.info(
        f"Test dataset size: {len(test_dataloader.dataset)}, batches: {len(test_dataloader)}"
    )

    model = get_model(config)
    model.to(device)

    # Add model graph to TensorBoard
    try:
        sample_batch = next(iter(train_dataloader))
        sample_input = {k: v.to(device) for k, v in sample_batch.items()}
        writer.add_graph(
            model, input_to_model=(sample_input, config.train.enc_mask_ratio)
        )
        # logger.info("Model graph added to TensorBoard.")
    except Exception as e:
        logger.warning(f"Could not add model graph to TensorBoard: {e}")

    param_groups = param_groups_weight_decay(
        model=model, weight_decay=config.train.weight_decay
    )
    optimizer = torch.optim.AdamW(
        param_groups, lr=config.train.lr, betas=config.train.betas
    )
    loss_scaler = GradScaler()

    # Write metrics header
    with open(metrics_file, "w") as f:
        f.write("epoch,split,loss,grad_norm,lr\n")

    model.train(True)
    for epoch in range(config.train.n_epochs):
        optimizer.zero_grad()
        logger.info(f"Starting epoch {epoch+1}/{config.train.n_epochs}")

        # Training
        pretrain_one_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            device=device,
            amp_dtype=amp_dtype,
            config=config,
            epoch=epoch,
            writer=writer,
            save_recon_every=save_recon_every,
        )

        # Evaluation on test set
        logger.info(f"Evaluating on test set after epoch {epoch+1}")
        test_metrics = evaluate_one_epoch(
            model=model,
            dataloader=test_dataloader,
            device=device,
            amp_dtype=amp_dtype,
            enc_mask_ratio=config.train.enc_mask_ratio,
            epoch=epoch,
            writer=writer,
            save_recon_every=save_recon_every,
        )

        # Log test metrics to TensorBoard
        for metric_name, metric_value in test_metrics.items():
            writer.add_scalar(f"test/{metric_name}", metric_value, epoch)
        writer.add_scalar("Loss/test", test_metrics.get("loss", float("nan")), epoch)

        # Log test metrics to file and console
        logger.info(f"Epoch {epoch} Test Metrics: {test_metrics}")
        with open(metrics_file, "a") as f:
            f.write(f"{epoch},test,{test_metrics.get('loss', 'nan')},,,\n")

        # Save checkpoint
        ckpt_path = ckpt_dir / f"ckpt_{epoch}.safetensors"
        save_file(model.state_dict(), ckpt_path)
        logger.info(f"Saved checkpoint of epoch {epoch} at {ckpt_path}.")

    writer.close()
    logger.info("TensorBoard writer closed.")


if __name__ == "__main__":
    run()  # pylint: disable=no-value-for-parameter
