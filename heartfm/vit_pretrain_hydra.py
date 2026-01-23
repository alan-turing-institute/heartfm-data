"""
Vision Transformer training script with Hydra configuration

This version uses Hydra for configuration management, similar to cinema_scripts/pretrain.py.

Features:
- Loads M&M NIfTI volumes and returns 2D short-axis slices.
- Implements a Vision Transformer encoder (from-scratch) and a lightweight decoder for MAE.
- Mask generator that randomly masks a fraction of patches per image.
- Pretraining loop that reconstructs pixel values of masked patches (MSE loss) — foundation-stage.
- Checkpointing for pretrained model.
- TensorBoard logging for training dynamics and computation graph.
- Hydra configuration management.

Dependencies:
torch, torchvision, numpy, nibabel, pandas, tqdm, tensorboard, hydra-core, omegaconf

Run example (pretrain):
python vit_pretrain_hydra.py data.root=/path/to/mnm train.n_epochs=50 train.batch_size=256
"""

import os
import logging
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.tensorboard import SummaryWriter
import hydra
from omegaconf import DictConfig, OmegaConf
import matplotlib.pyplot as plt

from data import MMDataset, get_transforms, patient_collate_fn
from utils import pretrain_one_epoch, evaluate
from mae_model import MAE

logger = logging.getLogger(__name__)


@hydra.main(
    version_base=None, config_path="../configs", config_name="vit_pretrain_config"
)
def run(config: DictConfig) -> None:
    """Launch pre-training with Hydra configuration."""

    # Set random seeds for reproducibility
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # Setup directories
    out_dir = Path(config.logging.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = out_dir / "recon"
    recon_dir.mkdir(parents=True, exist_ok=True)

    # Initialize TensorBoard writer
    tb_dir = Path(config.logging.log_dir)
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    logger.info(f"Output directory: {out_dir}")
    logger.info(f"TensorBoard logs: {tb_dir}")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")

    # Setup device
    if config.train.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Prepare data
    train_t, val_t = get_transforms(config.data.img_size)

    # Get max_subjects parameter for debug mode
    max_subjects = (
        config.get("debug_n_subjects") if config.get("debug", False) else None
    )

    if max_subjects is not None:
        logger.info(f"Debug mode: Limited to {max_subjects} subjects")

    train_dataset = MMDataset(
        os.path.join(config.data.root, "train"),
        transform=train_t,
        max_subjects=max_subjects,
    )
    train_sampler = RandomSampler(train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        num_workers=0,
        pin_memory=True,
        collate_fn=patient_collate_fn,
        sampler=train_sampler,
    )

    test_dataset = MMDataset(
        os.path.join(config.data.root, "test"),
        transform=val_t,
        max_subjects=max_subjects,
    )
    test_sampler = SequentialSampler(test_dataset)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.train.batch_size,
        num_workers=0,
        pin_memory=True,
        collate_fn=patient_collate_fn,
        sampler=test_sampler,
    )

    logger.info(
        f"Train dataset size: {len(train_dataset)}, batches: {len(train_loader)}"
    )
    logger.info(f"Test dataset size: {len(test_dataset)}, batches: {len(test_loader)}")

    # Initialize MAE model
    mae = MAE(
        img_size=config.data.img_size,
        patch_size=config.model.patch_size,
        in_chans=1,
        embed_dim=config.model.embed_dim,
        encoder_depth=config.model.encoder_depth,
        encoder_heads=config.model.encoder_heads,
        decoder_dim=config.model.decoder_dim,
        decoder_depth=config.model.decoder_depth,
        mask_ratio=config.model.mask_ratio,
        device=device,
    ).to(device)

    # Log model graph to TensorBoard
    try:
        dummy_input = torch.randn(1, 1, config.data.img_size, config.data.img_size).to(
            device
        )
        writer.add_graph(mae, dummy_input)
        logger.info("Model graph logged to TensorBoard")
    except Exception as e:
        logger.warning(f"Could not log model graph: {e}")

    # Log hyperparameters
    hparams = {
        "img_size": config.data.img_size,
        "patch_size": config.model.patch_size,
        "embed_dim": config.model.embed_dim,
        "encoder_depth": config.model.encoder_depth,
        "encoder_heads": config.model.encoder_heads,
        "decoder_dim": config.model.decoder_dim,
        "decoder_depth": config.model.decoder_depth,
        "mask_ratio": config.model.mask_ratio,
        "batch_size": config.train.batch_size,
        "learning_rate": config.train.lr,
    }
    writer.add_hparams(hparams, {})

    # Initialize optimizer
    optimizer = torch.optim.AdamW(mae.parameters(), lr=config.train.lr)

    # Initialize learning rate scheduler (cosine annealing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.train.n_epochs, eta_min=config.train.lr * 0.01
    )

    # Training loop
    train_losses = []
    test_losses = []

    best_train_loss = float("inf")
    best_test_loss = float("inf")
    for epoch in range(config.train.n_epochs):
        logger.info(f"Pretrain Epoch {epoch}/{config.train.n_epochs-1}")

        # Determine if we should save reconstructions this epoch
        save_recon = (epoch + 1) % config.logging.save_recon_every == 0
        save_file_training = (
            str(recon_dir / f"reconstruction_epoch{epoch}_training")
            if save_recon
            else None
        )
        save_file_testing = (
            str(recon_dir / f"reconstruction_epoch{epoch}_testing")
            if save_recon
            else None
        )

        # Training
        train_loss = pretrain_one_epoch(
            mae,
            train_loader,
            optimizer,
            device,
            config.model.patch_size,
            save_path=save_file_training,
        )
        logger.info(f"  pretrain loss: {train_loss:.6f}")
        train_losses.append(train_loss)
        writer.add_scalar("Loss/train", train_loss, epoch)

        # Evaluation on test set
        test_loss = evaluate(
            mae,
            test_loader,
            device,
            config.model.patch_size,
            save_path=save_file_testing,
        )
        logger.info(f"  test loss: {test_loss:.6f}")
        test_losses.append(test_loss)
        writer.add_scalar("Loss/test", test_loss, epoch)

        # Step the learning rate scheduler
        scheduler.step()

        # Log learning rate
        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

        # Log reconstruction images to TensorBoard
        if save_recon and save_file_training:
            try:
                for i in range(2):
                    img_path = f"{save_file_training}_image_{i}.png"
                    if os.path.exists(img_path):
                        img = plt.imread(img_path)
                        # Convert to tensor with CHW format
                        if img.ndim == 3:
                            img_tensor = torch.from_numpy(img).permute(2, 0, 1)
                        else:
                            img_tensor = torch.from_numpy(img).unsqueeze(0)
                        writer.add_image(
                            f"Reconstruction/train_image_{i}", img_tensor, epoch
                        )

                    img_path_test = f"{save_file_testing}_image_{i}.png"
                    if os.path.exists(img_path_test):
                        img_test = plt.imread(img_path_test)
                        # Convert to tensor with CHW format
                        if img_test.ndim == 3:
                            img_test_tensor = torch.from_numpy(img_test).permute(
                                2, 0, 1
                            )
                        else:
                            img_test_tensor = torch.from_numpy(img_test).unsqueeze(0)
                        writer.add_image(
                            f"Reconstruction/test_image_{i}", img_test_tensor, epoch
                        )
            except Exception as e:
                logger.warning(f"Could not log reconstruction images: {e}")

        # Save checkpoint with error handling
        try:
            checkpoint = {
                "epoch": epoch,
                "model_state": mae.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "training_loss": train_loss,
                "test_loss": test_loss,
                "config": OmegaConf.to_container(config, resolve=True),
            }
            torch.save(checkpoint, out_dir / f"mae_epoch{epoch}.pt")

            # Save best model based on test loss (more reliable than training loss)
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                torch.save(checkpoint, out_dir / "mae_pretrained_best.pt")
                logger.info(
                    f"  New best model saved with test loss: {best_test_loss:.6f}"
                )

            # Also track best training loss for comparison
            if train_loss < best_train_loss:
                best_train_loss = train_loss
        except Exception as e:
            logger.error(f"Failed to save checkpoint at epoch {epoch}: {e}")

        # Update loss plot - create new figure each time
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(range(epoch + 1), train_losses, label="Training Loss", color="blue")
        ax.plot(range(epoch + 1), test_losses, label="Testing Loss", color="orange")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Testing Loss Over Epochs")
        ax.legend()
        ax.grid(False)
        plot_path = out_dir / "loss_plot.png"
        fig.savefig(plot_path)
        plt.close(fig)  # Properly close figure to free memory

    logger.info(
        f"Finished MAE pretraining. Best train loss: {best_train_loss:.6f}, Best test loss: {best_test_loss:.6f}"
    )

    # Log final metrics
    writer.add_hparams(
        hparams,
        {
            "hparam/best_train_loss": best_train_loss,
            "hparam/best_test_loss": best_test_loss,
            "hparam/final_test_loss": test_losses[-1],
        },
    )

    # Close the TensorBoard writer
    writer.close()


if __name__ == "__main__":
    run()  # pylint: disable=no-value-for-parameter
