"""
Vision Transformer training script (single-file)

This version adds foundation-model style pretraining using masked-patch reconstruction
(similar to Masked Autoencoders - MAE).

Features:
- Loads M&M NIfTI volumes and returns 2D short-axis slices.
- Implements a Vision Transformer encoder (from-scratch) and a lightweight decoder for MAE.
- Mask generator that randomly masks a fraction of patches per image.
- Pretraining loop that reconstructs pixel values of masked patches (MSE loss) — foundation-stage.
- CLI switches: --pretrain (run MAE pretraining), or both.
- Checkpointing for  pretrained model.

Notes:
- This script focuses on the core ideas for a vission transformer with MAE pretraining.

Dependencies:
torch, torchvision, numpy, nibabel, pandas, tqdm

Run example (pretrain):
python vit_pretrain.py --data-root /path/to/mnm --epochs 50 --batch-size 256 --mask-patch--ratio 0.75
"""

import os
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from data import MMDataset, get_transforms, patient_collate_fn
from utils import pretrain_one_epoch, evaluate
from mae_model import MAE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--img-size', type=int, default=192)
    parser.add_argument('--patch-size', type=int, default=16)
    parser.add_argument('--embed-dim', type=int, default=256)
    parser.add_argument('--encoder-depth', type=int, default=8)
    parser.add_argument('--encoder-heads', type=int, default=8)
    parser.add_argument('--decoder-dim', type=int, default=256)
    parser.add_argument('--decoder-depth', type=int, default=4)
    parser.add_argument('--mask-ratio', type=float, default=0.75)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out-dir', type=str, default='./checkpoints')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.out_dir+"/recon/", exist_ok=True)

    train_t, val_t = get_transforms(args.img_size)

    dataset = MMDataset(args.data_root+'/train', transform=train_t)

    sampler = RandomSampler(dataset)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=patient_collate_fn,sampler=sampler)

    # Prepare testing DataLoader
    test_dataset = MMDataset(args.data_root+'/test',  transform=val_t)
    sampler_test = SequentialSampler(test_dataset)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=patient_collate_fn,sampler=sampler_test)


    device = torch.device(args.device)

    # MAE pretraining
    if args.pretrain:
        mae = MAE(img_size=args.img_size, patch_size=args.patch_size, in_chans=1, embed_dim=args.embed_dim,
                  encoder_depth=args.encoder_depth, encoder_heads=args.encoder_heads,
                  decoder_dim=args.decoder_dim, decoder_depth=args.decoder_depth, mask_ratio=args.mask_ratio,device=device).to(device)
        optim = torch.optim.AdamW(mae.parameters(), lr=args.lr)

        import matplotlib.pyplot as plt

        # Initialize lists to store losses
        train_losses = []
        test_losses = []

        # Create a figure for the plot
        plt.figure(figsize=(10, 6))
        best_loss = 1e9
        for epoch in range(1, args.epochs + 1):
            print(f'Pretrain Epoch {epoch}/{args.epochs}')
            ## only visualize reconstructions every 10 epochs
            if epoch % 10 == 0:
                save_file_training = os.path.join(args.out_dir+"/recon/", f'reconstruction_epoch{epoch}_training')
                save_file_testing = os.path.join(args.out_dir+"/recon/", f'reconstruction_epoch{epoch}_testing')
            else:
                save_file_training = None
                save_file_testing = None
            loss = pretrain_one_epoch(mae, loader, optim, device, args.patch_size,save_path=save_file_training)
            print(f'  pretrain loss: {loss:.6f}')
            train_losses.append(loss)

            # Evaluate on the testing set
            test_loss = evaluate(mae, test_loader, device, args.patch_size, save_path=save_file_testing)
            print(f'  test loss: {test_loss:.6f}')
            test_losses.append(test_loss)


            chk = {'epoch': epoch, 'model_state': mae.state_dict(), 'training loss': loss, 'test loss': test_loss}
            torch.save(chk, os.path.join(args.out_dir, f'mae_epoch{epoch}.pt'))
            if loss < best_loss:
                best_loss = loss
                torch.save(chk, os.path.join(args.out_dir, 'mae_pretrained.pt'))

            # Update the plot
            plt.clf()  # Clear the current figure
            plt.plot(range(1, epoch + 1), train_losses, label='Training Loss', color='blue')
            plt.plot(range(1, epoch + 1), test_losses, label='Testing Loss', color='orange')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Testing Loss Over Epochs')
            plt.legend()
            plt.grid(False)

            # Save the plot to disk
            plot_path = os.path.join(args.out_dir, 'loss_plot.png')
            plt.savefig(plot_path)
        print('Finished MAE pretraining. Best loss:', best_loss)



if __name__ == '__main__':
    main()
