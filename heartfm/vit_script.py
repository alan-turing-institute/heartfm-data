"""
ACDC Vision Transformer training script (single-file)

This version adds foundation-model style pretraining using masked-patch reconstruction
(similar to Masked Autoencoders - MAE) and an option to fine-tune as a classifier.

Features:
- Loads ACDC NIfTI volumes and returns 2D short-axis slices.
- Implements a Vision Transformer encoder (from-scratch) and a lightweight decoder for MAE.
- Mask generator that randomly masks a fraction of patches per image.
- Pretraining loop that reconstructs pixel values of masked patches (MSE loss) — foundation-stage.
- Finetuning loop (classification head) that uses the pretrained encoder weights.
- CLI switches: --pretrain (run MAE pretraining), --finetune (run classification fine-tune), or both.
- Checkpointing for both pretrained model and fine-tuned model.

Notes:
- This script focuses on the core ideas; you may want to swap in advanced augmentations,
  larger decoders/encoders, custom schedulers, or distributed training for production.

Dependencies:
torch, torchvision, numpy, nibabel, pandas, tqdm

Run example (pretrain):
python acdc_vit_training.py --data-root /path/to/acdc --pretrain --epochs 50 --batch-size 256 --mask-patch--ratio 0.75

Run example (finetune):
python acdc_vit_training.py --data-root /path/to/acdc --finetune --labels labels.csv --epochs 30 --batch-size 64 --pretrained ./checkpoints/mae_pretrained.pt

"""

import os
import argparse
from glob import glob
from pathlib import Path
import random
import math
import re

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from data import MMDataset, patient_collate_fn, get_transforms
# ---------------------- Patch embedding & helper ----------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        assert img_size % patch_size == 0, 'Image size must be divisible by patch size'
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: B,C,H,W -> B,embed_dim,grid,grid -> B, num_patches, embed_dim
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

# ---------------------- Vision Transformer encoder (same as before) ----------------------
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x); x = self.fc2(x); x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x); x = self.proj_drop(x)
        return x

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden, drop=drop)
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class VisionTransformerEncoder(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias); nn.init.ones_(m.weight)
    def forward(self, x, return_patch_tokens=False):
        B = x.shape[0]
        x = self.patch_embed(x)  # B, N, C
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if return_patch_tokens:
            return x[:, 1:]
        return x[:, 0]

# ---------------------- Lightweight MAE decoder ----------------------
class MAEDecoder(nn.Module):
    def __init__(self, embed_dim=768, decoder_dim=512, num_patches=64, patch_size=16, in_chans=1, out_chans=1):
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim, bias=True)
        # simple Transformer decoder: small stack
        self.layers = nn.ModuleList([
            Block(dim=decoder_dim, num_heads=8, mlp_ratio=4.0)
            for _ in range(4)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        # project to pixel space per patch
        patch_px = patch_size * patch_size * out_chans
        self.head = nn.Linear(decoder_dim, patch_px)
    def forward(self, x):
        # x: B, n_visible, embed_dim (we expect masked tokens arranged where masked positions are included)
        x = self.decoder_embed(x)
        for l in self.layers:
            x = l(x)
        x = self.norm(x)
        x = self.head(x)
        return x

# ---------------------- Masking utilities ----------------------
def random_masking(x, mask_ratio, mask=None):
    # x: B, N, C
    B, N, C = x.shape
    len_keep = int(N * (1 - mask_ratio))
    if mask is None:
        noise = torch.rand(1, N, device=x.device)  # Generate a single mask for all slices
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        mask = torch.ones([1, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = mask.expand(B, -1)  # Expand mask to batch size
    else:
        ids_restore = torch.argsort(mask, dim=1)
        ids_keep = torch.nonzero(mask == 0, as_tuple=True)[1].view(B, len_keep)

    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, C))
    return x_masked, mask, ids_restore, ids_keep

# ---------------------- MAE model wrapper ----------------------
class MAE(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=768, encoder_depth=12, encoder_heads=12,
                 decoder_dim=512, decoder_depth=4, mask_ratio=0.75):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.encoder = VisionTransformerEncoder(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                                               embed_dim=embed_dim, depth=encoder_depth, num_heads=encoder_heads)
        self.mask_ratio = mask_ratio
        # mask token and positional embedding for decoder
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.decoder = MAEDecoder(embed_dim=embed_dim, decoder_dim=decoder_dim, num_patches=num_patches, patch_size=patch_size, in_chans=in_chans, out_chans=in_chans)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, imgs):
        # imgs: B, C, H, W
        x = self.patch_embed(imgs)  # B, N, C
        x_vis, mask, ids_restore, ids_keep = random_masking(x, self.mask_ratio)
        B, N, Cdim = x_vis.shape
        # encode visible
        # We need to insert cls token handling in encoder; but encoder returns cls token output when provided full tokens
        # To reuse encoder as-is, we temporarily reconstruct a full sequence where masked positions are removed and a dummy cls token added
        # Simpler approach: use encoder.patch_embed directly followed by encoder blocks but without cls token for visible tokens
        # We'll call encoder.blocks on sequence with a prepended cls token and visible tokens in their kept order
        # Build input for encoder: cls + visible tokens
        cls_token = self.encoder.cls_token.expand(B, -1, -1)
        enc_input = torch.cat([cls_token, x_vis], dim=1)
        # add pos_embed corresponding to cls and kept positions
        # We index encoder.pos_embed to keep cls and the kept patch positions (ids_keep)
        # encoder.pos_embed: 1, N+1, C
        pos_embed = self.encoder.pos_embed
        # gather pos for kept indices
        pos_keep = torch.gather(pos_embed[:, 1:, :].expand(B, -1, -1), dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, Cdim))
        pos_cls = pos_embed[:, :1, :].expand(B, -1, -1)
        enc_input = enc_input + torch.cat([pos_cls, pos_keep], dim=1)
        enc_input = self.encoder.pos_drop(enc_input)
        for blk in self.encoder.blocks:
            enc_input = blk(enc_input)
        enc_input = self.encoder.norm(enc_input)
        # remove cls token and use patch tokens
        enc_patches = enc_input[:, 1:, :]
        # prepare decoder input: we need to put encoded visible tokens back to original positions and fill masked slots with mask token
        B, L_vis, D = enc_patches.shape
        # create placeholders
        recon_tokens = torch.zeros(B, N, D, device=imgs.device)
        # place visible tokens into recon_tokens at ids_keep positions
        recon_tokens.scatter_(1, ids_keep.unsqueeze(-1).expand(-1, -1, D), enc_patches)
        # fill masked positions with mask token
        mask_tokens = self.mask_token.expand(B, N, D)
        recon_tokens = torch.where(mask.unsqueeze(-1).bool(), mask_tokens, recon_tokens)
        # add decoder pos embed
        recon_tokens = recon_tokens + self.decoder_pos_embed
        # pass through decoder (we could only select masked tokens too, but keep simple: decode all)
        decoded = self.decoder(recon_tokens)
        # decoded: B, N, patch_px
        return decoded, mask

# ---------------------- Training / Finetune utilities ----------------------
def mae_reconstruction_loss(preds, imgs, mask, patch_size):
    # preds: B, N, patch_px
    # imgs: B, C, H, W
    B, C, H, W = imgs.shape
    p = patch_size
    gh = H // p; gw = W // p
    # unfold imgs into patches (B, N, patch_px)
    patches = imgs.unfold(2, p, p).unfold(3, p, p)
    patches = patches.contiguous().view(B, C, gh, gw, p, p)
    patches = patches.permute(0,2,3,1,4,5).contiguous().view(B, gh*gw, C*p*p)
    # compute loss only on masked patches
    mask = mask.bool()
    if mask.sum() == 0:
        return torch.tensor(0.0, device=imgs.device)
    pred_masked = preds[mask]
    target_masked = patches[mask]
    loss = F.mse_loss(pred_masked, target_masked)
    return loss

def accuracy(output, target):
    with torch.no_grad():
        preds = output.argmax(dim=1)
        valid = target >= 0
        if valid.sum().item() == 0:
            return 0.0
        correct = (preds[valid] == target[valid]).sum().item()
        return correct / valid.sum().item()

# ---------------------- Training loops ----------------------

def pretrain_one_epoch(model, loader, optimizer, device, patch_size):
    model.train()
    total_loss = 0.0
    n = 0
    for imgs, _ in tqdm(loader, desc='pretrain', leave=False):
        imgs = imgs.to(device)
        optimizer.zero_grad()
        preds, mask = model(imgs)
        loss = mae_reconstruction_loss(preds, imgs, mask, patch_size)
        loss.backward()
        optimizer.step()
        b = imgs.size(0)
        total_loss += loss.item() * b
        n += b
    return total_loss / max(1, n)


def finetune_one_epoch(encoder, loader, criterion, optimizer, device):
    encoder.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for imgs, labels in tqdm(loader, desc='finetune', leave=False):
        imgs = imgs.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        feats = encoder(imgs)  # returns cls token feature
        outputs = encoder_head(feats)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        b = imgs.size(0)
        total_loss += loss.item() * b
        total_acc += accuracy(outputs, labels) * b
        n += b
    return total_loss / max(1, n), total_acc / max(1, n)

# ---------------------- CLI & main ----------------------



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--labels', type=str, default=None)
    parser.add_argument('--img-size', type=int, default=128)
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
    parser.add_argument('--num-classes', type=int, default=5)
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument('--finetune', action='store_true')
    parser.add_argument('--pretrained', type=str, default=None, help='Path to pretrained MAE checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out-dir', type=str, default='./checkpoints')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_t, val_t = get_transforms(args.img_size)

    dataset = MMDataset(args.data_root, labels_csv=args.labels, transform=train_t)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=patient_collate_fn)

    device = torch.device(args.device)

    # MAE pretraining
    if args.pretrain:
        mae = MAE(img_size=args.img_size, patch_size=args.patch_size, in_chans=1, embed_dim=args.embed_dim,
                  encoder_depth=args.encoder_depth, encoder_heads=args.encoder_heads,
                  decoder_dim=args.decoder_dim, decoder_depth=args.decoder_depth, mask_ratio=args.mask_ratio).to(device)
        optim = torch.optim.AdamW(mae.parameters(), lr=args.lr)

        best_loss = 1e9
        for epoch in range(1, args.epochs + 1):
            print(f'Pretrain Epoch {epoch}/{args.epochs}')
            loss = pretrain_one_epoch(mae, loader, optim, device, args.patch_size)
            print(f'  pretrain loss: {loss:.6f}')
            chk = {'epoch': epoch, 'model_state': mae.state_dict(), 'loss': loss}
            torch.save(chk, os.path.join(args.out_dir, f'mae_epoch{epoch}.pt'))
            if loss < best_loss:
                best_loss = loss
                torch.save(chk, os.path.join(args.out_dir, 'mae_pretrained.pt'))
        print('Finished MAE pretraining. Best loss:', best_loss)

    # Finetune classification
    if args.finetune:
        # build encoder (same architecture) and load pretrained if available
        encoder = VisionTransformerEncoder(img_size=args.img_size, patch_size=args.patch_size, in_chans=1, embed_dim=args.embed_dim,
                                           depth=args.encoder_depth, num_heads=args.encoder_heads).to(device)
        if args.pretrained is not None and os.path.exists(args.pretrained):
            chk = torch.load(args.pretrained, map_location='cpu')
            # load encoder weights from mae checkpoint
            # mae state contains encoder submodule; adapt accordingly
            state = chk['model_state']
            # naive approach: load matching keys
            encoder_state = {k.replace('encoder.', ''): v for k, v in state.items() if k.startswith('encoder.')}
            msg = encoder.load_state_dict(encoder_state, strict=False)
            print('Loaded pretrained encoder — missing/extra keys:', msg)

        # classification head attached to encoder
        global encoder_head
        encoder_head = nn.Linear(args.embed_dim, args.num_classes).to(device)

        # prepare finetune dataloader with labels (switch to val transform if desired)
        finetune_dataset = MMDataset(args.data_root, labels_csv=args.labels, transform=val_t)
        finetune_loader = DataLoader(finetune_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

        params = list(encoder.parameters()) + list(encoder_head.parameters())
        optim = torch.optim.AdamW(params, lr=args.lr)
        criterion = nn.CrossEntropyLoss()

        best_acc = 0.0
        for epoch in range(1, args.epochs + 1):
            print(f'Finetune Epoch {epoch}/{args.epochs}')
            loss, acc = finetune_one_epoch(encoder, finetune_loader, criterion, optim, device)
            print(f'  finetune loss {loss:.4f} acc {acc:.4f}')
            chk = {'epoch': epoch, 'encoder_state': encoder.state_dict(), 'head_state': encoder_head.state_dict(), 'val_acc': acc}
            torch.save(chk, os.path.join(args.out_dir, f'finetune_epoch{epoch}.pt'))
            if acc > best_acc:
                best_acc = acc
                torch.save(chk, os.path.join(args.out_dir, 'finetune_best.pt'))
        print('Finished finetune. Best val acc:', best_acc)

if __name__ == '__main__':
    main()
