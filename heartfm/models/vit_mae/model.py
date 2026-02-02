from __future__ import annotations

import torch
import torch.nn as nn

from heartfm.models.vit_mae.random_mask import get_batch_random_patch_mask


class MAE(nn.Module):
    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 16,
        in_chans: int = 1,
        embed_dim: int = 768,
        encoder_depth: int = 12,
        encoder_heads: int = 12,
        decoder_dim: int = 512,
        decoder_depth: int = 4,
        mask_ratio: float = 0.75,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.encoder = VisionTransformerEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
        )
        self.mask_ratio = mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.decoder = MAEDecoder(
            embed_dim=embed_dim,
            decoder_dim=decoder_dim,
            num_patches=num_patches,
            patch_size=patch_size,
            in_chans=in_chans,
            out_chans=in_chans,
        )
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.device = device

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.patch_embed(images)
        bsz, num_patches, embed_dim = patches.shape
        mask = get_batch_random_patch_mask(bsz, num_patches, self.mask_ratio, images.device)
        visible, _, keep_indices = self.apply_mask(patches, mask)
        cls_token = self.encoder.cls_token.expand(bsz, -1, -1)
        encoder_input = torch.cat([cls_token, visible], dim=1)
        positional = self.encoder.pos_embed
        visible_pos = torch.gather(
            positional[:, 1:, :].expand(bsz, -1, -1),
            dim=1,
            index=keep_indices.unsqueeze(-1).expand(-1, -1, embed_dim),
        )
        cls_pos = positional[:, :1, :].expand(bsz, -1, -1)
        encoder_input += torch.cat([cls_pos, visible_pos], dim=1)
        encoder_input = self.encoder.pos_drop(encoder_input)
        for block in self.encoder.blocks:
            encoder_input = block(encoder_input)
        encoded = self.encoder.norm(encoder_input)[:, 1:, :]
        decoder_input = torch.zeros(bsz, num_patches, embed_dim, device=images.device)
        decoder_input.scatter_(1, keep_indices.unsqueeze(-1).expand(-1, -1, embed_dim), encoded)
        mask_tokens = self.mask_token.expand(bsz, num_patches, embed_dim)
        decoder_input = torch.where(mask.unsqueeze(-1).bool(), mask_tokens, decoder_input)
        decoder_input += self.decoder_pos_embed
        decoded = self.decoder(decoder_input)
        return decoded, mask

    @staticmethod
    def apply_mask(patches: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, dim = patches.shape
        ids_keep = torch.nonzero(mask == 0, as_tuple=True)[1].view(bsz, -1)
        visible = torch.gather(patches, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, dim))
        ids_restore = torch.argsort(
            torch.cat([ids_keep, torch.nonzero(mask == 1, as_tuple=True)[1].view(bsz, -1)], dim=1),
            dim=1,
        )
        return visible, ids_restore, ids_keep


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
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        bsz, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, tokens, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(bsz, tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
    ):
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
    def __init__(
        self,
        img_size=128,
        patch_size=16,
        in_chans=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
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
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x, return_patch_tokens=False):
        bsz = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if return_patch_tokens:
            return x[:, 1:]
        return x[:, 0]


class MAEDecoder(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        decoder_dim=512,
        num_patches=64,
        patch_size=16,
        in_chans=1,
        out_chans=1,
    ):
        super().__init__()
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim, bias=True)
        self.layers = nn.ModuleList([Block(dim=decoder_dim, num_heads=8, mlp_ratio=4.0) for _ in range(4)])
        self.norm = nn.LayerNorm(decoder_dim)
        patch_px = patch_size * patch_size * out_chans
        self.head = nn.Linear(decoder_dim, patch_px)

    def forward(self, x):
        x = self.decoder_embed(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x
