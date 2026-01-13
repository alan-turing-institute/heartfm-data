import torch
import torch.nn as nn
from heartfm.utils import get_batch_random_patch_mask


# ---------------------- MAE model wrapper ----------------------
class MAE(nn.Module):
    def __init__(
        self,
        img_size=128,
        patch_size=16,
        in_chans=1,
        embed_dim=768,
        encoder_depth=12,
        encoder_heads=12,
        decoder_dim=512,
        decoder_depth=4,
        mask_ratio=0.75,
        device=None,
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
        # mask token and positional embedding for decoder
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

    def forward(self, images):
        """
        Forward pass for the Masked Autoencoder (MAE) model.

        Args:
            images (torch.Tensor): Input images of shape (B, C, H, W), where
                                   B = batch size, C = channels, H = height, W = width.

        Returns:
            decoded (torch.Tensor): Reconstructed patches of shape (B, N, patch_px).
            mask (torch.Tensor): Binary mask indicating which patches were masked.
        """
        # Step 1: Patch embedding
        # Convert input images into patch embeddings of shape (B, N, C_embed),
        # where N = number of patches, C_embed = embedding dimension.
        patch_embeddings = self.patch_embed(images)
        batch_size, num_patches, embed_dim = patch_embeddings.shape

        # Step 2: Generate random binary mask
        # Mask determines which patches are visible (0) and which are masked (1).
        mask = get_batch_random_patch_mask(
            batch_size, num_patches, self.mask_ratio, device=self.device
        )

        # Step 3: Apply mask to patch embeddings
        # Extract visible patches and compute indices for restoring original order.
        visible_patches, restore_indices, keep_indices = self.apply_mask(
            patch_embeddings, mask
        )

        # Step 4: Prepare input for the encoder
        # Add a classification (cls) token to the visible patches.
        cls_token = self.encoder.cls_token.expand(batch_size, -1, -1)
        encoder_input = torch.cat([cls_token, visible_patches], dim=1)

        # Add positional embeddings for the cls token and visible patches.
        positional_embeddings = self.encoder.pos_embed
        visible_pos_embed = torch.gather(
            positional_embeddings[:, 1:, :].expand(batch_size, -1, -1),
            dim=1,
            index=keep_indices.unsqueeze(-1).expand(-1, -1, embed_dim),
        )
        cls_pos_embed = positional_embeddings[:, :1, :].expand(batch_size, -1, -1)
        encoder_input += torch.cat([cls_pos_embed, visible_pos_embed], dim=1)

        # Apply dropout to positional embeddings.
        encoder_input = self.encoder.pos_drop(encoder_input)

        # Step 5: Pass through the encoder
        for block in self.encoder.blocks:
            encoder_input = block(encoder_input)
        encoder_output = self.encoder.norm(encoder_input)

        # Step 6: Extract encoded patch tokens (excluding cls token)
        encoded_patches = encoder_output[:, 1:, :]

        # Step 7: Prepare input for the decoder
        # Create a placeholder for all patches (masked + visible).
        decoder_input = torch.zeros(
            batch_size, num_patches, embed_dim, device=images.device
        )

        # Place encoded visible patches back into their original positions.
        decoder_input.scatter_(
            1, keep_indices.unsqueeze(-1).expand(-1, -1, embed_dim), encoded_patches
        )

        # Fill masked positions with the mask token.
        mask_tokens = self.mask_token.expand(batch_size, num_patches, embed_dim)
        decoder_input = torch.where(
            mask.unsqueeze(-1).bool(), mask_tokens, decoder_input
        )

        # Add positional embeddings for the decoder.
        decoder_input += self.decoder_pos_embed

        # Step 8: Pass through the decoder
        # Decode all patches (both masked and visible).
        decoded_patches = self.decoder(decoder_input)

        # Return the reconstructed patches and the mask.
        return decoded_patches, mask

    def apply_mask(self, patches, mask):
        """
        Apply the mask to the patches.

        Args:
            patches: Tensor of shape (B, N, D), where B is the batch size,
                     N is the number of patches, and D is the embedding dimension.
            mask: Binary mask of shape (B, N), where 0 indicates keep and 1 indicates remove.

        Returns:
            masked_patches: Masked patches of shape (B, N_visible, D).
            ids_restore: Indices to restore the original order of patches.
            ids_keep: Indices of the patches that are kept (unmasked).
        """
        B, N, D = patches.shape
        # Get the indices to keep (where mask == 0)
        ids_keep = torch.nonzero(mask == 0, as_tuple=True)[1].view(B, -1)

        # Gather the visible patches based on the mask
        masked_patches = torch.gather(
            patches, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )

        # Generate the indices to restore the original order
        ids_restore = torch.argsort(
            torch.cat(
                [ids_keep, torch.nonzero(mask == 1, as_tuple=True)[1].view(B, -1)],
                dim=1,
            ),
            dim=1,
        )

        return masked_patches, ids_restore, ids_keep


# ---------------------- Vision Transformer encoder  ----------------------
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
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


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
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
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
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim, bias=True)
        # simple Transformer decoder: small stack
        self.layers = nn.ModuleList(
            [Block(dim=decoder_dim, num_heads=8, mlp_ratio=4.0) for _ in range(4)]
        )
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


# ---------------------- Patch embedding & helper ----------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: B,C,H,W -> B,embed_dim,grid,grid -> B, num_patches, embed_dim
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x
