import torch
import torch.nn as nn
from utils import random_masking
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
        B, N, Cdim = x.shape
        x_vis, mask, ids_restore, ids_keep = random_masking(x, self.mask_ratio)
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
