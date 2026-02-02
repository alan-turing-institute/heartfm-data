import torch
from heartfm.models.vit_mae.model import PatchEmbed, MAE
from heartfm.models.vit_mae.visualize import decode_predictions


def test_patch_embed():
    img_size = 128
    patch_size = 16
    embed_dim = 768
    patch_embed = PatchEmbed(
        img_size=img_size, patch_size=patch_size, in_chans=1, embed_dim=embed_dim
    )

    # Create a dummy input image
    x = torch.rand(
        1, 1, img_size, img_size
    )  # Batch size 1, single channel, 128x128 image
    out = patch_embed(x)

    # Check output shape
    assert out.shape == (
        1,
        (img_size // patch_size) ** 2,
        embed_dim,
    )  # (B, num_patches, embed_dim)


def test_mae_forward():
    img_size = 128
    patch_size = 16
    embed_dim = 256
    encoder_depth = 8
    encoder_heads = 8
    decoder_dim = 256
    decoder_depth = 4
    mask_ratio = 0.75

    mae = MAE(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=1,
        embed_dim=embed_dim,
        encoder_depth=encoder_depth,
        encoder_heads=encoder_heads,
        decoder_dim=decoder_dim,
        decoder_depth=decoder_depth,
        mask_ratio=mask_ratio,
    )

    # Create a dummy input image
    x = torch.rand(
        1, 1, img_size, img_size
    )  # Batch size 1, single channel, 128x128 image
    patches, mask = mae(x)
    out = decode_predictions(patches, patch_size, channels=1)

    # Check output shape and mask dimensions
    assert out.shape == x.shape
    assert mask.shape[0] == x.shape[0]
