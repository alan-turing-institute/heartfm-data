# ---------------------- Training loops ----------------------
from loss import mae_reconstruction_loss
import torch
def pretrain_one_epoch(model, loader, optimizer, device, patch_size, save_path=None):
    model.train()
    total_loss = 0.0
    n = 0
    visualized = False
    for imgs in loader: #tqdm(loader, desc='pretrain', leave=False):
        imgs = imgs.to(device)
        optimizer.zero_grad()
        preds, mask = model(imgs)
        loss = mae_reconstruction_loss(preds, imgs, mask, patch_size)
        loss.backward()
        optimizer.step()
        b = imgs.size(0)
        total_loss += loss.item() * b
        n += b
        if not visualized and save_path:
            visualize_reconstruction(imgs, preds, mask, patch_size, save_path)
            visualized = True  # Set the flag to True after visualizing the first batch

    return total_loss / max(1, n)



def evaluate(model, loader, device, patch_size,save_path=None):
    model.eval()
    total_loss = 0.0
    n = 0
    visualized = False
    with torch.no_grad():
        for imgs in loader: # tqdm(loader, desc='evaluate', leave=False):
            imgs = imgs.to(device)
            preds, mask = model(imgs)  # Forward pass for reconstruction
            loss = mae_reconstruction_loss(preds, imgs, mask, patch_size)  # Compute reconstruction loss
            b = imgs.size(0)
            total_loss += loss.item() * b
            n += b

        if not visualized and save_path:
            visualize_reconstruction(imgs, preds, mask, patch_size, save_path)
            visualized = True  # Set the flag to True after visualizing the first batch

    return total_loss / max(1, n)




# ---------------------- Masking utilities ----------------------
def random_masking(x, mask_ratio, mask=None):
    # x: B, N, C (N = num_patches, C = embed_dim)
    B, N, C = x.shape
    grid_size = int(N**0.5)  # Assuming patches form a square grid
    len_keep = int(N * (1 - mask_ratio))

    if mask is None:
        # Generate a random mask for the 2D grid
        mask = torch.ones(B, grid_size, grid_size, device=x.device)
        indices = torch.randperm(N, device=x.device)[:len_keep]
        for b in range(B):
            # Randomly select patches to keep
            mask[b].view(-1)[indices] = 0  # Set unmasked patches to 0

        mask = mask.view(B, -1)  # Flatten the mask back to 1D

    ids_restore = torch.argsort(mask, dim=1)
    ids_keep = torch.nonzero(mask == 0, as_tuple=True)[1].view(B, len_keep)

    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, C))
    return x_masked, mask, ids_restore, ids_keep


import matplotlib.pyplot as plt

def visualize_reconstruction(imgs, preds, mask, patch_size, save_path):
    B, C, H, W = imgs.shape
    grid_size = H // patch_size
    preds = preds.view(B, grid_size, grid_size, patch_size, patch_size).permute(0, 1, 3, 2, 4)
    preds = preds.reshape(B, C, H, W)

    mask = mask.view(B, grid_size, grid_size)  # Reshape to 2D grid
    mask = mask.unsqueeze(1).repeat(1, C, 1, 1)  # Match channel dimension
    mask = mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)  # Expand to patch size

    # only visualize first 2 images in the batch
    for i in range(2):
        original = imgs[i].cpu().numpy().squeeze()
        reconstructed = preds[i].cpu().detach().numpy().squeeze()
        combined = original * (1 - mask[i].cpu().numpy().squeeze()) + reconstructed * mask[i].cpu().numpy().squeeze()

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.title("Original")
        plt.imshow(original, cmap='gray')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.title("Masked and reconstructed Patches")
        plt.imshow(combined, cmap='gray')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.title("Reconstructed")
        plt.imshow(reconstructed, cmap='gray')
        plt.axis('off')

        plt.savefig(f"{save_path}_image_{i}.png")
        plt.close()


def decode_predictions(preds, patch_size):
    # Assuming preds are in patch format, reshape them to the original image space
    B, grid_size, patch_dim = preds.shape
    H = grid_size * patch_size
    preds = preds.view(B, grid_size, grid_size, patch_size, patch_size).permute(0, 1, 3, 2, 4)
    preds = preds.reshape(B, 1, H, H)  # Assuming single-channel images
    return preds