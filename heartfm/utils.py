# ---------------------- Training loops ----------------------
from loss import mae_reconstruction_loss
import torch
def pretrain_one_epoch(model, loader, optimizer, device, patch_size):
    model.train()
    total_loss = 0.0
    n = 0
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
    # x: B, N, C
    B, N, C = x.shape
    len_keep = int(N * (1 - mask_ratio))
    if mask is None:
        noise = torch.rand(1, N, device=x.device)  # Generate a single mask for all slices
        ids_shuffle = torch.randperm(N, device=x.device).unsqueeze(0)  # Random permutation of indices
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep =  ids_shuffle[:, :len_keep].expand(B, -1)
        mask = torch.ones([1, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = mask.expand(B, -1)  # Expand mask to batch size
    else:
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

    mask = mask.view(B, grid_size, grid_size, 1, 1).expand(-1, -1, -1, patch_size, patch_size)
    mask = mask.reshape(B, C, H, W)

    for i in range(B):
        original = imgs[i].cpu().numpy().squeeze()
        reconstructed = preds[i].cpu().detach().numpy().squeeze()
        masked = original * (1 - mask[i].cpu().numpy().squeeze())

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.title("Original")
        plt.imshow(original, cmap='gray')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.title("Masked")
        plt.imshow(masked, cmap='gray')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.title("Reconstructed")
        plt.imshow(reconstructed, cmap='gray')
        plt.axis('off')

        plt.savefig(f"{save_path}_image_{i}.png")
        plt.close()