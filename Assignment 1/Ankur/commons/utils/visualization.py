from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid, save_image

def save_comparison(images, path, labels):
    """Save a horizontal image comparison for the first batch item."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tensors = [x[:1].detach().cpu() for x in images]
    grid = make_grid(torch.cat(tensors, dim=0), nrow=len(tensors), padding=4)
    save_image(grid, path)
    fig, axes = plt.subplots(1, len(labels), figsize=(3 * len(labels), 3))
    if len(labels) == 1:
        axes = [axes]
    for i, (img, label) in enumerate(zip(tensors, labels)):
        ax = axes[i]
        ax.imshow(img[0].permute(1, 2, 0).clamp(0, 1))
        ax.set_title(label)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(str(path).replace(".png", "_labeled.png"), dpi=160)
    plt.close(fig)

def plot_metrics(rows, plot_dir):
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    epochs = [r["epoch"] for r in rows]
    groups = {
        "loss": ["train_loss", "val_loss", "test_loss"],
        "secret_psnr": ["train_psnr", "val_psnr", "test_psnr"],
        "secret_ssim": ["train_ssim", "val_ssim", "test_ssim"],
        "cover_stego_psnr": ["train_cover_stego_psnr", "val_cover_stego_psnr", "test_cover_stego_psnr"],
        "cover_stego_ssim": ["train_cover_stego_ssim", "val_cover_stego_ssim", "test_cover_stego_ssim"],
        "mse": ["train_mse", "val_mse", "test_mse"],
    }
    labels = {"train": "Train", "val": "Validation", "test": "Test"}
    for title, keys in groups.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for key in keys:
            split = key.split("_")[0]
            ax.plot(epochs, [r[key] for r in rows], label=labels.get(split, split))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title.replace("_", " ").title())
        ax.set_title(title.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(plot_dir) / f"{title}.png", dpi=180)
        plt.close(fig)
