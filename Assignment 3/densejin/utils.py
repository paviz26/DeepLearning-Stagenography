"""
utils.py
=========
Small helpers used by train.py:
  - checkpoint save / auto-resume (requirement 7)
  - dumping cover/secret/stego/recovered-secret sample images per epoch
  - CSV metric logging
  - metric plots (requirement 3)
"""

import os
import re
import csv
import glob

import torch
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------
CKPT_PATTERN = re.compile(r"epoch_(\d+)\.pth$")


def save_checkpoint(checkpoints_dir, epoch, global_iter, model, optimizer,
                     scheduler, scaler, config):
    """Config is stored as a plain dict (not the dataclass instance) so
    the checkpoint can be loaded with torch.load(..., weights_only=True)
    (the default since PyTorch 2.6) without needing to allow-list any
    custom classes."""
    path = os.path.join(checkpoints_dir, f"epoch_{epoch:05d}.pth")
    config_dict = {k: v for k, v in vars(config).items()
                   if isinstance(v, (int, float, str, bool, type(None)))}
    torch.save({
        "epoch": epoch,
        "global_iter": global_iter,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "config": config_dict,
    }, path)
    return path


def find_latest_checkpoint(checkpoints_dir):
    if not os.path.isdir(checkpoints_dir):
        return None
    candidates = glob.glob(os.path.join(checkpoints_dir, "epoch_*.pth"))
    best_epoch, best_path = -1, None
    for c in candidates:
        m = CKPT_PATTERN.search(os.path.basename(c))
        if m:
            e = int(m.group(1))
            if e > best_epoch:
                best_epoch, best_path = e, c
    return best_path


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
                    map_location="cpu", expected_architecture_version=None):
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if expected_architecture_version is not None:
        saved_version = ckpt.get("config", {}).get("architecture_version", 1)
        if saved_version != expected_architecture_version:
            raise ValueError(
                f"Checkpoint architecture_version={saved_version} is not "
                f"compatible with version {expected_architecture_version}. "
                "Choose a fresh results directory to train this architecture."
            )
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("global_iter", 0)


# ----------------------------------------------------------------------
# Sample image dumping
# ----------------------------------------------------------------------
def _tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    t = t.detach().float().clamp(0, 1).cpu()
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def save_sample_grid(samples_dir, epoch, cover, secret, stego, recovered_secret,
                      n_samples: int = 4):
    epoch_dir = os.path.join(samples_dir, f"epoch_{epoch:05d}")
    os.makedirs(epoch_dir, exist_ok=True)

    n = min(n_samples, cover.shape[0])
    for i in range(n):
        cov_img = _tensor_to_uint8(cover[i])
        sec_img = _tensor_to_uint8(secret[i])
        ste_img = _tensor_to_uint8(stego[i])
        rec_img = _tensor_to_uint8(recovered_secret[i])

        h, w, _ = cov_img.shape
        canvas = np.zeros((h, w * 4 + 30, 3), dtype=np.uint8)
        canvas[:, 0:w] = cov_img
        canvas[:, w + 10:2 * w + 10] = sec_img
        canvas[:, 2 * w + 20:3 * w + 20] = ste_img
        canvas[:, 3 * w + 30:4 * w + 30] = rec_img

        Image.fromarray(canvas).save(
            os.path.join(epoch_dir, f"sample_{i}_cover_secret_stego_recsecret.png"))

        # Also save individual images for convenience.
        Image.fromarray(cov_img).save(os.path.join(epoch_dir, f"sample_{i}_cover.png"))
        Image.fromarray(sec_img).save(os.path.join(epoch_dir, f"sample_{i}_secret.png"))
        Image.fromarray(ste_img).save(os.path.join(epoch_dir, f"sample_{i}_stego.png"))
        Image.fromarray(rec_img).save(os.path.join(epoch_dir, f"sample_{i}_recovered_secret.png"))


# ----------------------------------------------------------------------
# CSV metric logging
# ----------------------------------------------------------------------
def append_metrics_csv(metrics_dir, row: dict, filename: str = "metrics.csv"):
    path = os.path.join(metrics_dir, filename)
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def read_metrics_csv(metrics_dir, filename: str = "metrics.csv"):
    path = os.path.join(metrics_dir, filename)
    if not os.path.isfile(path):
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
# Every metric is logged twice per epoch (train_<key> / val_<key>, see
# train.py), so each plot below overlays both curves on the same axes.
PLOT_SPECS = [
    ("loss_total", "Total loss", "loss_total.png"),
    ("loss_emb", "Embedding loss (L_emb)", "loss_emb.png"),
    ("loss_ext", "Extracting loss (L_ext)", "loss_ext.png"),
    ("loss_freq", "Low-frequency wavelet loss (L_freq)", "loss_freq.png"),
    ("loss_latent", "Zero-latent regularization", "loss_latent.png"),
    ("cover_stego_psnr", "Cover/Stego PSNR (dB)", "psnr_cover_stego.png"),
    ("secret_recovery_psnr", "Secret/Recovery PSNR (dB)", "psnr_secret_recovery.png"),
    ("cover_stego_ssim", "Cover/Stego SSIM", "ssim_cover_stego.png"),
    ("secret_recovery_ssim", "Secret/Recovery SSIM", "ssim_secret_recovery.png"),
    ("cover_stego_mae", "Cover/Stego MAE", "mae_cover_stego.png"),
    ("secret_recovery_mae", "Secret/Recovery MAE", "mae_secret_recovery.png"),
    ("cover_stego_rmse", "Cover/Stego RMSE", "rmse_cover_stego.png"),
    ("secret_recovery_rmse", "Secret/Recovery RMSE", "rmse_secret_recovery.png"),
]


def update_plots(metrics_dir, plots_dir):
    rows = read_metrics_csv(metrics_dir)
    if len(rows) == 0:
        return

    epochs = [int(r["epoch"]) for r in rows]

    def col(name):
        return [float(r[name]) for r in rows]

    for base_key, title, fname in PLOT_SPECS:
        train_key, val_key = f"train_{base_key}", f"val_{base_key}"
        if train_key not in rows[0] and val_key not in rows[0]:
            continue
        plt.figure(figsize=(6, 4))
        if train_key in rows[0]:
            plt.plot(epochs, col(train_key), marker="o", markersize=2, label="train")
        if val_key in rows[0]:
            plt.plot(epochs, col(val_key), marker="o", markersize=2, label="val")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, fname), dpi=150)
        plt.close()

    # combined loss curve: all four loss terms, train (solid) vs val (dashed)
    loss_terms = [("loss_emb", "L_emb"), ("loss_ext", "L_ext"),
                  ("loss_freq", "L_freq"), ("loss_total", "L_total")]
    plt.figure(figsize=(7, 5))
    for base_key, label in loss_terms:
        train_key, val_key = f"train_{base_key}", f"val_{base_key}"
        if train_key in rows[0]:
            plt.plot(epochs, col(train_key), linestyle="-", label=f"{label} (train)")
        if val_key in rows[0]:
            plt.plot(epochs, col(val_key), linestyle="--", label=f"{label} (val)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & validation losses")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "all_losses.png"), dpi=150)
    plt.close()
