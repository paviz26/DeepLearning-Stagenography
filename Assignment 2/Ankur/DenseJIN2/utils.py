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
                     scheduler, scaler, config, early_stopping_state=None):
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
        "early_stopping_state": early_stopping_state,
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
                     map_location="cpu", return_early_stopping_state=False):
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    result = (ckpt.get("epoch", 0), ckpt.get("global_iter", 0))
    if return_early_stopping_state:
        return result + (ckpt.get("early_stopping_state"),)
    return result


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
    if not file_exists:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    # Check existing header to see if schema matches
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        existing_headers = next(reader, [])

    row_keys = list(row.keys())
    missing_in_existing = [k for k in row_keys if k not in existing_headers]

    if missing_in_existing:
        # Schema expanded (e.g. adding train metrics to previously logged val metrics)
        new_headers = existing_headers + missing_in_existing
        with open(path, "r", newline="") as f:
            all_rows = list(csv.DictReader(f))
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=new_headers)
            writer.writeheader()
            writer.writerows(all_rows)
            writer.writerow(row)
    else:
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=existing_headers, extrasaction="ignore")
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
def update_plots(metrics_dir, plots_dir):
    rows = read_metrics_csv(metrics_dir)
    if len(rows) == 0:
        return

    epochs = [int(r["epoch"]) for r in rows]

    def col(name):
        res = []
        for r in rows:
            val = r.get(name, "")
            res.append(float(val) if val != "" and val is not None else None)
        return res

    # 1. Plots for metrics that may exist individually or have train vs val pairs
    paired_specs = [
        # (train_col, val_col, metric_title, filename)
        ("loss_total", "val_loss_total", "Total Loss", "loss_total.png"),
        ("loss_emb", "val_loss_emb", "Embedding Loss (L_emb)", "loss_emb.png"),
        ("loss_ext", "val_loss_ext", "Extracting Loss (L_ext)", "loss_ext.png"),
        ("loss_freq", "val_loss_freq", "Low-frequency Wavelet Loss (L_freq)", "loss_freq.png"),
        ("train_cover_stego_psnr", "cover_stego_psnr", "Cover/Stego PSNR (dB)", "psnr_cover_stego.png"),
        ("train_secret_recovery_psnr", "secret_recovery_psnr", "Secret/Recovery PSNR (dB)", "psnr_secret_recovery.png"),
        ("train_cover_stego_ssim", "cover_stego_ssim", "Cover/Stego SSIM", "ssim_cover_stego.png"),
        ("train_secret_recovery_ssim", "secret_recovery_ssim", "Secret/Recovery SSIM", "ssim_secret_recovery.png"),
        ("train_cover_stego_mae", "cover_stego_mae", "Cover/Stego MAE", "mae_cover_stego.png"),
        ("train_secret_recovery_mae", "secret_recovery_mae", "Secret/Recovery MAE", "mae_secret_recovery.png"),
        ("train_cover_stego_rmse", "cover_stego_rmse", "Cover/Stego RMSE", "rmse_cover_stego.png"),
        ("train_secret_recovery_rmse", "secret_recovery_rmse", "Secret/Recovery RMSE", "rmse_secret_recovery.png"),
    ]

    for train_key, val_key, title, fname in paired_specs:
        has_train = any(train_key in r and r[train_key] != "" for r in rows)
        has_val = any(val_key in r and r[val_key] != "" for r in rows)
        if not has_train and not has_val:
            continue

        plt.figure(figsize=(7, 4.5))
        if has_train:
            t_vals = col(train_key)
            valid_pts = [(e, v) for e, v in zip(epochs, t_vals) if v is not None]
            if valid_pts:
                es, vs = zip(*valid_pts)
                plt.plot(es, vs, marker="o", markersize=2, label="Train", color="#1f77b4")
        if has_val:
            v_vals = col(val_key)
            valid_pts = [(e, v) for e, v in zip(epochs, v_vals) if v is not None]
            if valid_pts:
                es, vs = zip(*valid_pts)
                label_name = "Validation" if has_train else title
                color_name = "#ff7f0e" if has_train else "#1f77b4"
                plt.plot(es, vs, marker="s" if has_train else "o", markersize=2, label=label_name, color=color_name)

        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"{title} (Train vs Validation)" if (has_train and has_val) else title)
        if has_train and has_val:
            plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, fname), dpi=150)
        plt.close()

    # 2. Combined training losses
    plt.figure(figsize=(7, 5))
    for key, label in [("loss_emb", "Train L_emb"), ("loss_ext", "Train L_ext"),
                       ("loss_freq", "Train L_freq"), ("loss_total", "Train L_total")]:
        if any(key in r and r[key] != "" for r in rows):
            t_vals = col(key)
            valid_pts = [(e, v) for e, v in zip(epochs, t_vals) if v is not None]
            if valid_pts:
                es, vs = zip(*valid_pts)
                plt.plot(es, vs, label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training losses")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "all_losses.png"), dpi=150)
    plt.close()

    # 3. Dedicated Train vs Validation Loss summary curve
    has_val_loss = any("val_loss_total" in r and r["val_loss_total"] != "" for r in rows)
    if has_val_loss:
        plt.figure(figsize=(7, 4.5))
        t_vals = [(e, v) for e, v in zip(epochs, col("loss_total")) if v is not None]
        v_vals = [(e, v) for e, v in zip(epochs, col("val_loss_total")) if v is not None]
        if t_vals:
            plt.plot([x[0] for x in t_vals], [x[1] for x in t_vals], marker="o", markersize=2, label="Train Total Loss", color="#1f77b4")
        if v_vals:
            plt.plot([x[0] for x in v_vals], [x[1] for x in v_vals], marker="s", markersize=2, label="Val Total Loss", color="#ff7f0e")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Train vs Validation Total Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "train_val_loss_comparison.png"), dpi=150)
        plt.close()
