"""
train.py
=========
End-to-end training script for DenseJIN.

Usage
-----
    python train.py                      # uses config.py defaults
    python train.py --data_root /path/to/data --epochs 200
    python train.py --resume             # explicit resume (also automatic
                                          # by default, see config.resume)

The configured train_dir_name, valid_dir_name, and test_dir_name are loaded
independently. Each may be an absolute path or a path relative to data_root.

Everything produced by a run is written to config.results_dir:
    results/
        plots/        <- metric curve PNGs, updated every epoch
        samples/      <- per-epoch cover/secret/stego/recovered-secret PNGs
        metrics/      <- metrics.csv (one row per epoch)
        checkpoints/  <- epoch_XXXXX.pth (resumable)
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import get_config
from dataset import load_images_from_folder, DenseJINDataset
from model import DenseJIN
from losses import DenseJINLoss
from metrics import compute_all_metrics
from distortions import DistortionPipeline
import utils


def parse_args(cfg):
    p = argparse.ArgumentParser(description="Train DenseJIN")
    p.add_argument("--data_root", type=str, default=cfg.data_root)
    p.add_argument("--results_dir", type=str, default=cfg.results_dir)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.batch_size)
    p.add_argument("--patch_size", type=int, default=cfg.patch_size)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--device", type=str, default=cfg.device)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--resume", action="store_true", default=cfg.resume)
    p.add_argument("--max_side", type=int, default=cfg.max_side)
    p.add_argument("--no_distortion", action="store_true",
                    help="Disable the robustness distortion pipeline "
                         "(noise/blur/resize between embedding and "
                         "extraction); trains the original, non-robust "
                         "DenseJIN exactly as before.")
    return p.parse_args()


def build_dataloaders(cfg):
    """Load the three configured splits independently; never split train data."""
    train_images = load_images_from_folder(
        cfg.data_root, cfg.train_dir_name, max_side=cfg.max_side,
        split_name="train")
    val_images = load_images_from_folder(
        cfg.data_root, cfg.valid_dir_name, max_side=cfg.max_side,
        split_name="validation")
    test_images = load_images_from_folder(
        cfg.data_root, cfg.test_dir_name, max_side=cfg.max_side,
        split_name="test")

    print(f"[data] train images: {len(train_images)}  "
          f"validation images: {len(val_images)}  test images: {len(test_images)}")

    train_ds = DenseJINDataset(train_images, cfg.patch_size, train=True)
    val_ds = DenseJINDataset(val_images, cfg.patch_size, train=False)
    test_ds = DenseJINDataset(test_images, cfg.patch_size, train=False)

    common = dict(batch_size=cfg.batch_size * 2,
                  num_workers=cfg.num_workers,
                  pin_memory=cfg.pin_memory)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    # Evaluation loaders are deterministic and retain their final partial batch.
    eval_common = dict(batch_size=cfg.batch_size * 2,
                       num_workers=max(0, cfg.num_workers // 2),
                       pin_memory=cfg.pin_memory, shuffle=False, drop_last=False)
    val_loader = DataLoader(val_ds, **eval_common)
    test_loader = DataLoader(test_ds, **eval_common)
    return train_loader, val_loader, test_loader


def split_cover_secret(batch: torch.Tensor):
    """Splits a batch of images in half: first half -> cover images,
    second half -> secret images. If the batch has an odd size (can
    happen for the last, non-dropped batch of a small test set), the
    extra sample is discarded so both halves are equal length."""
    b = batch.shape[0] // 2
    return batch[:b], batch[b:2 * b]


METRIC_KEYS = ["loss_total", "loss_emb", "loss_ext", "loss_freq", "loss_latent",
               "cover_stego_psnr", "cover_stego_ssim", "cover_stego_mae", "cover_stego_rmse",
               "secret_recovery_psnr", "secret_recovery_ssim", "secret_recovery_mae", "secret_recovery_rmse"]


def _batch_stats(cover, secret, stego, secret_rec, latent, criterion):
    """Losses + full metric suite for one (cover, secret, stego,
    secret_rec) batch. `stego`/`secret_rec` may be fp16 (under autocast);
    metrics are always computed in fp32."""
    _, loss_dict = criterion(cover, stego, secret, secret_rec, latent)

    stego_f, secret_rec_f = stego.float(), secret_rec.float()
    m1 = compute_all_metrics(stego_f, cover)
    m2 = compute_all_metrics(secret_rec_f, secret)

    stats = dict(loss_dict)
    stats["cover_stego_psnr"] = m1["psnr"]
    stats["cover_stego_ssim"] = m1["ssim"]
    stats["cover_stego_mae"] = m1["mae"]
    stats["cover_stego_rmse"] = m1["rmse"]
    stats["secret_recovery_psnr"] = m2["psnr"]
    stats["secret_recovery_ssim"] = m2["ssim"]
    stats["secret_recovery_mae"] = m2["mae"]
    stats["secret_recovery_rmse"] = m2["rmse"]
    return stats


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, use_amp, criterion,
             distortion=None, num_batches=None):
    model.eval()
    agg = {k: 0.0 for k in METRIC_KEYS}
    n = 0
    last_batch = None

    for i, batch in enumerate(loader):
        if num_batches is not None and i >= num_batches:
            break
        cover, secret = split_cover_secret(batch)
        if cover.shape[0] == 0:
            continue
        cover, secret = cover.to(device), secret.to(device)

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                             dtype=amp_dtype, enabled=use_amp):
            stego, latent = model.embed(cover, secret)
            # Robustness distortion layer (noise/blur/resize), applied
            # between the embedding and extraction networks exactly as
            # during training, so validation metrics reflect what the
            # extractor actually has to cope with. See distortions.py.
            extract_input = distortion.apply(stego) if distortion is not None else stego
            _, secret_rec = model.extract(extract_input)

        stats = _batch_stats(cover, secret, stego, secret_rec, latent, criterion)
        for k in METRIC_KEYS:
            agg[k] += stats[k]
        n += 1

        last_batch = (cover, secret, stego.float(), secret_rec.float())

    if n == 0:
        raise RuntimeError("Evaluation loader produced no batches; "
                            "check dataset / batch_size settings.")

    for k in agg:
        agg[k] /= n

    model.train()
    return agg, last_batch


def main():
    cfg = get_config()
    args = parse_args(cfg)

    cfg.data_root = args.data_root
    cfg.results_dir = args.results_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.patch_size = args.patch_size
    cfg.lr = args.lr
    cfg.device = args.device
    cfg.use_amp = not args.no_amp
    cfg.resume = args.resume
    cfg.max_side = args.max_side
    cfg.use_distortion_pipeline = not args.no_distortion
    cfg.__post_init__()
    cfg.make_dirs()

    torch.manual_seed(cfg.seed)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    if device != cfg.device:
        print(f"[warn] CUDA not available, falling back to CPU. "
              f"float16 autocast performance on CPU is limited.")

    amp_dtype = torch.float16 if cfg.amp_dtype == "float16" else torch.bfloat16
    use_amp = cfg.use_amp and device == "cuda"

    # ------------------------------------------------------------------
    # Data (fully loaded into RAM)
    # ------------------------------------------------------------------
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    # ------------------------------------------------------------------
    # Model / optimizer / scheduler / scaler
    # ------------------------------------------------------------------
    model = DenseJIN(
        image_channels=cfg.channels,
        num_invertible_blocks=cfg.num_invertible_blocks,
        growth_rate=cfg.dense_growth_rate,
        num_layers=cfg.dense_num_layers,
        clamp=cfg.clamp,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_halve_every, gamma=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    criterion = DenseJINLoss(cfg.lambda_emb, cfg.lambda_ext,
                              cfg.lambda_freq, cfg.norm_type,
                              cfg.lambda_latent)

    # ------------------------------------------------------------------
    # Robustness distortion pipeline. Sits between the stego image
    # produced by model.embed() and model.extract()'s input in training,
    # validation, and inference: embed -> stego
    # -> distortion pipeline -> distorted stego -> extract -> recovered
    # secret. L_emb / L_freq still compare against the CLEAN stego image;
    # only the extraction path (and therefore L_ext) sees the distortion.
    # ------------------------------------------------------------------
    distortion = DistortionPipeline(config=cfg.attack_config_dict()) \
        if cfg.use_distortion_pipeline else None
    if distortion is not None:
        print(f"[distortion] enabled -> jpeg={distortion.jpeg_enabled} "
              f"gaussian_noise={distortion.noise_enabled} "
              f"blur={distortion.blur_enabled} resize={distortion.resize_enabled} "
              f"noise_std={distortion.noise_std} "
              f"blur_strength={distortion.blur_strength} "
              f"resize_scale={distortion.resize_scale}")
    else:
        print("[distortion] disabled (--no_distortion): training the "
              "corrected model on a clean channel.")

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_epoch, global_iter = 0, 0
    if cfg.resume:
        ckpt_path = utils.find_latest_checkpoint(cfg.checkpoints_dir)
        if ckpt_path is not None:
            print(f"[resume] loading {ckpt_path}")
            epoch_loaded, global_iter = utils.load_checkpoint(
                ckpt_path, model, optimizer, scheduler, scaler,
                map_location=device,
                expected_architecture_version=cfg.architecture_version)
            start_epoch = epoch_loaded + 1
            print(f"[resume] resuming from epoch {start_epoch}, "
                  f"global_iter {global_iter}")
        else:
            print("[resume] no checkpoint found, starting from scratch")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in range(start_epoch, cfg.epochs):
        if global_iter >= cfg.total_iterations:
            print(f"[train] reached total_iterations={cfg.total_iterations}, stopping.")
            break

        model.train()
        t0 = time.time()
        running = {k: 0.0 for k in METRIC_KEYS}
        n_steps = 0

        for batch in train_loader:
            if global_iter >= cfg.total_iterations:
                break

            cover, secret = split_cover_secret(batch)
            if cover.shape[0] == 0:
                continue
            cover, secret = cover.to(device, non_blocking=True), secret.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                 dtype=amp_dtype, enabled=use_amp):
                stego, latent = model.embed(cover, secret)
                # Distort the stego image before extraction, as in validation
                # and inference. L_emb/L_freq still
                # compare against the clean `stego`, matching the diagram.
                extract_input = distortion.apply(stego) if distortion is not None else stego
                _, secret_rec = model.extract(extract_input)
                loss, loss_dict = criterion(
                    cover, stego, secret, secret_rec, latent)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Full metric suite (PSNR/SSIM/MAE/RMSE) on this training
            # batch too, so train and validation curves can be plotted
            # side by side. Detached + fp32, no extra graph/memory kept.
            with torch.no_grad():
                stego_f, secret_rec_f = stego.detach().float(), secret_rec.detach().float()
                m1 = compute_all_metrics(stego_f, cover)
                m2 = compute_all_metrics(secret_rec_f, secret)
            step_stats = dict(loss_dict)
            step_stats["cover_stego_psnr"] = m1["psnr"]
            step_stats["cover_stego_ssim"] = m1["ssim"]
            step_stats["cover_stego_mae"] = m1["mae"]
            step_stats["cover_stego_rmse"] = m1["rmse"]
            step_stats["secret_recovery_psnr"] = m2["psnr"]
            step_stats["secret_recovery_ssim"] = m2["ssim"]
            step_stats["secret_recovery_mae"] = m2["mae"]
            step_stats["secret_recovery_rmse"] = m2["rmse"]

            for k in running:
                running[k] += step_stats[k]
            n_steps += 1
            global_iter += 1

            if global_iter % cfg.log_every_iters == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"[epoch {epoch} iter {global_iter}] "
                      f"loss={loss_dict['loss_total']:.4f} "
                      f"emb={loss_dict['loss_emb']:.4f} "
                      f"ext={loss_dict['loss_ext']:.4f} "
                      f"freq={loss_dict['loss_freq']:.4f} "
                      f"latent={loss_dict['loss_latent']:.4f} "
                      f"cov/ste PSNR={step_stats['cover_stego_psnr']:.3f} "
                      f"sec/rec PSNR={step_stats['secret_recovery_psnr']:.3f} "
                      f"lr={lr_now:.3e}")

        for k in running:
            running[k] /= max(1, n_steps)

        # --------------------------------------------------------------
        # Validation is used during training; the test split stays untouched
        # until the final evaluation after training completes.
        # --------------------------------------------------------------
        eval_metrics, sample_batch = evaluate(model, val_loader, device,
                                               amp_dtype, use_amp, criterion,
                                               distortion=distortion,
                                               num_batches=20)
        cover_s, secret_s, stego_s, secret_rec_s = sample_batch

        epoch_time = time.time() - t0
        print(f"[epoch {epoch}] time={epoch_time:.1f}s "
              f"train_loss={running['loss_total']:.4f} "
              f"val_loss={eval_metrics['loss_total']:.4f} "
              f"train cov/ste PSNR={running['cover_stego_psnr']:.3f} "
              f"val cov/ste PSNR={eval_metrics['cover_stego_psnr']:.3f} "
              f"train sec/rec PSNR={running['secret_recovery_psnr']:.3f} "
              f"val sec/rec PSNR={eval_metrics['secret_recovery_psnr']:.3f}")

        # --------------------------------------------------------------
        # Save samples / metrics / plots / checkpoint (requirement 3)
        # --------------------------------------------------------------
        utils.save_sample_grid(cfg.samples_dir, epoch, cover_s, secret_s,
                                stego_s, secret_rec_s,
                                n_samples=cfg.num_sample_images)

        row = {"epoch": epoch, "global_iter": global_iter,
               "epoch_time_sec": round(epoch_time, 2)}
        row.update({f"train_{k}": v for k, v in running.items()})
        row.update({f"val_{k}": v for k, v in eval_metrics.items()})
        utils.append_metrics_csv(cfg.metrics_dir, row)
        utils.update_plots(cfg.metrics_dir, cfg.plots_dir)

        if (epoch + 1) % cfg.checkpoint_every_epoch == 0:
            path = utils.save_checkpoint(cfg.checkpoints_dir, epoch,
                                          global_iter, model, optimizer,
                                          scheduler, scaler, cfg)
            print(f"[checkpoint] saved {path}")

    # --------------------------------------------------------------
    # Final evaluation on the independent test split (once only)
    # --------------------------------------------------------------
    print("[test] evaluating final model on the independent test split...")
    test_metrics, _ = evaluate(model, test_loader, device, amp_dtype, use_amp,
                               criterion, distortion=distortion, num_batches=None)
    for key, value in test_metrics.items():
        print(f"[test] {key}={value:.6f}")

    # Store test results separately so they do not contaminate epoch plots.
    import csv
    test_metrics_path = f"{cfg.metrics_dir}/test_metrics.csv"
    with open(test_metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split"] + list(test_metrics.keys()))
        writer.writeheader()
        writer.writerow({"split": "test", **test_metrics})
    print(f"[test] metrics saved to {test_metrics_path}")
    print("[train] finished.")


if __name__ == "__main__":
    main()
