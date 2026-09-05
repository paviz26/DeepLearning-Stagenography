"""DenseJIN trainer with iteration-based training loop.

Run with:
    python -m DenseJIN.train --help        (from Assignment 1/Ankur/)
    python -m DenseJIN.train --overfit --no-amp   (tiny overfit experiment)

Paper training spec:
    - 500K iterations (NOT epochs)
    - Batch size: 8
    - LR: 10^{-4.5}, halved every 10K iterations
    - Adam optimizer
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons.dataset import ImagePairDataset, split_image_paths
from commons.metrics.metrics import batch_metrics
from commons.utils.checkpoint import save_checkpoint
from commons.utils.seed import set_seed
from commons.utils.visualization import save_comparison

try:
    from .config import DenseJINConfig
    from .model import DenseJIN
    from .losses import DenseJINLoss
except ImportError:
    from config import DenseJINConfig
    from model import DenseJIN
    from losses import DenseJINLoss


def _device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _metrics(cover, secret, output):
    """Compute all metrics for logging."""
    with torch.no_grad():
        c = batch_metrics(cover, output["stego"])
        s = batch_metrics(secret, output["recovered_secret"])
    return (
        {f"cover_stego_{k}": v for k, v in c.items()}
        | {f"secret_recovered_{k}": v for k, v in s.items()}
    )


def _save_samples(cover, secret, out, directory, iteration):
    """Save sample images for visual inspection."""
    root = Path(directory) / f"iter_{iteration:07d}"
    root.mkdir(parents=True, exist_ok=True)

    cover_cpu = cover.detach().cpu().float()
    secret_cpu = secret.detach().cpu().float()
    stego_cpu = out["stego"].detach().cpu().float()
    rec_secret_cpu = out["recovered_secret"].detach().cpu().float()

    # Diagnostic stats
    with open(root / "tensor_stats.txt", "w") as f:
        for name, tensor in [("stego", stego_cpu),
                             ("recovered_secret", rec_secret_cpu)]:
            f.write(
                f"{name}: min={tensor.min():.4f} max={tensor.max():.4f} "
                f"mean={tensor.mean():.4f} std={tensor.std():.4f}\n"
            )

    values = {
        "cover": cover_cpu,
        "secret": secret_cpu,
        "stego": stego_cpu,
        "recovered_secret": rec_secret_cpu,
        "cover_stego_residual": (cover_cpu - stego_cpu).abs() * 8,
        "secret_recovery_residual": (secret_cpu - rec_secret_cpu).abs() * 8,
    }
    for name, value in values.items():
        save_image(value[:1].clamp(0, 1), root / f"{name}.png")

    save_comparison(
        list(values.values()),
        root / "comparison.png",
        [x.replace("_", " ").title() for x in values],
    )


def _write_csv(rows, path):
    """Write metrics history to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def _plot_history(rows, directory):
    """Plot training metrics."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    iterations = [r["iteration"] for r in rows]
    keys = (
        "total_loss", "embedding_loss", "extraction_loss",
        "low_frequency_loss", "cover_stego_psnr", "cover_stego_ssim",
        "secret_recovered_psnr", "secret_recovered_ssim",
    )
    for key in keys:
        if key not in rows[0]:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(iterations, [r[key] for r in rows])
        ax.set(xlabel="Iteration", ylabel=key.replace("_", " ").title())
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(directory / f"{key}.png", dpi=160)
        plt.close(fig)


def infinite_loader(loader):
    """Yield batches from loader, cycling through epochs."""
    while True:
        for batch in loader:
            yield batch


def main():
    parser = argparse.ArgumentParser(description="DenseJIN Trainer")
    parser.add_argument("--dataset-dir", type=str)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--overfit", action="store_true",
                        help="Tiny overfit experiment with 1-8 images")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable AMP (use FP32)")
    parser.add_argument("--amp", action="store_true",
                        help="Enable AMP")
    parser.add_argument("--amp-dtype", type=str,
                        choices=["float16", "bfloat16"])
    parser.add_argument("--gradient-clip", type=float,
                        help="Gradient clip norm (0=disabled)")
    parser.add_argument("--checkpoint", type=str,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = DenseJINConfig()

    # Apply command-line overrides
    overrides = {}
    if args.dataset_dir is not None:
        overrides["dataset_dir"] = args.dataset_dir
    if args.max_iterations is not None:
        overrides["max_iterations"] = args.max_iterations
    if args.image_size is not None:
        overrides["image_size"] = args.image_size
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.blocks is not None:
        overrides["num_blocks"] = args.blocks
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.no_amp:
        overrides["use_amp"] = False
    if args.amp:
        overrides["use_amp"] = True
    if args.amp_dtype:
        overrides["amp_dtype"] = args.amp_dtype
    if args.gradient_clip is not None:
        overrides["gradient_clip_norm"] = args.gradient_clip
    if args.checkpoint:
        overrides["checkpoint"] = args.checkpoint

    if overrides:
        cfg = replace(cfg, **overrides)

    # Overfit mode: small dataset, more frequent saves
    if args.overfit:
        cfg = replace(
            cfg,
            max_iterations=2000,
            save_every=500,
            sample_every=100,
            log_every=10,
            val_every=100,
        )

    set_seed(cfg.seed)
    device = _device(cfg.device)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    use_amp = cfg.use_amp and device.type == "cuda"

    print(f"Device: {device}")
    print(f"AMP: {use_amp} (dtype={cfg.amp_dtype})")
    print(f"Max iterations: {cfg.max_iterations}")
    print(f"Batch size: {cfg.batch_size}")
    print(f"Learning rate: {cfg.lr:.6e}")
    print(f"LR halve every: {cfg.lr_halve_every}")
    clip_msg = cfg.gradient_clip_norm if cfg.gradient_clip_norm > 0 else "disabled"
    print(f"Gradient clip: {clip_msg}")

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )

    # Dataset
    paths = split_image_paths(cfg.dataset_dir, cfg.seed)
    train_p, val_p, _ = paths
    if args.overfit:
        train_p = val_p = train_p[:min(8, len(train_p))]
        print(f"OVERFIT MODE: using {len(train_p)} images")

    pin_memory = device.type == "cuda"
    train_ds = ImagePairDataset(
        train_p, cfg.image_size, train=True, seed=cfg.seed
    )
    val_ds = ImagePairDataset(
        val_p, cfg.image_size, train=False, seed=cfg.seed
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
    )

    # Model
    model = DenseJIN(
        cfg.image_channels, cfg.num_blocks, cfg.dense_growth,
        cfg.dense_layers, cfg.nium_base_channels, cfg.clamp,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Loss
    loss_fn = DenseJINLoss(
        cfg.lambda_emb, cfg.lambda_ext, cfg.lambda_freq, cfg.distance
    ).to(device)

    # Optimizer: Adam [PAPER]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # Resume from checkpoint if specified
    start_iteration = 0
    history = []
    if cfg.checkpoint and Path(cfg.checkpoint).exists():
        ckpt = torch.load(cfg.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "iteration" in ckpt:
            start_iteration = ckpt["iteration"]
        if "history" in ckpt:
            history = ckpt["history"]
        print(f"Resumed from iteration {start_iteration}")

    # Iteration-based training loop
    model.train()
    train_iter = infinite_loader(train_loader)
    results_dir = Path(cfg.results_dir)

    # Running averages for logging
    running_loss = {}
    running_count = 0
    epoch = 0
    batches_per_epoch = max(len(train_loader), 1)

    for iteration in range(start_iteration, cfg.max_iterations):
        # Track epoch for display
        if iteration > start_iteration and (iteration - start_iteration) % batches_per_epoch == 0:
            epoch += 1

        # [PAPER] Learning rate halved every 10K iterations
        lr_step = iteration // cfg.lr_halve_every
        current_lr = cfg.lr * (0.5 ** lr_step)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        # Get next batch
        cover, secret = next(train_iter)
        cover = cover.to(device, non_blocking=True)
        secret = secret.to(device, non_blocking=True)

        # Forward
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype,
            enabled=use_amp and device.type == "cuda"
        ):
            out = model(cover, secret)
            loss, parts = loss_fn(
                cover, secret, out["stego"], out["recovered_secret"]
            )

        # Backward
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if cfg.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.gradient_clip_norm
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.gradient_clip_norm
                )
            optimizer.step()

        # Accumulate running metrics
        n = cover.shape[0]
        values = {k: float(v) for k, v in parts.items()}
        values.update(_metrics(cover, secret, out))
        for k, v in values.items():
            running_loss[k] = running_loss.get(k, 0.0) + v * n
        running_count += n

        # Log every N iterations
        if (iteration + 1) % cfg.log_every == 0:
            avg = {k: v / running_count for k, v in running_loss.items()}
            # Diagnostic: print recovered secret stats
            with torch.no_grad():
                rs = out["recovered_secret"]
                st = out["stego"]
            print(
                f"iter={iteration+1:>7d} epoch={epoch:>3d} "
                f"lr={current_lr:.2e} "
                f"loss={avg['total_loss']:.5f} "
                f"emb={avg['embedding_loss']:.5f} "
                f"ext={avg['extraction_loss']:.5f} "
                f"freq={avg['low_frequency_loss']:.5f} "
                f"cs_psnr={avg.get('cover_stego_psnr', 0):.2f} "
                f"sr_psnr={avg.get('secret_recovered_psnr', 0):.2f} "
                f"| stego[{st.min():.3f},{st.max():.3f}] "
                f"rec_s[{rs.min():.3f},{rs.max():.3f},"
                f"m={rs.mean():.3f},s={rs.std():.3f}]"
            )
            running_loss = {}
            running_count = 0

        # Save samples
        if (iteration + 1) % cfg.sample_every == 0:
            model.eval()
            with torch.no_grad():
                c_val, s_val = next(iter(val_loader))
                c_val = c_val.to(device)
                s_val = s_val.to(device)
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype,
                    enabled=use_amp
                ):
                    out_val = model(c_val, s_val)
                _save_samples(
                    c_val, s_val, out_val,
                    results_dir / "samples", iteration + 1
                )
            model.train()

        # Validate and record history
        if (iteration + 1) % cfg.val_every == 0:
            model.eval()
            val_totals = {}
            val_count = 0
            with torch.no_grad():
                for c_val, s_val in val_loader:
                    c_val = c_val.to(device, non_blocking=True)
                    s_val = s_val.to(device, non_blocking=True)
                    with torch.autocast(
                        device_type=device.type, dtype=amp_dtype,
                        enabled=use_amp
                    ):
                        out_val = model(c_val, s_val)
                        _, val_parts = loss_fn(
                            c_val, s_val,
                            out_val["stego"],
                            out_val["recovered_secret"]
                        )
                    vn = c_val.shape[0]
                    val_values = {k: float(v) for k, v in val_parts.items()}
                    val_values.update(_metrics(c_val, s_val, out_val))
                    for k, v in val_values.items():
                        val_totals[k] = val_totals.get(k, 0.0) + v * vn
                    val_count += vn

            val_avg = {k: v / val_count for k, v in val_totals.items()}
            row = {"iteration": iteration + 1, "epoch": epoch}
            row.update(val_avg)
            history.append(row)
            _write_csv(history, results_dir / "metrics" / "history.csv")
            _plot_history(history, results_dir / "plots")

            print(
                f"  [VAL] iter={iteration+1} "
                f"loss={val_avg['total_loss']:.5f} "
                f"cs_psnr={val_avg.get('cover_stego_psnr', 0):.2f} "
                f"sr_psnr={val_avg.get('secret_recovered_psnr', 0):.2f}"
            )
            model.train()

        # Save checkpoint
        if (iteration + 1) % cfg.save_every == 0:
            ckpt_path = results_dir / "checkpoints" / "last_model.pth"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "iteration": iteration + 1,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history,
                "config": cfg.asdict(),
            }, ckpt_path)

    print("Training complete.")


if __name__ == "__main__":
    main()
