"""DenseJIN trainer. Run with `python -m DenseJIN.train --help` from Ankur/."""
import argparse, csv
from dataclasses import replace
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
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

PYTORCH_CUDA_ALLOC_CONF = True


def _device(name): return torch.device(
    "cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def _metrics(cover, secret, output):
    c, s = batch_metrics(cover, output["stego"]), batch_metrics(secret, output["recovered_secret"])
    return {f"cover_stego_{k}": v for k, v in c.items()} | {f"secret_recovered_{k}": v for k, v in s.items()}


def _epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, use_amp=False, amp_dtype=torch.float16,
           limit=None):
    train = optimizer is not None
    model.train(train)
    totals, count = {}, 0
    for i, (cover, secret) in enumerate(loader):
        if limit and i >= limit: break
        cover, secret = cover.to(device, non_blocking=True), secret.to(device, non_blocking=True)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            out = model(cover, secret)
            loss, parts = loss_fn(cover, secret, out["stego"], out["recovered_secret"])
        if train:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
        values = {k: float(v) for k, v in parts.items()} | _metrics(cover, secret, out)
        n = cover.shape[0];
        count += n
        for k, v in values.items(): totals[k] = totals.get(k, 0.) + v * n
    return {k: v / count for k, v in totals.items()}


def _write(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def _plot(rows, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    epochs = [r["epoch"] for r in rows]
    keys = ("total_loss", "embedding_loss", "extraction_loss", "low_frequency_loss", "cover_stego_psnr",
            "cover_stego_ssim", "cover_stego_mse", "cover_stego_mae", "cover_stego_rmse", "secret_recovered_psnr",
            "secret_recovered_ssim", "secret_recovered_mse", "secret_recovered_mae", "secret_recovered_rmse")
    for key in keys:
        fig, ax = plt.subplots(figsize=(7, 4))
        for split, label in (("train", "Train"), ("val", "Validation")):
            field = f"{split}_{key}"
            if field in rows[0]: ax.plot(epochs, [r[field] for r in rows], label=label)
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").title())
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{key}.png", dpi=160)
        plt.close(fig)


def _save_samples(cover, secret, out, directory, epoch):
    root = Path(directory) / f"epoch_{epoch:03d}"
    root.mkdir(parents=True, exist_ok=True)
    cover_cpu = cover.detach().cpu().float()
    secret_cpu = secret.detach().cpu().float()
    stego_cpu = out["stego"].detach().cpu().float()
    rec_secret_cpu = out["recovered_secret"].detach().cpu().float()
    values = {
        "cover": cover_cpu,
        "secret": secret_cpu,
        "stego": stego_cpu,
        "recovered_secret": rec_secret_cpu,
        "cover_stego_residual": (cover_cpu - stego_cpu).abs() * 8,
        "secret_recovery_residual": (secret_cpu - rec_secret_cpu).abs() * 8,
    }
    for name, value in values.items(): save_image(value[:1].clamp(0, 1), root / f"{name}.png")
    save_comparison(list(values.values()), root / "comparison.png", [x.replace("_", " ").title() for x in values])


def main():
    parser = argparse.ArgumentParser();
    parser.add_argument("--dataset-dir");
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP (fp16)")
    parser.add_argument("--amp-dtype", type=str, choices=["float16", "bfloat16"], default=None,
                        help="Precision for AMP")
    args = parser.parse_args()
    cfg = DenseJINConfig()
    for key, value in {"dataset_dir": args.dataset_dir, "epochs": args.epochs, "image_size": args.image_size,
                       "batch_size": args.batch_size, "num_blocks": args.blocks,
                       "num_workers": args.num_workers}.items():
        if value is not None: cfg = replace(cfg, **{key: value})
    if args.no_amp:
        cfg = replace(cfg, use_amp=False)
    if args.amp_dtype:
        cfg = replace(cfg, amp_dtype=args.amp_dtype)
    set_seed(cfg.seed)
    device = _device(cfg.device)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    use_amp = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    paths = split_image_paths(cfg.dataset_dir, cfg.seed)
    train_p, val_p, _ = paths
    if args.overfit: train_p = val_p = train_p[:min(8, len(train_p))]
    pin_memory = device.type == "cuda"
    loaders = [DataLoader(ImagePairDataset(p, cfg.image_size, train=is_train, seed=cfg.seed), batch_size=cfg.batch_size,
                          shuffle=is_train, num_workers=cfg.num_workers, pin_memory=pin_memory) for p, is_train in
               ((train_p, True), (val_p, False))]
    model = DenseJIN(cfg.image_channels, cfg.num_blocks, cfg.dense_growth, cfg.dense_layers, cfg.nium_base_channels,
                     cfg.clamp).to(device)
    loss_fn = DenseJINLoss(cfg.lambda_emb, cfg.lambda_ext, cfg.lambda_freq, cfg.distance).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, cfg.lr_halve_every, gamma=.5)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        train = _epoch(model, loaders[0], loss_fn, device, opt, scaler=scaler, use_amp=use_amp, amp_dtype=amp_dtype)
        val = _epoch(model, loaders[1], loss_fn, device, scaler=None, use_amp=use_amp, amp_dtype=amp_dtype)
        row = {"epoch": epoch} | {f"train_{k}": v for k, v in train.items()} | {f"val_{k}": v for k, v in val.items()}
        history.append(row)
        _write(history, Path(cfg.results_dir) / "metrics" / "history.csv")
        _plot(history, Path(cfg.results_dir) / "plots")
        save_checkpoint(Path(cfg.results_dir) / "checkpoints" / "last_model.pth", model, opt, epoch, history,
                        cfg.asdict())
        sched.step()
        with torch.no_grad():
            c, s = next(iter(loaders[1]))
            c, s = c.to(device), s.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(c, s)
            _save_samples(c, s, out, Path(cfg.results_dir) / "samples", epoch)
        print(f"epoch={epoch} train={train['total_loss']:.5f} val={val['total_loss']:.5f}")


if __name__ == "__main__": main()
