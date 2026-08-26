import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import CFG, config_dict
from dataset import DIV2KPairDataset, split_paths
from commons.models import DCTUNetSteganography
from commons.attacks import AttackPipeline
from commons.losses.losses import steganography_loss
from commons.metrics.metrics import batch_metrics
from commons.utils.seed import set_seed
from commons.utils.visualization import save_comparison, plot_metrics
from commons.utils.checkpoint import save_checkpoint, load_checkpoint


def device_info():
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected device: {device}")
    return device


def make_loader(ds, shuffle):
    num_workers = 0 if ds.is_device_resident else CFG.NUM_WORKERS
    kwargs = dict(
        batch_size=CFG.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        # Pinning only applies to CPU tensors. Device-resident samples already
        # bypass the host-to-device copy entirely.
        pin_memory=torch.cuda.is_available() and not ds.is_device_resident,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(ds, **kwargs)


def preload_dataset_to_vram(ds, device, name):
    """Optionally stage an entire split in VRAM before loader construction."""
    if not (CFG.PRELOAD_DATA_TO_VRAM and device.type == "cuda"):
        return ds
    ds.preload_to(device)
    print(f"{name} staged in VRAM: {ds.resident_bytes / 1024 ** 3:.2f} GiB (uint8)")
    return ds


def run_epoch(model, loader, device, optimizer=None, attack_pipeline=None, training=False):
    model.train(training)
    totals = {"loss": 0.0, "mse": 0.0, "psnr": 0.0, "ssim": 0.0,
              "cover_stego_psnr": 0.0, "cover_stego_ssim": 0.0}
    count = 0

    for cover, secret in loader:
        cover, secret = cover.to(device, non_blocking=True), secret.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            out = model(cover, secret)
            decoder_input = out["stego"]
            if attack_pipeline is not None:
                decoder_input, _ = attack_pipeline(decoder_input, enabled=training and CFG.USE_ATTACKS)
            recovered = model.recover(decoder_input)
            total, _, _ = steganography_loss(
                cover, out["stego"], secret, recovered,
                CFG.LAMBDA_SECRET, CFG.LAMBDA_COVER
            )

        if training:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        n = cover.shape[0]
        sm = batch_metrics(secret, recovered)
        cm = batch_metrics(cover, out["stego"])
        totals["loss"] += total.detach().item() * n
        totals["mse"] += sm["mse"] * n
        totals["psnr"] += sm["psnr"] * n
        totals["ssim"] += sm["ssim"] * n
        totals["cover_stego_psnr"] += cm["psnr"] * n
        totals["cover_stego_ssim"] += cm["ssim"] * n
        count += n

    return {k: v / count for k, v in totals.items()}


@torch.no_grad()
def save_validation_sample(model, loader, device, path, attack_pipeline):
    model.eval()
    cover, secret = next(iter(loader))
    cover, secret = cover.to(device), secret.to(device)
    out = model(cover, secret)
    attacked, _ = attack_pipeline(out["stego"], enabled=True)
    recovered = model.recover(attacked)
    save_comparison(
        [cover, secret, out["stego"], recovered],
        path,
        ["Cover", "Secret", "Stego", "Recovered Secret"]
    )
    save_comparison(
        [cover, secret, out["stego"], attacked, model.recover(attacked)],
        str(path).replace(".png", "_attacked.png"),
        ["Cover", "Secret", "Stego", "Attacked", "Recovered"]
    )


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    set_seed(CFG.SEED)
    device = device_info()

    train_paths, val_paths, test_paths = split_paths(CFG.DATASET_DIR, CFG.SEED)
    print(f"Images: total={len(train_paths) + len(val_paths) + len(test_paths)}, "
          f"train={len(train_paths)}, val={len(val_paths)}, test={len(test_paths)}")

    train_ds = DIV2KPairDataset(train_paths, CFG.IMAGE_SIZE, True, CFG.SEED)
    val_ds = DIV2KPairDataset(val_paths, CFG.IMAGE_SIZE, False, CFG.SEED)
    test_ds = DIV2KPairDataset(test_paths, CFG.IMAGE_SIZE, False, CFG.SEED)
    train_ds = preload_dataset_to_vram(train_ds, device, "Train split")
    val_ds = preload_dataset_to_vram(val_ds, device, "Validation split")
    test_ds = preload_dataset_to_vram(test_ds, device, "Test split")
    train_loader = make_loader(train_ds, True)
    val_loader = make_loader(val_ds, False)
    test_loader = make_loader(test_ds, False)

    model = DCTUNetSteganography(CFG.DCT_COEFFS, CFG.BASE_CHANNELS, CFG.ALPHA).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LEARNING_RATE, weight_decay=CFG.WEIGHT_DECAY)
    attack_pipeline = AttackPipeline(CFG.ATTACK_PROBABILITY)

    if CFG.ENABLE_COMPILE and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("torch.compile enabled.")
        except Exception as exc:
            print(f"torch.compile unavailable/failed; using eager mode: {exc}")

    start_epoch = 1
    history = []
    best = float("-inf")
    if CFG.RESUME:
        ckpt = load_checkpoint(CFG.RESUME, model, optimizer, device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        if history:
            best = max(r[CFG.BEST_METRIC] for r in history)
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, CFG.EPOCHS + 1):
        train = run_epoch(model, train_loader, device, optimizer, attack_pipeline, True)
        val = run_epoch(model, val_loader, device, None, None, False)
        test = run_epoch(model, test_loader, device, None, None, False)

        row = {
            "epoch": epoch,
            "train_loss": train["loss"], "val_loss": val["loss"], "test_loss": test["loss"],
            "train_mse": train["mse"], "val_mse": val["mse"], "test_mse": test["mse"],
            "train_psnr": train["psnr"], "val_psnr": val["psnr"], "test_psnr": test["psnr"],
            "train_ssim": train["ssim"], "val_ssim": val["ssim"], "test_ssim": test["ssim"],
            "train_cover_stego_psnr": train["cover_stego_psnr"],
            "val_cover_stego_psnr": val["cover_stego_psnr"],
            "test_cover_stego_psnr": test["cover_stego_psnr"],
            "train_cover_stego_ssim": train["cover_stego_ssim"],
            "val_cover_stego_ssim": val["cover_stego_ssim"],
            "test_cover_stego_ssim": test["cover_stego_ssim"],
        }
        history.append(row)
        write_csv(history, CFG.METRICS_CSV)
        plot_metrics(history, CFG.PLOTS_DIR)

        save_checkpoint(
            Path(CFG.CHECKPOINT_DIR) / "last_model.pth",
            model, optimizer, epoch, history, config_dict()
        )
        if row["val_psnr"] > best:
            best = row["val_psnr"]
            save_checkpoint(
                Path(CFG.CHECKPOINT_DIR) / "best_model.pth",
                model, optimizer, epoch, history, config_dict()
            )

        if epoch % CFG.SAVE_SAMPLE_EVERY == 0 or epoch == 1:
            save_validation_sample(
                model, val_loader, device,
                Path(CFG.SAMPLES_DIR) / f"epoch_{epoch:03d}.png",
                attack_pipeline
            )

        print(
            f"Epoch {epoch:03d}/{CFG.EPOCHS} | "
            f"Train L {train['loss']:.5f} | Val L {val['loss']:.5f} | "
            f"Secret PSNR {val['psnr']:.2f} dB | Secret SSIM {val['ssim']:.4f} | "
            f"Cover-Stego PSNR {val['cover_stego_psnr']:.2f} dB"
        )


if __name__ == "__main__":
    main()
