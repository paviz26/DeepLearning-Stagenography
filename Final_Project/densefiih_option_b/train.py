import argparse, math, os, yaml, torch
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import ImageDataset, load_images_from_folder, resolve_patch_size, split_cover_secret
from models.network import DenseFIIHOptionB
from distortions import apply_distortions
from losses import compute_losses, psnr
from utils import set_seed, resolve_device, resolve_dtype, append_csv, save_image_tensor, plot_metrics, prune_checkpoints


def build_model(cfg):
    m = cfg["model"]
    return DenseFIIHOptionB(
        base=m["base_channels"], growth=m["growth_channels"],
        dense_layers=m["dense_layers"], coupling_blocks=m["coupling_blocks"],
        enhancement_channels=m["enhancement_channels"],
        use_pre_enhance=m["use_pre_enhance"],
        use_post_enhance=m["use_post_enhance"],
        image_channels=cfg["data"]["channels"]
    )


@torch.no_grad()
def validate(model, loader, device, distortion_cfg, weights, amp_dtype, use_amp):
    model.eval()
    sums = {"loss": 0.0, "cover_psnr": 0.0, "secret_psnr": 0.0}
    count = 0
    for batch in loader:
        cover_images, secret_images = split_cover_secret(batch)
        cover = cover_images.to(device, non_blocking=True)
        secret = secret_images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=use_amp and device.type == "cuda"):
            stego = model(cover, secret)["stego"]
            attacked = apply_distortions(stego, distortion_cfg)
            recovered = model.decode(attacked)
            loss, _ = compute_losses(cover, secret, stego, recovered, weights)
        sums["loss"] += loss.item()
        sums["cover_psnr"] += psnr(cover, stego)
        sums["secret_psnr"] += psnr(secret, recovered)
        count += 1
    return {k: v / max(count, 1) for k, v in sums.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, "r"))
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    if device.type == "cuda":
        print(f"[device] {device} - {torch.cuda.get_device_name(device)}")
    else:
        print(f"[device] {device} (CUDA unavailable; training on CPU)")
    precision = cfg["training"]["precision"]
    dtype = resolve_dtype(precision)
    if precision.lower() == "bfloat32":
        print("Note: bfloat32 is not a PyTorch dtype; using float32.")
    use_amp = bool(cfg["training"]["amp"] and dtype in (torch.float16, torch.bfloat16) and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and dtype == torch.float16)

    d = cfg["data"]
    # One folder per split. A batch is later split into cover/secret halves.
    train_images = load_images_from_folder(
        d.get("data_root", "."), d["train"]["folder"],
        max_side=d.get("max_side"), split_name="train",
        extensions=tuple(d["extensions"]))
    val_images = load_images_from_folder(
        d.get("data_root", "."), d["val"]["folder"],
        max_side=d.get("max_side"), split_name="validation",
        extensions=tuple(d["extensions"]))

    patch_size = resolve_patch_size(d)
    train_ds = ImageDataset(train_images, patch_size=patch_size, train=True)
    val_ds = ImageDataset(val_images, patch_size=patch_size, train=False)
    print(f"[data] train images: {len(train_ds)}  validation images: {len(val_ds)}")

    # Loader batches are twice the model batch size because each is split in half.
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"] * 2, shuffle=True,
        num_workers=d["num_workers"], pin_memory=d["pin_memory"], drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"] * 2, shuffle=False,
        num_workers=d["num_workers"], pin_memory=d["pin_memory"])

    model = build_model(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                      weight_decay=cfg["training"]["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    out = cfg["output"]
    for key in ("metrics_dir", "plots_dir", "samples_dir", "checkpoint_dir"):
        Path(out[key]).mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["checkpoint"]["directory"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = Path(out["metrics_dir"]) / "training.csv"
    start_epoch, best_metric = 1, -float("inf")
    latest = ckpt_dir / "latest.pt"

    if cfg["training"]["resume"] and not cfg["training"]["force_fresh"] and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_metric = state.get("best_metric", best_metric)
        if "rng_state" in state:
            import random, numpy as np
            random.setstate(state["rng_state"]["python"])
            np.random.set_state(state["rng_state"]["numpy"])
            torch.set_rng_state(state["rng_state"]["torch"])
            if torch.cuda.is_available() and state["rng_state"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(state["rng_state"]["cuda"])
        print(f"Resuming from epoch {start_epoch} using {latest}")

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['training']['epochs']}")
        for step, batch in enumerate(pbar, 1):
            cover_images, secret_images = split_cover_secret(batch)
            cover = cover_images.to(device, non_blocking=True)
            secret = secret_images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype,
                                enabled=use_amp):
                outputs = model(cover, secret)
                attacked = apply_distortions(outputs["stego"], cfg["distortion"])
                recovered = model.decode(attacked)
                loss, loss_parts = compute_losses(
                    cover, secret, outputs["stego"], recovered, cfg["loss"]
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                optimizer.step()
            running += loss.item()
            if step % cfg["training"]["log_every"] == 0:
                pbar.set_postfix(loss=f"{running/step:.4f}", secret=f"{loss_parts['secret_l1'].item():.4f}")

        scheduler.step()
        row = {"epoch": epoch, "train_loss": running / max(len(train_loader), 1),
               "lr": optimizer.param_groups[0]["lr"]}
        if epoch % cfg["training"]["validate_every"] == 0:
            val = validate(model, val_loader, device, cfg["distortion"], cfg["loss"], dtype, use_amp)
            row.update({f"val_{k}": v for k, v in val.items()})
            metric = val["secret_psnr"]
            if cfg["checkpoint"]["save_best"] and metric > best_metric:
                best_metric = metric
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "best_metric": best_metric, "config": cfg},
                           ckpt_dir / "best.pt")
        append_csv(metrics_file, row)
        plot_metrics(metrics_file, Path(out["plots_dir"]))

        if epoch % cfg["training"]["save_every"] == 0:
            import random, numpy as np
            state = {"epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                     "best_metric": best_metric, "config": cfg,
                     "rng_state": {
                         "python": random.getstate(),
                         "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                     }}
            torch.save(state, latest)
            torch.save(state, ckpt_dir / f"epoch_{epoch:05d}.pt")
            prune_checkpoints(ckpt_dir, cfg["checkpoint"]["keep_last"])
        if epoch % cfg["training"]["sample_every"] == 0:
            model.eval()
            b = next(iter(val_loader))
            cover_images, secret_images = split_cover_secret(b)
            with torch.no_grad():
                c = cover_images.to(device)
                s = secret_images.to(device)
                result = model(c, s)
                rec = model.decode(result["stego"])
            save_image_tensor(result["stego"][0], Path(out["samples_dir"]) / f"epoch_{epoch:05d}_stego.png")
            save_image_tensor(rec[0], Path(out["samples_dir"]) / f"epoch_{epoch:05d}_recovered.png")
        print(f"Epoch {epoch}: {row}")


if __name__ == "__main__":
    main()
