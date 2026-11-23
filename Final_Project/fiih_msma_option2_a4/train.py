"""Config-driven Option-2 FIIH-MSMA training with automatic resumable checkpoints."""
import csv, os, random, time, math
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data import CropDataset, load_all
from distortions import apply_channel_attack, apply_extended_attack
from metrics import fiih_loss, psnr, ssim
from model import FIIH
from viz import save_panel


def seed_everything(seed):
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def precision_policy(name, device):
    name = str(name).lower()
    if name == "bfloat32":
        print("NOTE: PyTorch has no distinct bfloat32 dtype; using IEEE float32.")
        name = "float32"
    if name == "tf32":
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        return None, False, "tf32"
    if name == "float32": return None, False, name
    if name == "float16":
        if device.type != "cuda":
            print("FP16 autocast requires CUDA here; falling back to float32.")
            return None, False, "float32"
        return torch.float16, True, name
    if name == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            print("This CUDA device does not support BF16; falling back to float32.")
            return None, False, "float32"
        return torch.bfloat16, False, name
    raise ValueError("precision must be float32, float16, bfloat16, tf32, or bfloat32")


def pick(v):
    if isinstance(v, list): return random.choice(v)
    return v


def attack_batch(stego, cfg, mode=None, jpeg_mode="sim"):
    if mode is None:
        choices = cfg["channel"]["train_attacks"]
        mode = random.choice(choices) if choices else "none"
    ch = cfg["channel"]
    ranges = {
        "gaussian": ch["gaussian_sigma_255"], "dropout": ch["dropout_ratio"],
        "jpeg": ch["jpeg_quality"], "resize": ch["resize_scale"], "crop": ch["crop_keep_ratio"],
        "blur": ch["blur_sigma"], "brightness": ch["brightness_delta"],
        "contrast": ch["contrast_factor"], "saturation": ch["saturation_factor"],
    }
    strength = pick(ranges.get(mode))
    received, mask = apply_extended_attack(stego, mode, strength, jpeg_mode)
    return received, mask, mode, strength


def forward_batch(model, cover, secret, cfg, precision_dtype, device, mode=None, jpeg_mode="sim"):
    amp = precision_dtype is not None
    with torch.autocast(device_type=device.type, dtype=precision_dtype, enabled=amp):
        residual = model.hide(secret)
        stego = model.make_stego(cover, residual)
        if "distortion" in cfg and mode in (None, "mixed"):
            received, mask = apply_channel_attack(
                stego, cfg["distortion"], real_jpeg=(jpeg_mode == "real"))
            used_attack, strength = "distortion", "configured"
            field_size = cfg["distortion"].get("dropout", {}).get("field_size")
        else:
            received, mask, used_attack, strength = attack_batch(stego, cfg, mode, jpeg_mode)
            field_size = None
        rx = model.receive_residual(cover, received, mask, cfg["channel"]["fill_iters"],
                                    field_size=field_size)
        recovered = model.reveal(rx)
    return stego.float(), recovered.float(), used_attack, strength


@torch.no_grad()
def evaluate(model, images, cfg, device, precision_dtype, attack="none", jpeg_mode="sim"):
    model.eval()
    bs = cfg["training"]["batch_size"] // 2
    metrics = {k: [] for k in ("stego_psnr", "stego_ssim", "secret_psnr", "secret_ssim")}
    if len(images) < 2:
        raise RuntimeError("Validation/test set must contain at least two images for distinct cover/secret pairs.")
    # A one-position cyclic shift is a deterministic derangement: every cover has
    # a different secret, including the first and last samples. Keep this pairing
    # fixed across validation calls so metric changes are comparable.
    secret_indices = torch.roll(torch.arange(len(images)), shifts=1, dims=0)
    for start in range(0, len(images), bs):
        stop = min(start + bs, len(images))
        cover = images[start:stop].to(device)
        secret = images[secret_indices[start:stop]].to(device)
        stego, rec, _, _ = forward_batch(model, cover, secret, cfg, precision_dtype, device, attack, jpeg_mode)
        metrics["stego_psnr"].append(psnr(stego, cover))
        metrics["stego_ssim"].append(ssim(stego.clamp(0, 1), cover, reduce=False))
        metrics["secret_psnr"].append(psnr(rec, secret))
        metrics["secret_ssim"].append(ssim(rec.clamp(0, 1), secret, reduce=False))
    model.train()
    if not metrics["secret_psnr"]:
        raise RuntimeError("Validation/test set is too small for one validation batch.")
    return {k: torch.cat(v).mean().item() for k, v in metrics.items()}


def plot_metrics(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(csv_path, newline="")))
    if not rows: return
    epochs = [int(r["epoch"]) for r in rows]
    for key, title, filename in [
        ("train_loss", "Training loss", "loss.png"),
        ("val_secret_psnr_attacked", "Validation secret PSNR", "secret_psnr.png"),
        ("val_stego_psnr_attacked", "Validation stego PSNR", "stego_psnr.png"),
        ("val_secret_ssim_attacked", "Validation secret SSIM", "secret_ssim.png")]:
        vals = [float(r[key]) if r[key] else float("nan") for r in rows]
        plt.figure();
        plt.plot(epochs, vals);
        plt.xlabel("Epoch");
        plt.ylabel(key);
        plt.title(title)
        plt.grid(True, alpha=.3);
        plt.tight_layout();
        plt.savefig(Path(out_dir) / filename, dpi=150);
        plt.close()


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best, bad, cfg, precision):
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict(), "epoch": epoch, "best_metric": best,
        "bad_validations": bad, "config": cfg, "precision": precision,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = str(path) + ".tmp";
    torch.save(state, tmp);
    os.replace(tmp, path)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--resume", choices=["auto", "yes", "no"], default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seed_everything(cfg["seed"])
    device_name = cfg.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else "cpu" if device_name == "auto" else device_name)
    precision_dtype, use_scaler, precision = precision_policy(cfg["precision"], device)
    root = Path(cfg["results_dir"])
    dirs = {name: root / name for name in ("checkpoints", "metrics", "plots", "samples")}
    for p in dirs.values(): p.mkdir(parents=True, exist_ok=True)

    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["training"]
    if tcfg["batch_size"] < 2 or tcfg["batch_size"] % 2:
        raise ValueError("training.batch_size must be an even integer >= 2")
    model = FIIH(
        n_blocks=mcfg["blocks"], clamp=mcfg["clamp"], sign=mcfg["sign"],
        msma=mcfg["msma"]["enabled"], msma_reduction=mcfg["msma"]["reduction"],
        shuffle_groups=mcfg["msma"]["shuffle_groups"],
        spatial_kernels=tuple(mcfg["msma"]["spatial_kernels"]),
        receiver_enhancement=mcfg["receiver_enhancement"]["enabled"],
        enhancer_width=mcfg["receiver_enhancement"]["width"],
        enhancer_depth=mcfg["receiver_enhancement"]["depth"]).to(device)
    opt_name = str(tcfg.get("optimizer", "adam")).lower()
    opt_args = dict(lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    if opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), **opt_args)
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), **opt_args)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), momentum=float(tcfg.get("momentum", 0.9)), **opt_args)
    else:
        raise ValueError("training.optimizer must be adam, adamw, or sgd")
    scfg = tcfg["scheduler"]
    if scfg["type"] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, scfg["step_size"], scfg["gamma"])
    elif scfg["type"] == "none":
        scheduler = None
    else:
        raise ValueError("training.scheduler.type must be step or none")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    latest = dirs["checkpoints"] / "latest.pt"
    resume_mode = args.resume or ("auto" if tcfg.get("resume", "auto") == "auto" else "no")
    start_epoch, best, bad = 0, -float("inf"), 0
    if resume_mode in ("auto", "yes") and latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler and ck.get("scheduler"): scheduler.load_state_dict(ck["scheduler"])
        if ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad = ck["epoch"] + 1, ck["best_metric"], ck["bad_validations"]
        random.setstate(ck["python_rng"]);
        np.random.set_state(ck["numpy_rng"]);
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in ck["cuda_rng"]])
        print(f"Resumed automatically from {latest} at epoch {start_epoch}.")
    elif resume_mode == "yes":
        raise FileNotFoundError(f"--resume yes requested but {latest} does not exist")

    train_ds = CropDataset(dcfg["train_dir"], dcfg["crop_size"], dcfg["crops_per_image"], train=True)
    train_dl = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                          num_workers=dcfg["workers"], pin_memory=bool(dcfg["pin_memory"] and device.type == "cuda"))
    val_x = load_all(dcfg["val_dir"], dcfg["crop_size"])
    metrics_file = dirs["metrics"] / "metrics.csv"
    columns = ["epoch", "train_loss", "val_stego_psnr_clean", "val_secret_psnr_clean",
               "val_stego_psnr_attacked", "val_stego_ssim_attacked", "val_secret_psnr_attacked",
               "val_secret_ssim_attacked", "lr"]
    existing = []
    if metrics_file.exists() and start_epoch:
        existing = [r for r in csv.DictReader(open(metrics_file)) if int(r["epoch"]) < start_epoch]
    with open(metrics_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns);
        writer.writeheader();
        writer.writerows(existing)

    print(f"Device={device}, precision={precision}, params={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(start_epoch, tcfg["epochs"]):
        model.train();
        losses = [];
        residual_rms_values = []
        clipping_fraction_values = []
        t0 = time.time()
        try:
            for imgs in train_dl:
                imgs = imgs.to(device, non_blocking=True)
                half = imgs.shape[0] // 2
                cover, secret = imgs[:half], imgs[half:2 * half]
                stego, rec, used_attack, strength = forward_batch(model, cover, secret, cfg, precision_dtype, device)
                # Recover the exact embedding residual from the returned stego;
                # do not run the invertible hiding network a second time.
                residual = model.residual(cover, stego)
                residual_rms_values.append(residual.detach().float().square().mean().sqrt().item())
                clipping_fraction_values.append(
                    ((stego.detach() < 0) | (stego.detach() > 1)).float().mean().item())
                loss, _ = fiih_loss(cover, stego, secret, rec, tuple(tcfg["loss_weights"]))
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True);
                    continue
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if use_scaler: scaler.unscale_(optimizer)
                if tcfg["gradient_clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["gradient_clip"])
                scaler.step(optimizer);
                scaler.update()
                losses.append(loss.detach().float().item())
        except KeyboardInterrupt:
            # Save the current weights/optimizer state. Resume restarts this epoch's data
            # iterator, but retains every optimizer update completed before interruption.
            save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch - 1, best, bad, cfg, precision)
            print(f"Interrupted in epoch {epoch + 1}; saved resumable state to {latest}.")
            return
        if scheduler: scheduler.step()
        train_loss = float(np.mean(losses)) if losses else float("nan")
        residual_rms = float(np.mean(residual_rms_values)) if residual_rms_values else float("nan")
        clipping_fraction = float(np.mean(clipping_fraction_values)) if clipping_fraction_values else float("nan")
        clean = evaluate(model, val_x, cfg, device, precision_dtype, "none", cfg["channel"]["jpeg_mode"])
        val_attack = cfg["channel"]["validation_attack"]
        if val_attack == "mixed":
            attacked = evaluate(model, val_x, cfg, device, precision_dtype, "mixed", cfg["channel"]["jpeg_mode"])
        else:
            attacked = evaluate(model, val_x, cfg, device, precision_dtype, val_attack, cfg["channel"]["jpeg_mode"])
        row = {"epoch": epoch, "train_loss": train_loss,
               "val_stego_psnr_clean": clean["stego_psnr"], "val_secret_psnr_clean": clean["secret_psnr"],
               "val_stego_psnr_attacked": attacked["stego_psnr"], "val_stego_ssim_attacked": attacked["stego_ssim"],
               "val_secret_psnr_attacked": attacked["secret_psnr"], "val_secret_ssim_attacked": attacked["secret_ssim"],
               "lr": optimizer.param_groups[0]["lr"]}
        with open(metrics_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns);
            writer.writerow(row)
        plot_metrics(metrics_file, dirs["plots"])
        print(f"Epoch {epoch + 1}/{tcfg['epochs']} loss={train_loss:.5f} "
              f"val secret PSNR={attacked['secret_psnr']:.2f} dB ({val_attack}) "
              f"residual RMS={residual_rms:.5f} stego clipping={clipping_fraction:.2%} "
              f"elapsed={time.time() - t0:.1f}s", flush=True)

        monitor = tcfg["monitor"]
        score = float(row[monitor])
        if score > best + tcfg["min_delta"]:
            best, bad = score, 0
            save_checkpoint(dirs["checkpoints"] / "best.pt", model, optimizer, scheduler, scaler, epoch, best, bad, cfg,
                            precision)
        else:
            bad += 1
        save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch, best, bad, cfg, precision)
        if tcfg["checkpoint_every"] > 0 and (epoch + 1) % tcfg["checkpoint_every"] == 0:
            save_checkpoint(dirs["checkpoints"] / f"epoch_{epoch + 1:04d}.pt", model, optimizer, scheduler, scaler,
                            epoch, best, bad, cfg, precision)
        if tcfg["save_samples_every"] > 0 and (epoch + 1) % tcfg["save_samples_every"] == 0:
            model.eval()
            n = min(4, len(val_x));
            cover = val_x[:n].to(device);
            sample_indices = torch.roll(torch.arange(len(val_x)), shifts=1, dims=0)[:n]
            secret = val_x[sample_indices].to(device)
            with torch.no_grad():
                stego, rec, _, _ = forward_batch(model, cover, secret, cfg, precision_dtype, device, val_attack,
                                                 cfg["channel"]["jpeg_mode"])
            sample_dir = dirs["samples"] / f"epoch_{epoch + 1:04d}";
            sample_dir.mkdir(exist_ok=True)
            save_panel(str(sample_dir / "panel.png"), cover, secret, stego, rec, rec_label=f"Recovered ({val_attack})")
        if tcfg["patience"] > 0 and bad >= tcfg["patience"]:
            print(f"Early stopping: no improvement for {bad} validation(s).");
            break

    if dcfg.get("test_dir"):
        test_x = load_all(dcfg["test_dir"], dcfg["crop_size"])
        best_path = dirs["checkpoints"] / "best.pt"
        if best_path.exists():
            best_ck = torch.load(best_path, map_location=device, weights_only=False);
            model.load_state_dict(best_ck["model"])
        test_clean = evaluate(model, test_x, cfg, device, precision_dtype, "none", cfg["channel"]["jpeg_mode"])
        test_mode = cfg["channel"]["validation_attack"]
        test_attack = evaluate(model, test_x, cfg, device, precision_dtype, test_mode, cfg["channel"]["jpeg_mode"])
        with open(dirs["metrics"] / "test_metrics.txt", "w") as f:
            f.write("CLEAN\\n" + str(test_clean) + "\\nATTACKED\\n" + str(test_attack) + "\\n")
        print("Final test metrics:", test_clean, test_attack)


if __name__ == "__main__":
    main()
