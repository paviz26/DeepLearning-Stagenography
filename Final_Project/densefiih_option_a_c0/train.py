import argparse, copy, random, yaml, torch, numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from data import DIV2KPairDataset
from models.network import FIIHDenseJIN
from distortions import apply_channel_attack
from losses import compute_losses, psnr
from utils import (seed_everything, device_from_config, dtype_from_config,
                   append_metrics, plot_csv, save_tensor_image,
                   save_sample_comparison, save_checkpoint, prune_checkpoints)


def build_model(cfg):
    m, e = cfg["model"], cfg["embedding"]
    return FIIHDenseJIN(
        blocks=m["coupling_blocks"], hidden_channels=m["hidden_channels"],
        growth_channels=m["growth_channels"], dense_layers=m["dense_layers"],
        clamp_factor=m["clamp_factor"], range_mode=e["range_mode"],
        max_embedding_ratio=e["max_embedding_ratio"],
        minimum_margin=e["minimum_margin"]
    )


def build_loader(split_dir, cfg, training):
    d = cfg["data"]
    ds = DIV2KPairDataset(
        split_dir, d["image_size"], tuple(d["extensions"]),
        training=training,
        random_crop=(d["random_crop_train"] if training else d["random_crop_eval"]),
        random_pair=(d["random_pair_train"] if training else False)
    )
    return DataLoader(ds, batch_size=cfg["training"]["batch_size"] if training
                      else cfg["evaluation"]["batch_size"],
                      shuffle=training, drop_last=training,
                      num_workers=d["num_workers"], pin_memory=d["pin_memory"],
                      persistent_workers=d["num_workers"] > 0)


def amp_context(device, enabled, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def validate(model, loader, device, cfg, amp_enabled, amp_dtype):
    model.eval()
    totals = {"loss":0.0, "cover_psnr":0.0, "secret_psnr":0.0}
    n = 0
    for batch in loader:
        cover = batch["cover"].to(device, non_blocking=True)
        secret = batch["secret"].to(device, non_blocking=True)
        with amp_context(device, amp_enabled, amp_dtype):
            stego, _ = model.encode(cover, secret)
            clean_recovered = model.decode(stego, cover)
            attacked, mask = apply_channel_attack(stego, cfg["distortion"])
            recovered = model.decode(attacked, cover, mask,
                                      cfg["distortion"]["dropout"]["field_size"])
            loss, _ = compute_losses(cover, secret, stego, recovered,
                                     clean_recovered, cfg["loss"])
        totals["loss"] += loss.item()
        totals["cover_psnr"] += psnr(cover, stego)
        totals["secret_psnr"] += psnr(secret, recovered)
        n += 1
    return {k:v/max(n,1) for k,v in totals.items()}


def get_monitor_value(metrics, monitor):
    if monitor not in metrics:
        raise KeyError(f"Patience monitor '{monitor}' not found in validation metrics: {list(metrics)}")
    return metrics[monitor]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    seed_everything(cfg["seed"])
    device = device_from_config(cfg["device"])
    dtype = dtype_from_config(cfg["training"]["precision"])
    amp_enabled = bool(cfg["training"]["amp"] and dtype in (torch.float16, torch.bfloat16)
                       and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and dtype == torch.float16)

    train_loader = build_loader(cfg["data"]["train_dir"], cfg, True)
    val_loader = build_loader(cfg["data"]["val_dir"], cfg, False)

    model = build_model(cfg).to(device)
    optimizer = Adam(model.parameters(), lr=cfg["training"]["learning_rate"],
                     weight_decay=cfg["training"]["weight_decay"])
    sched_cfg = cfg["training"]["scheduler"]
    if sched_cfg["type"].lower() == "multistep":
        scheduler = MultiStepLR(optimizer, milestones=sched_cfg["milestones"],
                                gamma=sched_cfg["gamma"])
    elif sched_cfg["type"].lower() == "none":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        raise ValueError(f"Unsupported scheduler type: {sched_cfg['type']}")

    ckpt_dir = Path(cfg["checkpoint"]["directory"])
    metrics_dir = Path(cfg["output"]["metrics_dir"])
    plots_dir = Path(cfg["output"]["plots_dir"])
    samples_dir = Path(cfg["output"]["samples_dir"])
    for p in (ckpt_dir, metrics_dir, plots_dir, samples_dir):
        p.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "training.csv"
    latest_path = ckpt_dir / "latest.pt"

    start_epoch = 1
    best_value = (-float("inf") if cfg["patience"]["mode"] == "max" else float("inf"))
    best_epoch = 0
    bad_epochs = 0

    if cfg["training"]["resume"] and not cfg["training"]["force_fresh"] and latest_path.exists():
        state = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_value = state.get("best_value", best_value)
        best_epoch = state.get("best_epoch", 0)
        bad_epochs = state.get("bad_epochs", 0)
        rng = state.get("rng_state")
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        print(f"Resuming at epoch {start_epoch}; best epoch={best_epoch}, patience counter={bad_epochs}")

    patience_cfg = cfg["patience"]
    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        model.train()
        running = 0.0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['training']['epochs']}")
        for step, batch in enumerate(bar, 1):
            cover = batch["cover"].to(device, non_blocking=True)
            secret = batch["secret"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with amp_context(device, amp_enabled, dtype):
                stego, _ = model.encode(cover, secret)
                clean_recovered = model.decode(stego, cover)
                attacked, mask = apply_channel_attack(stego, cfg["distortion"])
                recovered = model.decode(attacked, cover, mask,
                                          cfg["distortion"]["dropout"]["field_size"])
                loss, parts = compute_losses(cover, secret, stego, recovered,
                                             clean_recovered, cfg["loss"])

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
                bar.set_postfix(loss=f"{running/step:.5f}",
                                secret_mse=f"{parts['secret_mse'].item():.5f}")

        scheduler.step()
        row = {"epoch":epoch, "train_loss":running/max(len(train_loader),1),
               "lr":optimizer.param_groups[0]["lr"]}

        if epoch % cfg["training"]["validate_every"] == 0:
            val = validate(model, val_loader, device, cfg, amp_enabled, dtype)
            row.update({f"val_{k}":v for k,v in val.items()})
            monitor = patience_cfg["monitor"]
            current = get_monitor_value(row, monitor)
            improved = (current > best_value + patience_cfg["min_delta"]
                        if patience_cfg["mode"] == "max"
                        else current < best_value - patience_cfg["min_delta"])
            if improved:
                best_value, best_epoch, bad_epochs = current, epoch, 0
                if cfg["checkpoint"]["save_best"]:
                    save_checkpoint(ckpt_dir / "best.pt", {
                        "epoch":epoch, "model":model.state_dict(),
                        "best_value":best_value, "best_epoch":best_epoch,
                        "config":cfg
                    })
            else:
                bad_epochs += 1

        append_metrics(metrics_path, row)
        plot_csv(metrics_path, plots_dir)

        if epoch % cfg["training"]["save_every"] == 0:
            state = {
                "epoch":epoch, "model":model.state_dict(),
                "optimizer":optimizer.state_dict(),
                "scheduler":scheduler.state_dict(),
                "scaler":scaler.state_dict() if scaler.is_enabled() else {},
                "best_value":best_value, "best_epoch":best_epoch,
                "bad_epochs":bad_epochs, "config":cfg,
                "rng_state":{
                    "python":random.getstate(), "numpy":np.random.get_state(),
                    "torch":torch.get_rng_state(),
                    "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                }
            }
            save_checkpoint(latest_path, state)
            save_checkpoint(ckpt_dir / f"epoch_{epoch:05d}.pt", state)
            prune_checkpoints(ckpt_dir, cfg["checkpoint"]["keep_last"])

        model.eval()
        sample = next(iter(val_loader))
        c = sample["cover"].to(device)
        s = sample["secret"].to(device)
        with torch.no_grad():
            st, _ = model.encode(c, s)
            rec = model.decode(st, c)
        save_sample_comparison(
            c[0], s[0], st[0], rec[0],
            samples_dir / f"epoch_{epoch:05d}_comparison.png"
        )
        if epoch % cfg["training"]["sample_every"] == 0:
            save_tensor_image(c[0], samples_dir / f"epoch_{epoch:05d}_cover.png")
            save_tensor_image(s[0], samples_dir / f"epoch_{epoch:05d}_secret.png")
            save_tensor_image(st[0], samples_dir / f"epoch_{epoch:05d}_stego.png")
            save_tensor_image(rec[0].clamp(0,1), samples_dir / f"epoch_{epoch:05d}_recovered.png")

        print(f"Epoch {epoch}: {row}")
        if patience_cfg["enabled"] and bad_epochs >= patience_cfg["epochs"]:
            print(f"Early stopping at epoch {epoch}; best {monitor}={best_value:.6f} at epoch {best_epoch}.")
            if patience_cfg["restore_best_weights"] and (ckpt_dir / "best.pt").exists():
                best_state = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(best_state["model"])
                save_checkpoint(ckpt_dir / "early_stopped_best.pt", {
                    "epoch":best_epoch, "model":model.state_dict(), "config":cfg
                })
            break


if __name__ == "__main__":
    main()
