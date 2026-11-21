"""Train FIIH. Every default (paths, model depth, epochs, early stopping, logging, ...) comes
from config.yaml; CLI flags override it.

    python train.py                                  # use config.yaml as-is
    python train.py --config runs/A1.yaml            # override with another YAML file
    python train.py --resume runs/exp/last.pt        # continue an interrupted run
    python train.py --init runs/clean/last.pt --attack mixed --out runs/mixed
"""
import argparse
import csv
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from config import config_from_args, get_config, require, resolve_device, seed_everything
from data import CropDataset, load_all
from distortions import sample_attack_strength, transmit
from metrics import fiih_loss, psnr, ssim
from model import build_model
from plots import plot_training
from viz import save_panel


@torch.no_grad()
def save_samples(model, val_x, device, attack, strength, jpeg_mode, path, n=None):
    """Write the 5-panel picture (cover | secret | stego | recovered | residual) for fixed val images."""
    cfg = get_config()
    n = cfg.training.validation.samples if n is None else n
    offset = cfg.data.pairing_offset
    model.eval()
    cover, secret = val_x[:n].to(device), val_x.roll(offset, 0)[:n].to(device)
    stego = model.make_stego(cover, model.hide(secret))
    att, mask = transmit(stego, attack, strength, jpeg_mode)
    rec = model.reveal(model.receive_residual(cover, att, mask))
    label = "Recovered" if attack in (None, "none") else f"Recovered ({attack} {strength})"
    save_panel(path, cover, secret, stego, rec, rec_label=label)
    model.train()


def sample_attack(mode):
    """Pick an attack + strength from the ranges in config.yaml."""
    cfg = get_config().attacks
    if mode == "mixed":
        mode = random.choice(list(cfg.mixed.types))
    return mode, sample_attack_strength(mode)


@torch.no_grad()
def validate(model, val_x, device, attack, strength, jpeg_mode, bs=None, lam=None, drop_last=None):
    cfg = get_config()
    v = cfg.training.validation
    bs = v.batch_size if bs is None else bs
    lam = tuple(cfg.training.loss_weights) if lam is None else lam
    drop_last = v.drop_last if drop_last is None else drop_last
    model.eval()
    offset = cfg.data.pairing_offset
    cover_all, secret_all = val_x, val_x.roll(offset, 0)
    ps, pr, ss, sr = [], [], [], []
    parts_sum, n_batches = [0.0] * 4, 0
    end = len(val_x) - bs + 1 if drop_last else len(val_x)
    for i in range(0, end, bs):
        cover, secret = cover_all[i:i + bs].to(device), secret_all[i:i + bs].to(device)
        stego = model.make_stego(cover, model.hide(secret))
        att, mask = transmit(stego, attack, strength, jpeg_mode)
        rec = model.reveal(model.receive_residual(cover, att, mask))
        ps.append(psnr(stego, cover)), pr.append(psnr(rec, secret))
        parts_sum = [s + p for s, p in zip(parts_sum, fiih_loss(cover, stego, secret, rec, lam)[1])]
        n_batches += 1
        ss.append(ssim(stego.clamp(0, 1), cover, False)), sr.append(ssim(rec.clamp(0, 1), secret, False))
    cat = lambda t: torch.cat(t).mean().item()
    model.train()
    return cat(ps), cat(ss), cat(pr), cat(sr), [s / max(1, n_batches) for s in parts_sum]


def main():
    ap = argparse.ArgumentParser(description="Train FIIH (defaults from config.yaml)")
    cfg = config_from_args(ap)
    p, t, m, r = cfg.paths, cfg.training, cfg.model, cfg.runtime
    v, ckpt, log_cfg = t.validation, t.checkpointing, t.logging
    mp = r.mixed_precision

    ap.add_argument("--train-dir", default=p.train_dir)
    ap.add_argument("--val-dir", default=p.val_dir)
    ap.add_argument("--out", default=p.output_dir)
    ap.add_argument("--attack", default=t.attack, choices=list(t.attack_choices))
    ap.add_argument("--init", default=p.init_checkpoint, help="checkpoint to start from (weights only)")
    ap.add_argument("--resume", default=p.resume_checkpoint, help="continue an interrupted run (full state)")
    ap.add_argument("--device", default=r.device, choices=list(r.device_choices))
    ap.add_argument("--epochs", type=int, default=t.epochs)
    ap.add_argument("--batch-size", type=int, default=t.batch_size,
                    help="images per batch; half covers, half secrets")
    ap.add_argument("--lr", type=float, default=t.optimizer.learning_rate)
    ap.add_argument("--lr-step", type=int, default=t.scheduler.step_size)
    ap.add_argument("--crop", type=int, default=cfg.data.crop_size,
                    help="crop size (must be a multiple of the JPEG block alignment)")
    ap.add_argument("--crops-per-image", type=int, default=cfg.data.crops_per_image)
    ap.add_argument("--blocks", type=int, default=m.blocks)
    ap.add_argument("--sign", default=m.sign, choices=list(m.sign_choices))
    ap.add_argument("--lambdas", type=float, nargs=4, default=list(t.loss_weights))
    ap.add_argument("--warmup-epochs", type=int, default=t.warmup.epochs)
    ap.add_argument("--jpeg-sim-epochs", type=int, default=v.jpeg_switch_epoch)
    ap.add_argument("--clip", type=float, default=t.gradient_clip, help="grad-norm clip (0 = off)")
    ap.add_argument("--max-loss", type=float, default=t.max_loss)
    ap.add_argument("--clamp", type=float, default=m.clamp,
                    help="bound of the log-scale in each invertible block")
    ap.add_argument("--workers", type=int, default=r.num_workers)
    ap.add_argument("--val-every", type=int, default=v.every_n_epochs)
    ap.add_argument("--patience", type=int, default=t.early_stopping.patience)
    ap.add_argument("--stego-cap", type=float, default=v.stego_psnr_cap)
    ap.add_argument("--seed", type=int, default=r.seed)
    ap.add_argument("--save-every", type=int, default=ckpt.save_every_epochs)
    ap.add_argument("--save-steps", type=int, default=ckpt.save_every_steps)
    # ---- endsem experiments ----
    ap.add_argument("--attn", default=m.attention, choices=list(m.attention_choices))
    ap.add_argument("--swin", action="store_true", default=m.swin)
    ap.add_argument("--enhance", action="store_true", default=m.enhance)
    ap.add_argument("--enhance-only", action="store_true", default=m.enhance_only)
    ap.add_argument("--bf16", action="store_true", default=mp.enabled)
    ap.add_argument("--sqrt-lr", action="store_true", default=t.sqrt_lr.enabled)
    ap.add_argument("--base-batch", type=int, default=t.sqrt_lr.base_batch_size)
    args = ap.parse_args()

    # Let the library modules see the same effective settings as this script.
    cfg.set("runtime.device", args.device)
    cfg.set("runtime.seed", args.seed)
    cfg.set("runtime.num_workers", args.workers)
    cfg.set("runtime.mixed_precision.enabled", args.bf16)
    cfg.set("model.blocks", args.blocks)
    cfg.set("model.clamp", args.clamp)
    cfg.set("model.sign", args.sign)
    cfg.set("model.attention", args.attn)
    cfg.set("model.swin", args.swin)
    cfg.set("model.enhance", args.enhance)
    cfg.set("model.enhance_only", args.enhance_only)

    require(cfg, args.train_dir, "--train-dir", ap)
    require(cfg, args.val_dir, "--val-dir", ap)
    if args.enhance_only and not args.enhance:
        ap.error("--enhance-only needs --enhance")
    if args.batch_size % 2:
        ap.error("--batch-size must be even (half covers, half secrets)")
    if args.sqrt_lr:
        old = args.lr
        args.lr = args.lr * math.sqrt(args.batch_size / args.base_batch)
        print(f"square-root rule: lr {old:.2e} x sqrt({args.batch_size}/{args.base_batch}) = {args.lr:.2e}")

    seed_everything(cfg)
    device = resolve_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    model = build_model(vars(args)).to(device)
    if args.bf16 and device != "cuda" and mp.cuda_only:
        print("note: mixed precision only takes effect on CUDA; running in fp32")
    if args.init:
        # strict=False: a variant (attention / Swin / enhancers) can start from the plain baseline.
        # Its new modules are gated or zero-initialised, so it starts out identical to the baseline.
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=device)["model"],
                                                    strict=False)
        if unexpected:
            raise RuntimeError(f"checkpoint has weights this model lacks (different --blocks?): {unexpected[:5]}")
        print(f"initialised from {args.init}" + (f" ({len(missing)} new tensors start fresh)" if missing else ""))
    n_all = sum(p.numel() for p in model.parameters())
    million = cfg.profiling.million
    print(f"params: {n_all / million:.2f}M  device: {device}  blocks {args.blocks}  attn {args.attn}  "
          f"swin {args.swin}  enhance {args.enhance}  bf16 {args.bf16}")

    if args.enhance_only:  # PRIS stage 2
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.enhancer_parameters():
            p.requires_grad_(True)
        print(f"training only the enhancers: {sum(p.numel() for p in model.enhancer_parameters()) / million:.3f}M params")

    opt_cfg, sched_cfg = t.optimizer, t.scheduler
    opt_kwargs = {"lr": args.lr}
    if opt_cfg.name in ("adam", "adamw"):
        opt_kwargs.update(betas=tuple(opt_cfg.betas), eps=opt_cfg.eps, weight_decay=opt_cfg.weight_decay)
    elif opt_cfg.name == "sgd":
        opt_kwargs.update(weight_decay=opt_cfg.weight_decay)
    opt = getattr(torch.optim, opt_cfg.class_name)([p for p in model.parameters() if p.requires_grad], **opt_kwargs)
    sched = getattr(torch.optim.lr_scheduler, sched_cfg.class_name)(opt, step_size=args.lr_step,
                                                                   gamma=sched_cfg.gamma)

    start_epoch, resume = 0, None
    if args.resume:
        resume = torch.load(args.resume, map_location=device)
        model.load_state_dict(resume["model"])
        start_epoch = resume["epoch"] + 1
        if "opt" in resume:
            opt.load_state_dict(resume["opt"])
            sched.load_state_dict(resume["sched"])
        else:  # weights-only checkpoint: restart optimizer, fast-forward the LR schedule
            sched.last_epoch = start_epoch
            for g in opt.param_groups:
                g["lr"] = args.lr * sched_cfg.gamma ** (start_epoch // args.lr_step)
            print("weights-only checkpoint: optimizer state restarted")
        print(f"resumed from {args.resume}: continuing at epoch {start_epoch} (of {args.epochs}), "
              f"lr {opt.param_groups[0]['lr']:.2e}")
    ds = CropDataset(args.train_dir, args.crop, args.crops_per_image, train=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers,
                    pin_memory=(device == "cuda" if r.pin_memory == "auto" else bool(r.pin_memory)))
    val_x = load_all(args.val_dir, args.crop)
    print(f"{len(ds.files)} train images x {args.crops_per_image} crops, {len(val_x)} val crops")

    val_attack = tuple(cfg.attacks.validation[args.attack])
    log_path = os.path.join(args.out, p.log_file)
    HEADER = list(log_cfg.columns)
    new_log = not (args.resume and os.path.exists(log_path))
    if not new_log:  # resuming: upgrade an older log.csv to the current columns, keeping its rows
        with open(log_path, newline="") as f:
            old = list(csv.DictReader(f))
        old = [row for row in old if row.get("epoch", "") != "" and int(row["epoch"]) < start_epoch]
        with open(log_path, "w", newline="") as f:
            w0 = csv.DictWriter(f, fieldnames=HEADER)
            w0.writeheader()
            w0.writerows([{k: row.get(k, "") for k in HEADER} for row in old])
    log = open(log_path, "w" if new_log else "a", newline="")
    wr = csv.writer(log)
    if new_log:
        wr.writerow(HEADER)
    lam0 = list(args.lambdas)
    hiding = lambda x: lam0[0] * x[0] + lam0[1] * x[1]      # cover vs stego, nominal weights
    revealing = lambda x: lam0[2] * x[2] + lam0[3] * x[3]   # secret vs recovered, nominal weights
    half = args.batch_size // 2
    uses_jpeg = args.attack in t.jpeg_attacks
    modes = cfg.attacks.jpeg.modes
    jpeg_mode = modes.simulated if args.jpeg_sim_epochs > 0 else modes.real
    best, bad = -1e9, 0
    if resume and "best" in resume:
        best, bad = resume["best"], resume["bad"]
        jpeg_mode = resume.get("jpeg_mode", jpeg_mode)

    names = p.filenames
    def save_ckpt(name, epoch):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "args": vars(args), "epoch": epoch, "best": best, "bad": bad,
                    "jpeg_mode": jpeg_mode}, os.path.join(args.out, name))

    warm = t.warmup
    es = t.early_stopping
    fmt_psnr, fmt_ssim = log_cfg.psnr_format, log_cfg.ssim_format
    for epoch in range(start_epoch, args.epochs):
        if uses_jpeg and jpeg_mode == modes.simulated and epoch >= args.jpeg_sim_epochs:
            jpeg_mode, best, bad = modes.real, -1e9, 0  # metric changes, so restart best/patience
            print("== switching from simulated to real JPEG", flush=True)
        t0, run, used, skipped = time.time(), 0.0, 0, 0
        psum = [0.0] * 4
        try:
            for step, imgs in enumerate(dl):
                imgs = imgs.to(device, non_blocking=True)
                cover, secret = imgs[:half], imgs[half:2 * half]
                stego = model.make_stego(cover, model.hide(secret))
                attack, strength = sample_attack(args.attack)
                att, mask = transmit(stego, attack, strength, jpeg_mode)
                rec = model.reveal(model.receive_residual(cover, att, mask))
                lam = lam0
                if args.warmup_epochs > 0:  # ramp the stego-quality weights up so the secret is learned first
                    k = warm.start_factor + warm.ramp_factor * min(
                        1.0, (epoch * len(dl) + step) / (args.warmup_epochs * len(dl)))
                    lam = (lam[0] * k, lam[1] * k, lam[2], lam[3])
                loss, parts = fiih_loss(cover, stego, secret, rec, lam)
                lv = loss.item()
                if not math.isfinite(lv) or lv > args.max_loss:  # unstable batch: skip it
                    skipped += 1
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
                run += lv
                used += 1
                psum = [s + q for s, q in zip(psum, parts)]
                if step % log_cfg.every_n_steps == 0:
                    print(f"ep {epoch} step {step}/{len(dl)} loss {lv:.4f} "
                          f"[mse_cs {parts[0]:.2e} ssim_cs {parts[1]:.4f} mse_sr {parts[2]:.2e} ssim_sr {parts[3]:.4f}] "
                          f"{attack} {strength}", flush=True)
                if args.save_steps and step > 0 and step % args.save_steps == 0:
                    save_ckpt(names.last_checkpoint, epoch - 1)  # mid-epoch save
        except KeyboardInterrupt:  # Ctrl+C: keep the progress made so far
            save_ckpt(names.last_checkpoint, epoch - 1)
            print(f"\n== interrupted in epoch {epoch}: saved {os.path.join(args.out, names.last_checkpoint)}\n"
                  f"   continue with:  --resume {os.path.join(args.out, names.last_checkpoint)}", flush=True)
            return
        sched.step()
        if skipped:
            print(f"   skipped {skipped} unstable batch(es) with loss > {args.max_loss:g} in epoch {epoch}", flush=True)
        tp = [s / max(1, used) for s in psum]  # mean raw loss parts over the epoch
        row = {k: "" for k in HEADER}
        row.update(epoch=epoch, loss=run / max(1, used), train_total=hiding(tp) + revealing(tp),
                   train_hiding=hiding(tp), train_revealing=revealing(tp))
        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            c = validate(model, val_x, device, "none", None, jpeg_mode, lam=lam0)
            a = validate(model, val_x, device, *val_attack, jpeg_mode, lam=lam0) if args.attack != "none" else c
            row.update(val_psnr_stego_clean=format(c[0], fmt_psnr), val_psnr_rec_clean=format(c[2], fmt_psnr),
                       val_psnr_stego_att=format(a[0], fmt_psnr), val_psnr_rec_att=format(a[2], fmt_psnr),
                       val_ssim_stego=format(a[1], fmt_ssim), val_ssim_rec=format(a[3], fmt_ssim),
                       val_total=hiding(a[4]) + revealing(a[4]),
                       val_hiding=hiding(a[4]), val_revealing=revealing(a[4]))
            print(f"== epoch {epoch} ({time.time() - t0:.0f}s) val clean: stego "
                  f"{format(c[0], fmt_psnr)} dB / secret {format(c[2], fmt_psnr)} dB"
                  f" | {val_attack}: stego {format(a[0], fmt_psnr)} dB / secret {format(a[2], fmt_psnr)} dB",
                  flush=True)
            sample_dir = os.path.join(args.out, p.sample_dir)
            os.makedirs(sample_dir, exist_ok=True)
            sample_name = names.train_sample.format(epoch=epoch + 1)
            save_samples(model, val_x, device, *val_attack, jpeg_mode, os.path.join(sample_dir, sample_name))
            # Model-selection score. The stego PSNR is capped: it is unbounded as the residual
            # shrinks to nothing (72 dB+), so an uncapped sum would pick a model that hides nothing.
            score = (min(a[0], args.stego_cap) + a[2]) if args.attack != "none" else (c[0] + c[2])
            if score > best:
                best, bad = score, 0
                save_ckpt(names.best_checkpoint, epoch)
            else:
                bad += 1
                print(f"   no improvement ({bad}/{args.patience})", flush=True)
        wr.writerow([row[k] for k in HEADER])
        log.flush()
        try:
            plot_training(log_path, os.path.join(args.out, p.plot_dir))
        except Exception as e:  # plotting must never stop training
            print("(could not draw the training plots:", e, ")")
        stop = False
        if es.enabled and args.patience > 0 and bad >= args.patience:
            if uses_jpeg and jpeg_mode == modes.simulated and es.switch_jpeg_to_real_on_plateau:
                jpeg_mode, best, bad = modes.real, -1e9, 0
                print("== plateau on simulated JPEG -> switching to real JPEG", flush=True)
            else:
                print(f"== early stopping at epoch {epoch}: no improvement for {args.patience} validations",
                      flush=True)
                stop = True
        save_ckpt(names.last_checkpoint, epoch)  # saved after the patience bookkeeping so --resume is exact
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_ckpt(names.periodic_checkpoint.format(epoch=epoch + 1), epoch)
        if stop:
            break


if __name__ == "__main__":
    main()
