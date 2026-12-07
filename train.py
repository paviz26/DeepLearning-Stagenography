"""Train FIIH.

Continue an interrupted run (restores weights, optimizer, LR schedule, best score, patience):
    python train.py <same arguments as before> --resume runs/clean/last.pt
(--init only loads the weights, to start a NEW stage such as fine-tuning with noise.)

Clean model (paper Table I):
    python train.py --train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --attack none --out runs/clean
Robust models (paper Tables II-IV), fine-tuned from the clean model:
    python train.py ... --attack gaussian --init runs/clean/last.pt --out runs/gauss
    python train.py ... --attack dropout  --init runs/clean/last.pt --out runs/drop
    python train.py ... --attack jpeg     --init runs/clean/last.pt --out runs/jpeg
    python train.py ... --attack mixed    --init runs/clean/last.pt --out runs/mixed

Paper settings: 224x224 crops (default here: 128x128, use --crop 224 to match), batch 8 images (4 covers + 4 secrets), Adam lr 1e-4 halved every
30 epochs, 130 epochs, 16 invertible blocks, loss weights 50/50/1/1. For JPEG the paper first
trains with simulated JPEG, then with real JPEG (--jpeg-sim-epochs controls the switch).
"""
import argparse
import csv
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from data import CropDataset, load_all
from distortions import GAUSS_SIGMAS, JPEG_QFS, quantize_uint8, transmit
from metrics import fiih_loss, psnr, ssim
from model import build_model
from plots import plot_training
from viz import save_panel


@torch.no_grad()
def save_samples(model, val_x, device, attack, strength, jpeg_mode, path, n=4, quant8=False):
    """Write the 5-panel picture (cover | secret | stego | recovered | residual) for fixed val images."""
    model.eval()
    cover, secret = val_x[:n].to(device), val_x.roll(1, 0)[:n].to(device)
    stego = model.make_stego(cover, model.hide(secret))
    if quant8:
        stego = quantize_uint8(stego)
    att, mask = transmit(stego, attack, strength, jpeg_mode)
    rec = model.reveal(model.receive_residual(cover, att, mask))
    label = "Recovered" if attack in (None, "none") else f"Recovered ({attack} {strength})"
    save_panel(path, cover, secret, stego, rec, rec_label=label)
    model.train()


def sample_attack(mode):
    if mode == "mixed":
        mode = random.choice(["gaussian", "dropout", "jpeg"])
    if mode == "gaussian":
        return mode, random.choice(GAUSS_SIGMAS)
    if mode == "dropout":
        return mode, random.uniform(0.1, 0.9)
    if mode == "jpeg":
        return mode, random.choice(JPEG_QFS)
    return "none", None


@torch.no_grad()
def validate(model, val_x, device, attack, strength, jpeg_mode, bs=8, lam=(50.0, 50.0, 1.0, 1.0), quant8=False):
    model.eval()
    cover_all, secret_all = val_x, val_x.roll(1, 0)
    ps, pr, ss, sr = [], [], [], []
    parts_sum, n_batches = [0.0] * 4, 0
    for i in range(0, len(val_x) - bs + 1, bs):
        cover, secret = cover_all[i:i + bs].to(device), secret_all[i:i + bs].to(device)
        stego = model.make_stego(cover, model.hide(secret))
        if quant8:  # the receiver gets the stego as it would be saved: 8-bit
            stego = quantize_uint8(stego)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--attack", default="none", choices=["none", "gaussian", "dropout", "jpeg", "mixed"])
    ap.add_argument("--init", default="", help="checkpoint to start from (e.g. the clean model)")
    ap.add_argument("--epochs", type=int, default=130)
    ap.add_argument("--batch-size", type=int, default=8, help="images per batch; half covers, half secrets")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-step", type=int, default=30)
    ap.add_argument("--crop", type=int, default=128, help="crop size (paper uses 224; must be a multiple of 16)")
    ap.add_argument("--crops-per-image", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--sign", default="minus", choices=["minus", "plus"])
    ap.add_argument("--lambdas", type=float, nargs=4, default=[50, 50, 1, 1])
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="ramp the two stego-quality loss weights from 2%% to 100%% over this many epochs, "
                         "so the network learns to recover the secret before it learns to hide it well "
                         "(helps against collapse to an empty residual)")
    ap.add_argument("--jpeg-sim-epochs", type=int, default=80)
    ap.add_argument("--clip", type=float, default=10.0, help="grad-norm clip (0 = off)")
    ap.add_argument("--max-loss", type=float, default=1000.0,
                    help="skip any batch whose loss is above this (or NaN): guards against exploding batches")
    ap.add_argument("--clamp", type=float, default=2.0,
                    help="bound of the log-scale in each invertible block (e^+-clamp per block). Smaller = more "
                         "stable under noise but less expressive; try 1.0 if the loss spikes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1, help="validate every N epochs")
    ap.add_argument("--patience", type=int, default=8,
                    help="early stopping: stop after this many validations without improvement (0 = off)")
    ap.add_argument("--stego-cap", type=float, default=40.0,
                    help="stego PSNR above this counts as this when choosing best.pt (robust stages)")
    ap.add_argument("--resume", default="", help="continue an interrupted run from a checkpoint "
                    "(restores weights, optimizer, LR schedule, best score, patience counter)")
    ap.add_argument("--save-every", type=int, default=10,
                    help="also keep a checkpoint ckpt_epochNNN.pt every N epochs (0 = off)")
    ap.add_argument("--save-steps", type=int, default=500,
                    help="also save last.pt every N training steps inside an epoch (0 = only at epoch end)")
    ap.add_argument("--seed", type=int, default=0)
    # ---- endsem experiments ----
    ap.add_argument("--attn", default="none", choices=["none", "cbam", "triplet"],
                    help="A1 = cbam, A10 = triplet: attention inside the coupling subnets")
    ap.add_argument("--swin", action="store_true", help="B1: Swin transformer pair inside the coupling subnets")
    ap.add_argument("--enhance", action="store_true", help="D1: PRIS pre-/post-enhancement on the receiver side")
    ap.add_argument("--enhance-only", action="store_true",
                    help="PRIS stage 2: freeze the invertible network, train only the enhancers (needs --enhance)")
    ap.add_argument("--bf16", action="store_true",
                    help="run the subnets in bfloat16 (coupling maths stays fp32); CUDA only")
    ap.add_argument("--sqrt-lr", action="store_true",
                    help="scale --lr by sqrt(batch_size / base_batch) (square-root rule)")
    ap.add_argument("--base-batch", type=int, default=8, help="batch size that --lr was tuned for")
    ap.add_argument("--quant8", action="store_true",
                    help="quantization-aware training: round the stego to 8-bit (straight-through) before the "
                         "channel, in training and validation, as saving it as a PNG would")
    args = ap.parse_args()
    if args.enhance_only and not args.enhance:
        ap.error("--enhance-only needs --enhance")
    if args.sqrt_lr:
        old = args.lr
        args.lr = args.lr * math.sqrt(args.batch_size / args.base_batch)
        print(f"square-root rule: lr {old:.2e} x sqrt({args.batch_size}/{args.base_batch}) = {args.lr:.2e}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    model = build_model(vars(args)).to(device)
    if args.bf16 and device != "cuda":
        print("note: --bf16 only takes effect on CUDA; running in fp32")
    if args.init:
        # strict=False: a variant (attention / Swin / enhancers) can start from the plain baseline.
        # Its new modules are gated or zero-initialised, so it starts out identical to the baseline.
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=device)["model"],
                                                    strict=False)
        if unexpected:
            raise RuntimeError(f"checkpoint has weights this model lacks (different --blocks?): {unexpected[:5]}")
        print(f"initialised from {args.init}" + (f" ({len(missing)} new tensors start fresh)" if missing else ""))
    n_all = sum(p.numel() for p in model.parameters())
    print(f"params: {n_all / 1e6:.2f}M  device: {device}  blocks {args.blocks}  attn {args.attn}  "
          f"swin {args.swin}  enhance {args.enhance}  bf16 {args.bf16}")

    if args.enhance_only:  # PRIS stage 2
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.enhancer_parameters():
            p.requires_grad_(True)
        print(f"training only the enhancers: {sum(p.numel() for p in model.enhancer_parameters()) / 1e6:.3f}M params")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_step, 0.5)

    start_epoch, resume = 0, None
    if args.resume:
        resume = torch.load(args.resume, map_location=device)
        model.load_state_dict(resume["model"])
        start_epoch = resume["epoch"] + 1
        if "opt" in resume:
            opt.load_state_dict(resume["opt"])
            sched.load_state_dict(resume["sched"])
        else:  # weights-only checkpoint: restart Adam, fast-forward the LR schedule
            sched.last_epoch = start_epoch
            for g in opt.param_groups:
                g["lr"] = args.lr * 0.5 ** (start_epoch // args.lr_step)
            print("weights-only checkpoint: optimizer state restarted")
        print(f"resumed from {args.resume}: continuing at epoch {start_epoch} (of {args.epochs}), "
              f"lr {opt.param_groups[0]['lr']:.2e}")
    ds = CropDataset(args.train_dir, args.crop, args.crops_per_image, train=True)
    # Own generator for the data order and crops: building the add-on modules (attention, Swin,
    # enhancers) uses up random numbers, so without this every variant would see different batches.
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    torch.manual_seed(args.seed)  # same noise / dropout masks for every variant, too
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=device == "cuda", generator=gen)
    val_x = load_all(args.val_dir, args.crop)
    print(f"{len(ds.files)} train images x {args.crops_per_image} crops, {len(val_x)} val crops")

    val_attack = {"none": ("none", None), "gaussian": ("gaussian", 20), "dropout": ("dropout", 0.5),
                  "jpeg": ("jpeg", 40), "mixed": ("jpeg", 40)}[args.attack]
    log_path = os.path.join(args.out, "log.csv")
    HEADER = ["epoch", "loss", "val_psnr_stego_clean", "val_psnr_rec_clean", "val_psnr_stego_att",
              "val_psnr_rec_att", "val_ssim_stego", "val_ssim_rec", "train_total", "val_total",
              "train_hiding", "train_revealing", "val_hiding", "val_revealing"]
    new_log = not (args.resume and os.path.exists(log_path))
    if not new_log:  # resuming: upgrade an older log.csv to the current columns, keeping its rows
        with open(log_path, newline="") as f:
            old = list(csv.DictReader(f))
        # drop epochs that this run will redo (resuming from an older checkpoint would otherwise
        # append them a second time and the plots would jump back)
        old = [r for r in old if r.get("epoch", "") != "" and int(r["epoch"]) < start_epoch]
        with open(log_path, "w", newline="") as f:
            w0 = csv.DictWriter(f, fieldnames=HEADER)
            w0.writeheader()
            w0.writerows([{k: r.get(k, "") for k in HEADER} for r in old])
    log = open(log_path, "w" if new_log else "a", newline="")
    wr = csv.writer(log)
    if new_log:
        wr.writerow(HEADER)
    lam0 = args.lambdas
    hiding = lambda p: lam0[0] * p[0] + lam0[1] * p[1]      # cover vs stego, nominal weights
    revealing = lambda p: lam0[2] * p[2] + lam0[3] * p[3]   # secret vs recovered, nominal weights
    half = args.batch_size // 2
    uses_jpeg = args.attack in ("jpeg", "mixed")
    jpeg_mode = "sim" if args.jpeg_sim_epochs > 0 else "real"
    best, bad = -1e9, 0
    if resume and "best" in resume:
        best, bad = resume["best"], resume["bad"]
        jpeg_mode = resume.get("jpeg_mode", jpeg_mode)

    def save_ckpt(name, epoch):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "args": vars(args), "epoch": epoch, "best": best, "bad": bad,
                    "jpeg_mode": jpeg_mode}, os.path.join(args.out, name))

    for epoch in range(start_epoch, args.epochs):
        if uses_jpeg and jpeg_mode == "sim" and epoch >= args.jpeg_sim_epochs:
            jpeg_mode, best, bad = "real", -1e9, 0  # metric changes, so restart best/patience
            print("== switching from simulated to real JPEG", flush=True)
        t0, run, used, skipped = time.time(), 0.0, 0, 0
        psum = [0.0] * 4
        try:
            for step, imgs in enumerate(dl):
                imgs = imgs.to(device, non_blocking=True)
                cover, secret = imgs[:half], imgs[half:2 * half]
                stego = model.make_stego(cover, model.hide(secret))
                if args.quant8:  # quantization-aware training: the stego is saved as 8-bit before sending
                    stego = quantize_uint8(stego)
                attack, strength = sample_attack(args.attack)
                att, mask = transmit(stego, attack, strength, jpeg_mode)
                rec = model.reveal(model.receive_residual(cover, att, mask))
                lam = args.lambdas
                if args.warmup_epochs > 0:  # ramp the stego-quality weights up so the secret is learned first
                    k = 0.02 + 0.98 * min(1.0, (epoch * len(dl) + step) / (args.warmup_epochs * len(dl)))
                    lam = (lam[0] * k, lam[1] * k, lam[2], lam[3])
                loss, parts = fiih_loss(cover, stego, secret, rec, lam)
                lv = loss.item()
                if not math.isfinite(lv) or lv > args.max_loss:  # unstable batch: skip it, don't poison the weights
                    skipped += 1
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
                run += lv
                used += 1
                psum = [s + p for s, p in zip(psum, parts)]
                if step % 50 == 0:
                    print(f"ep {epoch} step {step}/{len(dl)} loss {loss.item():.4f} "
                          f"[mse_cs {parts[0]:.2e} ssim_cs {parts[1]:.4f} mse_sr {parts[2]:.2e} ssim_sr {parts[3]:.4f}] "
                          f"{attack} {strength}", flush=True)
                if args.save_steps and step > 0 and step % args.save_steps == 0:
                    save_ckpt("last.pt", epoch - 1)  # mid-epoch: --resume redoes this epoch with these weights
        except KeyboardInterrupt:  # Ctrl+C: keep the progress made so far
            save_ckpt("last.pt", epoch - 1)
            print(f"\n== interrupted in epoch {epoch}: saved {os.path.join(args.out, 'last.pt')}\n"
                  f"   continue with:  --resume {os.path.join(args.out, 'last.pt')}", flush=True)
            return
        sched.step()
        if skipped:
            print(f"   skipped {skipped} unstable batch(es) with loss > {args.max_loss:g} in epoch {epoch}", flush=True)
        tp = [s / max(1, used) for s in psum]  # mean raw loss parts over the epoch
        row = {k: "" for k in HEADER}
        row.update(epoch=epoch, loss=run / max(1, used), train_total=hiding(tp) + revealing(tp),
                   train_hiding=hiding(tp), train_revealing=revealing(tp))
        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            c = validate(model, val_x, device, "none", None, jpeg_mode, lam=lam0, quant8=args.quant8)
            a = validate(model, val_x, device, *val_attack, jpeg_mode, lam=lam0, quant8=args.quant8) if args.attack != "none" else c
            row.update(val_psnr_stego_clean=f"{c[0]:.2f}", val_psnr_rec_clean=f"{c[2]:.2f}",
                       val_psnr_stego_att=f"{a[0]:.2f}", val_psnr_rec_att=f"{a[2]:.2f}",
                       val_ssim_stego=f"{a[1]:.4f}", val_ssim_rec=f"{a[3]:.4f}",
                       val_total=hiding(a[4]) + revealing(a[4]),
                       val_hiding=hiding(a[4]), val_revealing=revealing(a[4]))
            print(f"== epoch {epoch} ({time.time() - t0:.0f}s) val clean: stego {c[0]:.2f} dB / secret {c[2]:.2f} dB"
                  f" | {val_attack}: stego {a[0]:.2f} dB / secret {a[2]:.2f} dB", flush=True)
            os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
            save_samples(model, val_x, device, *val_attack, jpeg_mode,
                         os.path.join(args.out, "samples", f"epoch{epoch + 1:03d}.png"), quant8=args.quant8)
            # Model-selection score. The stego PSNR is capped: it is unbounded as the residual
            # shrinks to nothing (72 dB+), so an uncapped sum would pick a model that hides nothing.
            score = (min(a[0], args.stego_cap) + a[2]) if args.attack != "none" else (c[0] + c[2])
            if score > best:
                best, bad = score, 0
                save_ckpt("best.pt", epoch)
            else:
                bad += 1
                print(f"   no improvement ({bad}/{args.patience})", flush=True)
        wr.writerow([row[k] for k in HEADER])
        log.flush()
        try:
            plot_training(log_path, os.path.join(args.out, "plots"))
        except Exception as e:  # plotting must never stop training
            print("(could not draw the training plots:", e, ")")
        stop = False
        if args.patience > 0 and bad >= args.patience:
            if uses_jpeg and jpeg_mode == "sim":  # converged on simulated JPEG: move on to real JPEG
                jpeg_mode, best, bad = "real", -1e9, 0
                print("== plateau on simulated JPEG -> switching to real JPEG", flush=True)
            else:
                print(f"== early stopping at epoch {epoch}: no improvement for {args.patience} validations",
                      flush=True)
                stop = True
        save_ckpt("last.pt", epoch)  # saved after the patience bookkeeping so --resume is exact
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_ckpt(f"ckpt_epoch{epoch + 1:03d}.pt", epoch)
        if stop:
            break


if __name__ == "__main__":
    main()