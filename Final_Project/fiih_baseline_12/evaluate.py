"""Evaluate a checkpoint on a folder (e.g. DIV2K_valid_HR): cover/stego and secret/recovery
PSNR + SSIM under clean, 8-bit quantisation, Gaussian noise, dropout (with field filling) and
JPEG -- the same grid as paper Tables I-IV. The grid and all paths come from config.yaml.

    python evaluate.py --ckpt runs/mixed/best.pt --data-dir DIV2K_valid_HR
"""
import argparse
import csv
import os

import torch

from config import config_from_args, get_config, require, resolve_device, seed_everything
from data import load_all
from distortions import transmit
from metrics import psnr, ssim
from model import build_model
from plots import plot_attacks
from viz import save_panel


def build_grid():
    """The evaluation grid is defined entirely in config.yaml (evaluation.grid)."""
    g = get_config().evaluation.grid
    grid = []
    if g.clean:
        grid.append(("clean", None))
    if g.clean_uint8:
        grid.append(("clean_uint8", None))
    grid += [("gaussian", s) for s in g.gaussian_sigmas]
    grid += [("dropout", r) for r in g.dropout_ratios]
    grid += [("jpeg", q) for q in g.jpeg_qualities]
    return grid


@torch.no_grad()
def panel(model, x, device, name, strength, path, n=None, fill_iters=None, seed=None):
    cfg = get_config()
    e = cfg.evaluation
    n = e.panel_count if n is None else n
    fill_iters = e.fill_iterations if fill_iters is None else fill_iters
    seed = e.panel_seed if seed is None else seed
    torch.manual_seed(seed)
    cover, secret = x[:n].to(device), x.roll(cfg.data.pairing_offset, 0)[:n].to(device)
    stego = model.make_stego(cover, model.hide(secret))
    if name == "clean_uint8":
        scale = cfg.data.normalization_scale
        stego = (stego.clamp(0, 1) * scale).round() / scale
    att, mask = transmit(stego, None if name.startswith("clean") else name, strength,
                         e.grid.jpeg_mode)
    rec = model.reveal(model.receive_residual(cover, att, mask, fill_iters))
    label = "Recovered" if name.startswith("clean") else f"Recovered ({name} {strength})"
    save_panel(path, cover, secret, stego, rec, n=n, rec_label=label)


@torch.no_grad()
def run(model, x, device, name, strength, bs=None, fill_iters=None, seed=None):
    cfg = get_config()
    e = cfg.evaluation
    bs = e.batch_size if bs is None else bs
    fill_iters = e.fill_iterations if fill_iters is None else fill_iters
    seed = e.run_seed if seed is None else seed
    torch.manual_seed(seed)
    offset = cfg.data.pairing_offset
    cover_all, secret_all = x, x.roll(offset, 0)
    acc = {k: [] for k in ("ps", "ss", "pr", "sr")}
    for i in range(0, len(x), bs):
        cover, secret = cover_all[i:i + bs].to(device), secret_all[i:i + bs].to(device)
        stego = model.make_stego(cover, model.hide(secret))
        if name == "clean_uint8":  # what you get if the stego is saved as an 8-bit PNG
            scale = cfg.data.normalization_scale
            stego = (stego.clamp(0, 1) * scale).round() / scale
        attack = None if name.startswith("clean") else name
        att, mask = transmit(stego, attack, strength, e.grid.jpeg_mode)
        rec = model.reveal(model.receive_residual(cover, att, mask, fill_iters))
        acc["ps"].append(psnr(stego, cover))
        acc["ss"].append(ssim(stego.clamp(0, 1), cover, False))
        acc["pr"].append(psnr(rec, secret))
        acc["sr"].append(ssim(rec.clamp(0, 1), secret, False))
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description="Evaluate a FIIH checkpoint (defaults from config.yaml)")
    cfg = config_from_args(ap)
    p, e = cfg.paths, cfg.evaluation
    ap.add_argument("--ckpt", default=p.checkpoint)
    ap.add_argument("--data-dir", default=p.test_dir)
    ap.add_argument("--crop", type=int, default=cfg.data.crop_size, help="must match training")
    ap.add_argument("--n", type=int, default=cfg.data.max_images, help="limit number of images (0 = all)")
    ap.add_argument("--fill-iters", type=int, default=e.fill_iterations)
    ap.add_argument("--out", default=p.results_file)
    ap.add_argument("--viz-dir", default=p.eval_panel_dir, help="folder for attack pictures ('' = off)")
    ap.add_argument("--viz-n", type=int, default=e.panel_count)
    args = ap.parse_args()
    require(cfg, args.ckpt, "--ckpt", ap)
    require(cfg, args.data_dir, "--data-dir", ap)

    device = resolve_device()
    seed_everything(cfg)
    ck = torch.load(args.ckpt, map_location=device)
    a = ck["args"]
    model = build_model(a).to(device).eval()
    model.load_state_dict(ck["model"])
    x = load_all(args.data_dir, args.crop, args.n or None)
    print(f"{len(x)} image pairs (secret = next image, wrapping)\n")
    print(f"{'attack':<12}{'strength':<9}{'PSNR c/s':>9}{'SSIM c/s':>9}{'PSNR s/r':>9}{'SSIM s/r':>9}")
    rows = []
    for name, s in build_grid():
        r = run(model, x, device, name, s, fill_iters=args.fill_iters)
        rows.append((name, s, r["ps"], r["ss"], r["pr"], r["sr"]))
        if args.viz_dir:
            os.makedirs(args.viz_dir, exist_ok=True)
            fname = p.filenames.eval_panel.format(name=name, strength=s)
            panel(model, x, device, name, s, os.path.join(args.viz_dir, fname),
                  args.viz_n, args.fill_iters)
        print(f"{name:<12}{str(s):<9}{r['ps']:9.2f}{r['ss']:9.4f}{r['pr']:9.2f}{r['sr']:9.4f}")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(e.columns))
        w.writerows(rows)
    out_dir = os.path.join(os.path.dirname(args.out) or ".", p.result_plot_dir)
    plot_attacks(args.out, out_dir)
    print(f"\nsaved {args.out} and the charts in {out_dir}")


if __name__ == "__main__":
    main()
