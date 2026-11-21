"""Visual output: one row per image pair, five columns

    cover | secret | stego | recovered secret | residual (|stego - cover| x gain)

with the PSNR of the stego and of the recovered secret written on the images.
"""
import numpy as np
import torch
from PIL import Image, ImageDraw

from metrics import psnr


def to_pil(t):
    arr = (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


def _tag(img, text):
    d = ImageDraw.Draw(img)
    w = d.textlength(text)
    d.rectangle([0, img.height - 13, w + 6, img.height], fill=(0, 0, 0))
    d.text((3, img.height - 12), text, fill=(255, 255, 255))


def save_panel(path, cover, secret, stego, rec, gain=20, n=4, rec_label="Recovered secret"):
    """cover/secret/stego/rec: (B,3,H,W) tensors in [0,1]."""
    n = min(n, cover.size(0))
    cover, secret, stego, rec = (t[:n].detach().float().cpu() for t in (cover, secret, stego, rec))
    resid = ((stego - cover).abs() * gain).clamp(0, 1)
    ps, pr = psnr(stego, cover), psnr(rec, secret)
    titles = ["Cover", "Secret", "Stego", rec_label, f"Residual x{gain}"]
    h, w = cover.shape[-2:]
    pad, th = 4, 18
    canvas = Image.new("RGB", (5 * w + 6 * pad, n * (h + pad) + th + pad), (24, 28, 26))
    d = ImageDraw.Draw(canvas)
    for c, t in enumerate(titles):
        d.text((pad + c * (w + pad) + 2, 4), t, fill=(235, 235, 235))
    for r in range(n):
        y = th + pad + r * (h + pad)
        cols = [to_pil(cover[r]), to_pil(secret[r]), to_pil(stego[r]), to_pil(rec[r]), to_pil(resid[r])]
        _tag(cols[2], f"{ps[r]:.1f} dB")
        _tag(cols[3], f"{pr[r]:.1f} dB")
        for c, im in enumerate(cols):
            canvas.paste(im, (pad + c * (w + pad), y))
    canvas.save(path)
    return path
