"""Visual output: one row per image pair, five columns

    cover | secret | stego | recovered secret | residual (|stego - cover| x gain)

with the PSNR of the stego and of the recovered secret written on the images.
Layout, colours, gain and label come from config.yaml (visualization).
"""
import numpy as np
import torch
from PIL import Image, ImageDraw

from config import get_config
from metrics import psnr


def to_pil(t):
    cfg = get_config()
    lo, hi = cfg.metrics.psnr.clamp_min, cfg.metrics.psnr.clamp_max
    scale = cfg.data.normalization_scale
    arr = (t.detach().clamp(lo, hi).permute(1, 2, 0).cpu().numpy() * scale).round().astype(np.uint8)
    return Image.fromarray(arr)


def _tag(img, text):
    p = get_config().visualization.panel
    d = ImageDraw.Draw(img)
    w = d.textlength(text)
    d.rectangle([0, img.height - p.tag_height, w + p.tag_padding, img.height], fill=tuple(p.tag_background))
    d.text((p.tag_x, img.height - p.tag_offset), text, fill=tuple(p.tag_color))


def save_panel(path, cover, secret, stego, rec, gain=None, n=None, rec_label=None):
    """cover/secret/stego/rec: (B,3,H,W) tensors in [0,1]."""
    cfg = get_config()
    p = cfg.visualization.panel
    gain = cfg.visualization.residual_gain if gain is None else gain
    n = p.rows if n is None else n
    rec_label = p.columns[3] if rec_label is None else rec_label
    n = min(n, cover.size(0))
    cover, secret, stego, rec = (t[:n].detach().float().cpu() for t in (cover, secret, stego, rec))
    resid = ((stego - cover).abs() * gain).clamp(0, 1)
    ps, pr = psnr(stego, cover), psnr(rec, secret)
    titles = list(p.columns)
    titles[3] = rec_label
    titles[4] = f"{titles[4]} x{gain}"
    h, w = cover.shape[-2:]
    pad, th = p.padding, p.title_height
    canvas = Image.new("RGB", (5 * w + 6 * pad, n * (h + pad) + th + pad), tuple(p.background))
    d = ImageDraw.Draw(canvas)
    for c, t in enumerate(titles):
        d.text((pad + c * (w + pad) + 2, 4), t, fill=tuple(p.title_color))
    fmt = p.psnr_format
    for r in range(n):
        y = th + pad + r * (h + pad)
        cols = [to_pil(cover[r]), to_pil(secret[r]), to_pil(stego[r]), to_pil(rec[r]), to_pil(resid[r])]
        _tag(cols[2], format(ps[r].item(), fmt) + " dB")
        _tag(cols[3], format(pr[r].item(), fmt) + " dB")
        for c, im in enumerate(cols):
            canvas.paste(im, (pad + c * (w + pad), y))
    canvas.save(path)
    return path
