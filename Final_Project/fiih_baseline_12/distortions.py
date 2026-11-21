"""Transmission distortions from the paper (Sec. III-C): Gaussian noise, dropout (+ field
pixel filling at the receiver) and JPEG compression.

Images are float tensors in [0, 1], shape (B, 3, H, W).
Every parameter (sigmas, dropout range, JPEG tables/mode, rounding mode, filling)
is read from config.yaml.
"""
import math
import random

import torch
import torch.nn.functional as F

from config import get_config


def __getattr__(name):
    """Compatibility aliases for older code, resolved from the active config on access."""
    cfg = get_config().attacks
    if name == "GAUSS_SIGMAS":
        return tuple(cfg.gaussian.sigmas)
    if name == "JPEG_QFS":
        return tuple(cfg.jpeg.qualities)
    if name == "DROP_RANGE":
        return tuple(cfg.dropout.ratio_range)
    raise AttributeError(name)


def sample_attack_strength(name):
    """Sample a strength for one attack from the ranges in config.yaml."""
    cfg = get_config().attacks
    if name == "gaussian":
        return random.choice(list(cfg.gaussian.sigmas))
    if name == "dropout":
        return random.uniform(*cfg.dropout.ratio_range)
    if name == "jpeg":
        return random.choice(list(cfg.jpeg.qualities))
    return None


# ---------------------------------------------------------------- Gaussian / dropout
def gaussian_noise(x, sigma255=None):
    cfg = get_config().attacks.gaussian
    sigma255 = cfg.sigmas[1] if sigma255 is None else sigma255
    return x + torch.randn_like(x) * (sigma255 / cfg.scale)


def random_dropout(x, ratio):
    """Randomly zero whole pixel positions. Returns (dropped, mask) with mask=1 for kept pixels."""
    b, _, h, w = x.shape
    mask = (torch.rand(b, 1, h, w, device=x.device) >= ratio).to(x.dtype)
    return x * mask, mask


def infer_mask(received):
    """Receiver side: dropped pixels are exactly (0,0,0)."""
    return (received.abs().sum(1, keepdim=True) > 0).to(received.dtype)


def field_fill(resid, mask, k=None, iters=None):
    """k x k field pixel filling (paper uses 9 fields = 3x3): each dropped position becomes
    sum(kept neighbours) / count(kept neighbours). Positions with no kept neighbour stay 0
    unless iters > 1 (then filled values count as known)."""
    cfg = get_config().model.fill
    k = cfg.kernel_size if k is None else k
    iters = cfg.iterations if iters is None else iters
    s = resid * mask
    m = mask
    for _ in range(iters):
        ssum = F.avg_pool2d(s, k, 1, k // 2) * (k * k)
        msum = F.avg_pool2d(m, k, 1, k // 2) * (k * k)
        fill = ssum / msum.clamp(min=cfg.min_denominator)
        s = s + (1 - m) * fill
        m = torch.clamp(m + (1 - m) * (msum > 0).to(m.dtype), max=cfg.clamp_max)
    return s


# ---------------------------------------------------------------- JPEG
# Quantisation tables are configured in config.yaml so they can be swapped without code edits.
def _qtable(base, q, device, dtype):
    c = get_config().attacks.jpeg.quantization
    n = get_config().attacks.jpeg.dct_size
    t = torch.tensor(base, dtype=dtype, device=device).view(n, n)
    scale = c.scale_high / q if q < c.quality_switch else c.scale_low_base - c.scale_low_factor * q
    return torch.floor((t * scale + c.offset) / c.divisor).clamp(c.min_value, c.max_value)


def _dct_mat(device, dtype):
    n = torch.arange(get_config().attacks.jpeg.dct_size, dtype=dtype, device=device)
    size = n.numel()
    d = torch.cos((2 * n.view(1, -1) + 1) * n.view(-1, 1) * math.pi / (2 * size)) * math.sqrt(2.0 / size)
    d[0] = d[0] / math.sqrt(2.0)
    return d


def _soft_round(x):
    """Rounding inside the simulated JPEG. "ste" (default) or "soft" (both in config.yaml)."""
    r = torch.round(x)
    if get_config().attacks.jpeg.round_mode == "soft":
        return r + (x - r) ** 3
    return x + (r - x).detach()


def _codec(ch, table, d):
    center = get_config().attacks.jpeg.ycbcr.chroma_center
    b, _, h, w = ch.shape
    n = get_config().attacks.jpeg.dct_size
    blk = (ch - center).reshape(b, h // n, n, w // n, n).permute(0, 1, 3, 2, 4)
    coef = d @ blk @ d.T
    coef = _soft_round(coef / table) * table
    rec = d.T @ coef @ d
    return rec.permute(0, 1, 3, 2, 4).reshape(b, 1, h, w) + center


def diff_jpeg(x, quality, chroma_subsample=None):
    """Differentiable JPEG simulation: YCbCr, optional 4:2:0, 8x8 DCT, standard quant tables
    scaled by quality, soft rounding. Used for the 'simulated JPEG' training stage."""
    cfg = get_config().attacks.jpeg
    assert x.shape[-1] % cfg.block_alignment == 0 and x.shape[-2] % cfg.block_alignment == 0
    dev, dt = x.device, x.dtype
    d = _dct_mat(dev, dt)
    xs = x * cfg.image_scale
    r, g, b = xs[:, 0:1], xs[:, 1:2], xs[:, 2:3]
    yc = cfg.ycbcr
    y = yc.rgb_to_y[0] * r + yc.rgb_to_y[1] * g + yc.rgb_to_y[2] * b
    cb = yc.rgb_to_cb[0] * r + yc.rgb_to_cb[1] * g + yc.rgb_to_cb[2] * b + yc.chroma_center
    cr = yc.rgb_to_cr[0] * r + yc.rgb_to_cr[1] * g + yc.rgb_to_cr[2] * b + yc.chroma_center
    subsample = cfg.chroma_subsample if chroma_subsample is None else chroma_subsample
    if subsample:
        cb, cr = F.avg_pool2d(cb, 2), F.avg_pool2d(cr, 2)
    q = int(quality)
    qc = cfg.quantization
    y = _codec(y, _qtable(qc.luma, q, dev, dt), d)
    table_c = _qtable(qc.chroma, q, dev, dt)
    cb, cr = _codec(cb, table_c, d), _codec(cr, table_c, d)
    if subsample:
        cb = F.interpolate(cb, scale_factor=2, mode="nearest")
        cr = F.interpolate(cr, scale_factor=2, mode="nearest")
    r = y + yc.ycbcr_to_r[1] * (cr - yc.chroma_center) + yc.ycbcr_to_r[2] * (cb - yc.chroma_center)
    g = y + yc.ycbcr_to_g[1] * (cb - yc.chroma_center) + yc.ycbcr_to_g[2] * (cr - yc.chroma_center)
    b = y + yc.ycbcr_to_b[1] * (cb - yc.chroma_center)
    return (torch.cat([r, g, b], 1) / cfg.image_scale).clamp(0, 1)


def real_jpeg(x, quality):
    """Actual libjpeg compression (forward) with a straight-through gradient. The stego is
    rounded to 8 bit first, exactly as it would be when saved before upload."""
    from torchvision.io import decode_jpeg, encode_jpeg
    scale = get_config().attacks.jpeg.image_scale
    u8 = (x.detach().clamp(0, 1) * scale).round().to(torch.uint8).cpu()
    out = [decode_jpeg(encode_jpeg(img, quality=int(quality))) for img in u8]
    y = torch.stack(out).to(x.dtype).div(scale).to(x.device)
    return x + (y - x).detach()


# ---------------------------------------------------------------- dispatcher
def transmit(stego, attack, strength=None, jpeg_mode=None):
    """Returns (received_image, mask). mask is only set for dropout."""
    cfg = get_config().attacks
    jpeg_mode = cfg.jpeg.mode if jpeg_mode is None else jpeg_mode
    if attack in (None, "none"):
        return stego, None
    if attack == "gaussian":
        return gaussian_noise(stego, strength), None
    if attack == "dropout":
        return random_dropout(stego, strength)
    if attack == "jpeg":
        fn = real_jpeg if jpeg_mode == "real" else diff_jpeg
        return fn(stego, strength), None
    raise ValueError(attack)
