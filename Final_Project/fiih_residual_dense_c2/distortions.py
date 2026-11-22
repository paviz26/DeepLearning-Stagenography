"""Transmission distortions from the paper (Sec. III-C): Gaussian noise, dropout (+ field
pixel filling at the receiver) and JPEG compression.

Images are float tensors in [0, 1], shape (B, 3, H, W).
"""
import math

import torch
import torch.nn.functional as F

GAUSS_SIGMAS = (10, 20, 30)   # std on the 0-255 scale (matches the ~28 dB PSNR in paper Table II)
JPEG_QFS = (20, 40, 80)
DROP_RANGE = (0.1, 0.9)


# ---------------------------------------------------------------- Gaussian / dropout
def gaussian_noise(x, sigma255):
    return x + torch.randn_like(x) * (sigma255 / 255.0)


def random_dropout(x, ratio):
    """Randomly zero whole pixel positions. Returns (dropped, mask) with mask=1 for kept pixels."""
    b, _, h, w = x.shape
    mask = (torch.rand(b, 1, h, w, device=x.device) >= ratio).to(x.dtype)
    return x * mask, mask


def infer_mask(received):
    """Receiver side: dropped pixels are exactly (0,0,0)."""
    return (received.abs().sum(1, keepdim=True) > 0).to(received.dtype)


def field_fill(resid, mask, k=3, iters=1):
    """Fill dropped residual pixels from a k-by-k neighbourhood (k=2 => 4 fields,
    k=3 => 9 fields). The asymmetric padding for k=2 preserves HxW exactly.
    """
    if k not in (2, 3):
        raise ValueError("field-fill neighbourhood must be 2 (4 fields) or 3 (9 fields)")
    s = resid * mask
    m = mask
    kernel = torch.ones(1, 1, k, k, device=resid.device, dtype=resid.dtype)
    colour_kernel = kernel.expand(resid.shape[1], 1, k, k).contiguous()
    for _ in range(max(1, int(iters))):
        if k == 2:
            # top-left anchored 2x2 neighbourhood; pad bottom/right to retain dimensions
            sp = F.pad(s, (0, 1, 0, 1))
            mp = F.pad(m, (0, 1, 0, 1))
            sums = F.conv2d(sp, colour_kernel, groups=resid.shape[1])
            counts = F.conv2d(mp, kernel)
        else:
            sums = F.conv2d(F.pad(s, (1, 1, 1, 1)), colour_kernel, groups=resid.shape[1])
            counts = F.conv2d(F.pad(m, (1, 1, 1, 1)), kernel)
        fill = sums / counts.clamp(min=1.0)
        missing = (1.0 - m)
        s = s + missing * fill
        m = torch.clamp(m + missing * (counts > 0).to(m.dtype), max=1.0)
    return s


# ---------------------------------------------------------------- JPEG
_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
         14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
         18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
         49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
           24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


def _qtable(base, q, device, dtype):
    t = torch.tensor(base, dtype=dtype, device=device).view(8, 8)
    s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return torch.floor((t * s + 50.0) / 100.0).clamp(1, 255)


def _dct_mat(device, dtype):
    n = torch.arange(8, dtype=dtype, device=device)
    d = torch.cos((2 * n.view(1, -1) + 1) * n.view(-1, 1) * math.pi / 16) * math.sqrt(2.0 / 8.0)
    d[0] = d[0] / math.sqrt(2.0)
    return d


ROUND_MODE = "ste"  # "ste" (default) or "soft"


def _soft_round(x):
    """Rounding inside the simulated JPEG.
    "ste":  forward = exact round, backward = identity (straight-through). Gives a useful gradient
            even when the hidden signal is far smaller than a quantisation step.
    "soft": r + (x-r)^3 (Shin & Song 2017). Its gradient is ~0 whenever x is near an integer,
            i.e. exactly for small hidden signals, so the network is never pushed to hide more and
            can collapse to an empty residual."""
    r = torch.round(x)
    if ROUND_MODE == "soft":
        return r + (x - r) ** 3
    return x + (r - x).detach()


def _codec(ch, table, d):
    b, _, h, w = ch.shape
    blk = (ch - 128.0).reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
    coef = d @ blk @ d.T
    coef = _soft_round(coef / table) * table
    rec = d.T @ coef @ d
    return rec.permute(0, 1, 3, 2, 4).reshape(b, 1, h, w) + 128.0


def diff_jpeg(x, quality, chroma_subsample=True):
    """Differentiable JPEG simulation: YCbCr, optional 4:2:0, 8x8 DCT, standard quant tables
    scaled by quality, soft rounding. Used for the 'simulated JPEG' training stage."""
    assert x.shape[-1] % 16 == 0 and x.shape[-2] % 16 == 0
    dev, dt = x.device, x.dtype
    d = _dct_mat(dev, dt)
    xs = x * 255.0
    r, g, b = xs[:, 0:1], xs[:, 1:2], xs[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    if chroma_subsample:
        cb, cr = F.avg_pool2d(cb, 2), F.avg_pool2d(cr, 2)
    q = int(quality)
    y = _codec(y, _qtable(_LUMA, q, dev, dt), d)
    qc = _qtable(_CHROMA, q, dev, dt)
    cb, cr = _codec(cb, qc, d), _codec(cr, qc, d)
    if chroma_subsample:
        cb = F.interpolate(cb, scale_factor=2, mode="nearest")
        cr = F.interpolate(cr, scale_factor=2, mode="nearest")
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    return (torch.cat([r, g, b], 1) / 255.0).clamp(0, 1)


def real_jpeg(x, quality):
    """Actual libjpeg compression (forward) with a straight-through gradient. The stego is
    rounded to 8 bit first, exactly as it would be when saved before upload."""
    from torchvision.io import decode_jpeg, encode_jpeg
    u8 = (x.detach().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
    out = [decode_jpeg(encode_jpeg(img, quality=int(quality))) for img in u8]
    y = torch.stack(out).to(x.dtype).div(255.0).to(x.device)
    return x + (y - x).detach()


# ---------------------------------------------------------------- dispatcher
def transmit(stego, attack, strength=None, jpeg_mode="sim"):
    """Returns (received_image, mask). mask is only set for dropout."""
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