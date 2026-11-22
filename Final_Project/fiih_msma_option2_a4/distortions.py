"""Transmission distortions from the paper (Sec. III-C): Gaussian noise, dropout (+ field
pixel filling at the receiver) and JPEG compression.

Images are float tensors in [0, 1], shape (B, 3, H, W).
"""
import io
import math
import random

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
    """k x k field pixel filling (paper uses 9 fields = 3x3): each dropped position becomes
    sum(kept neighbours) / count(kept neighbours). Positions with no kept neighbour stay 0
    unless iters > 1 (then filled values count as known)."""
    s = resid * mask
    m = mask
    for _ in range(iters):
        ssum = F.avg_pool2d(s, k, 1, k // 2) * (k * k)
        msum = F.avg_pool2d(m, k, 1, k // 2) * (k * k)
        fill = ssum / msum.clamp(min=1.0)
        s = s + (1 - m) * fill
        m = torch.clamp(m + (1 - m) * (msum > 0).to(m.dtype), max=1.0)
    return s


def field_pixel_fill(resid, mask, field_size=4):
    """Fill dropped residual pixels from their cardinal or 8-connected neighbours."""
    if field_size not in (4, 9):
        raise ValueError("field_size must be 4 or 9.")
    valid = mask.to(resid.dtype)
    kernel = resid.new_tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    if field_size == 9:
        kernel = resid.new_ones((1, 1, 3, 3))
        kernel[..., 1, 1] = 0
    kernel = kernel / kernel.sum()
    channels = resid.shape[1]
    weights = kernel.repeat(channels, 1, 1, 1)
    numerator = F.conv2d(resid * valid, weights, padding=1, groups=channels)
    denominator = F.conv2d(valid, kernel, padding=1)
    estimate = numerator / denominator.clamp_min(1e-6)
    return torch.where(valid.bool(), resid, estimate)


def _jpeg_roundtrip(batch, quality):
    from PIL import Image
    import torchvision.transforms.functional as TF

    outputs = []
    for image in batch:
        buffer = io.BytesIO()
        pil_image = TF.to_pil_image(image.detach().cpu().clamp(0, 1))
        pil_image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        outputs.append(TF.to_tensor(Image.open(buffer).convert("RGB")))
    restored = torch.stack(outputs).to(device=batch.device, dtype=batch.dtype)
    return batch + (restored - batch).detach()


def apply_channel_attack(stego, cfg, forced=None, real_jpeg=False):
    """Apply config-driven Gaussian, JPEG, and dropout distortions."""
    if not cfg.get("enabled", True):
        return stego, None
    if forced is None and random.random() > cfg.get("probability", 1.0):
        return stego, None

    x = stego
    dropout_mask = None

    gaussian = cfg.get("gaussian", {})
    if gaussian.get("enabled", True) and (
        forced == "gaussian"
        or (forced is None and random.random() < gaussian.get("probability", 0.30))
    ):
        std = random.uniform(gaussian.get("std_min", 0.0), gaussian.get("std_max", 0.025))
        x = (x + torch.randn_like(x) * std).clamp(0, 1)

    jpeg = cfg.get("jpeg", {})
    if jpeg.get("enabled", True) and (
        forced == "jpeg"
        or (forced is None and random.random() < jpeg.get("probability", 0.40))
    ):
        quality = random.randint(jpeg.get("quality_min", 20), jpeg.get("quality_max", 90))
        x = _jpeg_roundtrip(x, quality) if real_jpeg else diff_jpeg(x, quality)

    dropout = cfg.get("dropout", {})
    if dropout.get("enabled", True) and (
        forced == "dropout"
        or (forced is None and random.random() < dropout.get("probability", 0.30))
    ):
        fraction = random.uniform(0.0, dropout.get("max_fraction", 0.10))
        dropout_mask = (torch.rand_like(x[:, :1]) >= fraction).to(x.dtype)
        x = x * dropout_mask

    brightness_contrast = cfg.get("brightness_contrast", {})
    if brightness_contrast.get("enabled", False) and forced is None and (
        random.random() < brightness_contrast.get("probability", 0.20)
    ):
        contrast = random.uniform(
            brightness_contrast.get("contrast_min", 0.9),
            brightness_contrast.get("contrast_max", 1.1),
        )
        brightness = random.uniform(
            -brightness_contrast.get("brightness", 0.05),
            brightness_contrast.get("brightness", 0.05),
        )
        x = (x * contrast + brightness).clamp(0, 1)

    return x.clamp(0, 1), dropout_mask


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

# ---------------------------------------------------------------- Option-2 extended channel attacks
def _gaussian_blur(x, sigma):
    sigma = max(float(sigma), 1e-3)
    radius = max(1, int(3 * sigma))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    k2 = torch.outer(kernel, kernel)
    c = x.shape[1]
    weight = k2.expand(c, 1, *k2.shape)
    return F.conv2d(F.pad(x, (radius, radius, radius, radius), mode="reflect"),
                    weight, groups=c)


def apply_extended_attack(x, attack, strength=None, jpeg_mode="sim"):
    """Apply one channel distortion while preserving the original HxW geometry."""
    if attack in (None, "none"):
        return x, None
    if attack in ("gaussian", "dropout", "jpeg"):
        return transmit(x, attack, strength, jpeg_mode)
    b, c, h, w = x.shape
    if attack == "blur":
        return _gaussian_blur(x, float(strength or 1.0)).clamp(0, 1), None
    if attack == "resize":
        scale = float(strength or 0.8)
        nh, nw = max(2, round(h * scale)), max(2, round(w * scale))
        y = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1), None
    if attack == "crop":
        keep = float(strength or 0.8)
        ch, cw = max(2, round(h * keep)), max(2, round(w * keep))
        top = torch.randint(0, max(1, h - ch + 1), (1,)).item()
        left = torch.randint(0, max(1, w - cw + 1), (1,)).item()
        # Retain the crop in its original coordinate frame and expose its validity mask.
        # The receiver can then align against the shared cover and field-fill missing regions.
        out = torch.zeros_like(x)
        mask = x.new_zeros((b, 1, h, w))
        out[:, :, top:top+ch, left:left+cw] = x[:, :, top:top+ch, left:left+cw]
        mask[:, :, top:top+ch, left:left+cw] = 1
        return out, mask
    if attack == "brightness":
        return (x + float(strength or 0.1)).clamp(0, 1), None
    if attack == "contrast":
        factor = float(strength or 1.2)
        mean = x.mean(dim=(2, 3), keepdim=True)
        return ((x - mean) * factor + mean).clamp(0, 1), None
    if attack == "saturation":
        factor = float(strength or 1.2)
        gray = (0.299*x[:, 0:1] + 0.587*x[:, 1:2] + 0.114*x[:, 2:3])
        return ((x - gray) * factor + gray).clamp(0, 1), None
    raise ValueError(f"Unknown attack: {attack}")


def transmit_extended(x, attack, strength=None, jpeg_mode="sim"):
    return apply_extended_attack(x, attack, strength, jpeg_mode)
