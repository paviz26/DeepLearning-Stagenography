"""Torch-only attacks so the training path remains differentiable."""

import random
import torch
import torch.nn.functional as F
from commons.dct import block_dct, block_idct


def gaussian_noise(x, sigma_range=(0.005, 0.03)):
    sigma = random.uniform(*sigma_range)
    return (x + torch.randn_like(x) * sigma).clamp(0, 1)


def gaussian_blur(x, kernel_choices=(3, 5), sigma_range=(0.5, 1.5)):
    k = random.choice(kernel_choices)
    sigma = random.uniform(*sigma_range)
    coords = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel2d = torch.outer(g, g)
    kernel = kernel2d.view(1, 1, k, k).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(x, (k // 2,) * 4, mode="reflect"), kernel, groups=x.shape[1]).clamp(0, 1)


def resize_attack(x, scale_range=(0.7, 1.0)):
    scale = random.uniform(*scale_range)
    h, w = x.shape[-2:]
    nh, nw = max(8, int(h * scale)), max(8, int(w * scale))
    y = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1)


def brightness_attack(x, delta_range=(-0.08, 0.08)):
    return (x + random.uniform(*delta_range)).clamp(0, 1)


def contrast_attack(x, factor_range=(0.8, 1.2)):
    factor = random.uniform(*factor_range)
    mean = x.mean(dim=(2, 3), keepdim=True)
    return ((x - mean) * factor + mean).clamp(0, 1)


def jpeg_like_attack(x, quality_range=(35, 85)):
    """Differentiable JPEG-like coefficient quantization using a straight-through estimator.

    This is intentionally a training-friendly approximation, not a byte-identical
    JPEG codec. Exact JPEG evaluation can be added later without changing the temp_notes.
    """
    quality = random.randint(*quality_range)
    step = max(1.0, (101 - quality) / 10.0)
    coeff = block_dct(x)
    q = step * torch.ones_like(coeff)
    rounded = torch.round(coeff / q) * q
    quantized = coeff + (rounded - coeff).detach()
    return block_idct(quantized).clamp(0, 1)


class AttackPipeline:
    def __init__(self, probability=0.5):
        self.probability = probability
        self.names = ("noise", "blur", "resize", "brightness", "contrast", "jpeg")

    def __call__(self, x, enabled=True):
        if not enabled or random.random() > self.probability:
            return x, "none"
        name = random.choice(self.names)
        fn = {
            "noise": gaussian_noise,
            "blur": gaussian_blur,
            "resize": resize_attack,
            "brightness": brightness_attack,
            "contrast": contrast_attack,
            "jpeg": jpeg_like_attack,
        }[name]
        return fn(x), name
