"""Differentiable training/evaluation attacks for FIIH. Input: float RGB BCHW in [0,1]."""
import random
import torch
import torch.nn.functional as F


def _uniform(bounds, device):
    lo, hi = float(bounds[0]), float(bounds[1])
    return lo if lo == hi else random.uniform(lo, hi)


def resize_attack(x, scale):
    b, c, h, w = x.shape
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    y = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False, antialias=True)
    return F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False, antialias=True)


def gaussian_blur(x, sigma):
    radius = max(1, int(3.0 * sigma + 0.5))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    c = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode='reflect'), kx, groups=c)
    return F.conv2d(F.pad(y, (0, 0, radius, radius), mode='reflect'), ky, groups=c)


def crop_attack(x, min_area):
    b, c, h, w = x.shape
    out = []
    for i in range(b):
        area = random.uniform(min_area, 1.0)
        ratio = random.uniform(0.85, 1.18)
        ch = min(h, max(1, round(h * (area / ratio) ** 0.5)))
        cw = min(w, max(1, round(w * (area * ratio) ** 0.5)))
        top = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
        patch = x[i:i+1, :, top:top+ch, left:left+cw]
        out.append(F.interpolate(patch, size=(h, w), mode='bilinear', align_corners=False, antialias=True))
    return torch.cat(out, dim=0)


def brightness(x, delta):
    return (x + delta).clamp(0, 1)


def contrast(x, factor):
    mean = x.mean(dim=(2, 3), keepdim=True)
    return ((x - mean) * factor + mean).clamp(0, 1)


def saturation(x, factor):
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return ((x - gray) * factor + gray).clamp(0, 1)


def jpeg_attack(x, quality):
    """Differentiable JPEG simulation reuses the repository's tested FIIH DCT simulator."""
    from distortions import diff_jpeg
    # The existing implementation requires dimensions divisible by 16 (FIIH crop sizes are).
    return diff_jpeg(x, int(round(quality)))


class AttackPipeline:
    def __init__(self, config):
        self.cfg = config
        self.enabled = [k for k, v in config.items() if isinstance(v, dict) and v.get('enabled', False)]
        if not self.enabled:
            self.enabled = ['none']

    def strength(self, attack, ramp=1.0):
        c = self.cfg.get(attack, {})
        def ramp_range(key, default):
            lo, hi = c.get(key, default)
            return lo + (hi - lo) * ramp
        if attack == 'resize':
            target = _uniform(c.get('scale', [0.5, 1.0]), 'cpu'); return 1.0 + (target - 1.0) * ramp
        if attack == 'gaussian_blur':
            target = _uniform(c.get('sigma', [0.5, 2.0]), 'cpu'); return target * ramp
        if attack == 'crop':
            target = _uniform(c.get('min_area', [0.70, 0.70]), 'cpu'); return 1.0 - (1.0 - target) * ramp
        if attack == 'brightness':
            lo, hi = c.get('delta', [-0.2, 0.2]); return _uniform([lo * ramp, hi * ramp], 'cpu')
        if attack == 'contrast':
            target = _uniform(c.get('factor', [0.7, 1.3]), 'cpu'); return 1.0 + (target - 1.0) * ramp
        if attack == 'saturation':
            target = _uniform(c.get('factor', [0.5, 1.5]), 'cpu'); return 1.0 + (target - 1.0) * ramp
        if attack == 'jpeg': return ramp_range('quality', [40, 90])
        return None

    def sample(self, ramp=1.0, forced=None):
        attack = forced or random.choice(self.enabled)
        if attack == 'none': return attack, None
        s = self.strength(attack, ramp)
        return attack, s

    def apply(self, x, attack, strength):
        if attack in ('none', None): return x
        if attack == 'resize': return resize_attack(x, strength)
        if attack == 'gaussian_blur': return gaussian_blur(x, strength)
        if attack == 'crop': return crop_attack(x, strength)
        if attack == 'brightness': return brightness(x, strength)
        if attack == 'contrast': return contrast(x, strength)
        if attack == 'saturation': return saturation(x, strength)
        if attack == 'jpeg': return jpeg_attack(x, strength)
        raise ValueError(f'Unknown attack: {attack}')
