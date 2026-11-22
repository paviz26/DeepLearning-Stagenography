import io, random
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF


def apply_distortions(x, cfg, force=None):
    if not cfg.get("enabled", True):
        return x
    y = x
    if force is None and random.random() > cfg.get("probability", 0.8):
        return y
    g = cfg.get("gaussian_noise", {})
    if g.get("enabled", True) and (force == "gaussian" or (force is None and random.random() < g.get("probability", 0.35))):
        std = random.uniform(g.get("std_min", 0.0), g.get("std_max", 0.025))
        y = (y + torch.randn_like(y) * std).clamp(0, 1)
    j = cfg.get("jpeg", {})
    if j.get("enabled", True) and (force == "jpeg" or (force is None and random.random() < j.get("probability", 0.35))):
        # Differentiable training approximation: quantise and add mild block-like error.
        q = random.randint(j.get("quality_min", 45), j.get("quality_max", 95))
        step = (101 - q) / 255.0
        y = (torch.round(y / max(step, 1e-4)) * max(step, 1e-4)).clamp(0, 1)
    d = cfg.get("dropout", {})
    if d.get("enabled", True) and (force == "dropout" or (force is None and random.random() < d.get("probability", 0.20))):
        frac = random.uniform(0.0, d.get("max_fraction", 0.08))
        mask = (torch.rand_like(y[:, :1]) > frac).float()
        y = y * mask
    b = cfg.get("blur", {})
    if b.get("enabled", True) and (force == "blur" or (force is None and random.random() < b.get("probability", 0.15))):
        y = F.avg_pool2d(y, kernel_size=3, stride=1, padding=1)
    rs = cfg.get("resize", {})
    if rs.get("enabled", True) and (force == "resize" or (force is None and random.random() < rs.get("probability", 0.15))):
        scale = random.uniform(rs.get("scale_min", 0.70), rs.get("scale_max", 0.95))
        h, w = y.shape[-2:]
        nh, nw = max(2, int(h * scale)), max(2, int(w * scale))
        y = F.interpolate(y, size=(nh, nw), mode="bilinear", align_corners=False)
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    cr = cfg.get("crop", {})
    if cr.get("enabled", True) and (force == "crop" or (force is None and random.random() < cr.get("probability", 0.10))):
        h, w = y.shape[-2:]
        frac = random.uniform(cr.get("retained_fraction_min", 0.80), 1.0)
        ch, cw = max(2, int(h * frac)), max(2, int(w * frac))
        top = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
        y = y[..., top:top+ch, left:left+cw]
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    bc = cfg.get("brightness_contrast", {})
    if bc.get("enabled", True) and (force is None and random.random() < bc.get("probability", 0.20)):
        contrast = random.uniform(bc.get("contrast_min", 0.85), bc.get("contrast_max", 1.15))
        brightness = random.uniform(-bc.get("brightness", 0.08), bc.get("brightness", 0.08))
        y = (y * contrast + brightness).clamp(0, 1)
    return y.clamp(0, 1)
