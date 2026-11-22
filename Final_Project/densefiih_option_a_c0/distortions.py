import io, random
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF


def _jpeg_ste(x, quality):
    """
    Differentiable JPEG-like quantisation approximation using a straight-through
    estimator. For final evaluation, real JPEG round-tripping is also supported.
    """
    step = max((101 - quality) / 255.0, 1e-4)
    quant = torch.round(x / step) * step
    return x + (quant - x).detach()


def apply_channel_attack(stego, cfg, forced=None, real_jpeg=False):
    if not cfg.get("enabled", True):
        return stego, None
    if forced is None and random.random() > cfg.get("probability", 0.75):
        return stego, None

    x = stego
    dropout_mask = None

    g = cfg.get("gaussian", {})
    if g.get("enabled", True) and (forced == "gaussian" or (forced is None and random.random() < g.get("probability", .3))):
        std = random.uniform(g.get("std_min", 0.0), g.get("std_max", .025))
        x = (x + torch.randn_like(x) * std).clamp(0, 1)

    j = cfg.get("jpeg", {})
    if j.get("enabled", True) and (forced == "jpeg" or (forced is None and random.random() < j.get("probability", .3))):
        quality = random.randint(j.get("quality_min", 20), j.get("quality_max", 90))
        if real_jpeg:
            x = jpeg_roundtrip(x, quality)
        else:
            x = _jpeg_ste(x, quality).clamp(0, 1)

    d = cfg.get("dropout", {})
    if d.get("enabled", True) and (forced == "dropout" or (forced is None and random.random() < d.get("probability", .2))):
        fraction = random.uniform(0.0, d.get("max_fraction", .1))
        dropout_mask = (torch.rand_like(x[:, :1]) >= fraction).to(x.dtype)
        x = x * dropout_mask

    bc = cfg.get("brightness_contrast", {})
    if bc.get("enabled", False) and forced is None and random.random() < bc.get("probability", .1):
        contrast = random.uniform(bc.get("contrast_min", .9), bc.get("contrast_max", 1.1))
        brightness = random.uniform(-bc.get("brightness", .05), bc.get("brightness", .05))
        x = (x * contrast + brightness).clamp(0, 1)

    return x.clamp(0, 1), dropout_mask


def jpeg_roundtrip(batch, quality):
    outputs = []
    for image in batch:
        buffer = io.BytesIO()
        pil = TF.to_pil_image(image.detach().cpu().clamp(0, 1))
        pil.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        restored = Image.open(buffer).convert("RGB")
        outputs.append(TF.to_tensor(restored))
    return torch.stack(outputs).to(batch.device, batch.dtype)
