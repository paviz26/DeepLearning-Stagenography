"""Haar DWT / IWT (orthonormal, exactly invertible) as used by HiNet and FIIH.

dwt: (B, C, H, W)  -> (B, 4C, H/2, W/2), channel order [LL | HL | LH | HH]
iwt: (B, 4C, h, w) -> (B, C, 2h, 2w)
"""
import torch


def dwt(x: torch.Tensor) -> torch.Tensor:
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    ll = x1 + x2 + x3 + x4
    hl = -x1 - x2 + x3 + x4
    lh = -x1 + x2 - x3 + x4
    hh = x1 - x2 - x3 + x4
    return torch.cat([ll, hl, lh, hh], dim=1)


def iwt(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    oc = c // 4
    x1, x2, x3, x4 = [x[:, i * oc:(i + 1) * oc] / 2 for i in range(4)]
    out = x.new_zeros(b, oc, h * 2, w * 2)
    out[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    out[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    out[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    out[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return out
