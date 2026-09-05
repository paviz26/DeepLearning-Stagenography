"""
dwt.py
======
Haar Discrete Wavelet Transform / Inverse DWT used to move images into the
frequency domain before hiding (Section III-B of the paper).

DWT:  (B, C, H, W)      -> (B, 4C, H/2, W/2)   subbands ordered [LL, HL, LH, HH]
IDWT: (B, 4C, H/2, W/2) -> (B, C, H, W)

These are perfectly-reconstructing linear operators (no learnable
parameters), exactly as required by the paper ("Since the wavelet
transform has perfect reconstruction properties ... we employ DWT/IDWT").
"""

import torch
import torch.nn as nn


class HaarDWT(nn.Module):
    """Forward Haar wavelet transform (single level)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        x_LL = x1 + x2 + x3 + x4
        x_HL = -x1 - x2 + x3 + x4
        x_LH = -x1 + x2 - x3 + x4
        x_HH = x1 - x2 - x3 + x4

        return torch.cat([x_LL, x_HL, x_LH, x_HH], dim=1)


class HaarIDWT(nn.Module):
    """Inverse Haar wavelet transform (single level)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = 2
        b, c, h, w = x.shape
        oc = c // 4

        x1 = x[:, 0 * oc:1 * oc] / 2
        x2 = x[:, 1 * oc:2 * oc] / 2
        x3 = x[:, 2 * oc:3 * oc] / 2
        x4 = x[:, 3 * oc:4 * oc] / 2

        out = torch.zeros(b, oc, h * r, w * r, device=x.device, dtype=x.dtype)
        out[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
        out[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
        out[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
        out[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

        return out


def get_LL(x_dwt: torch.Tensor) -> torch.Tensor:
    """Extract the low-frequency (LL) subband from a DWT output tensor.
    Used by the low-frequency wavelet loss (Eq. 19)."""
    c = x_dwt.shape[1] // 4
    return x_dwt[:, 0:c]
