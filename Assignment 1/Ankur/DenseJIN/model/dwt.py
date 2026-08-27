"""Autograd-friendly, orthonormal Haar wavelet transforms."""
import torch
from torch import nn


def _validate(x: torch.Tensor) -> None:
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError("Haar DWT requires even height and width.")


class HaarDWT(nn.Module):
    """Returns concatenated LL, LH, HL, HH subbands: [B,4C,H/2,W/2]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _validate(x)
        a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        # Orthonormal 2-D Haar basis (factor 1/2).
        return torch.cat(((a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2), dim=1)


class HaarIDWT(nn.Module):
    """Exact inverse of :class:`HaarDWT` for concatenated subbands."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] % 4:
            raise ValueError(f"Expected [B,4C,H,W], got {tuple(x.shape)}")
        ll, lh, hl, hh = x.chunk(4, dim=1)
        b, c, h, w = ll.shape
        out = x.new_empty((b, c, h * 2, w * 2))
        out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) / 2
        out[:, :, 0::2, 1::2] = (ll - lh + hl - hh) / 2
        out[:, :, 1::2, 0::2] = (ll + lh - hl - hh) / 2
        out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) / 2
        return out
