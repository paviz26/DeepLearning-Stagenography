"""Differentiable block-DCT utilities implemented entirely with PyTorch."""

import math
import torch
from torch import nn


def _dct_matrix(n: int = 8, device=None, dtype=None) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=dtype).view(-1, 1)
    x = torch.arange(n, device=device, dtype=dtype).view(1, -1)
    C = torch.cos(math.pi / n * (x + 0.5) * k)
    C[0] *= math.sqrt(1.0 / n)
    C[1:] *= math.sqrt(2.0 / n)
    return C


def make_dct_mask(coefficients, device=None, dtype=None) -> torch.Tensor:
    """Return a [1, 1, 8, 8] mask for selected DCT coefficient positions."""
    mask = torch.zeros(8, 8, device=device, dtype=dtype)
    for r, c in coefficients:
        if not (0 <= r < 8 and 0 <= c < 8):
            raise ValueError(f"Invalid DCT coefficient {(r, c)}")
        mask[r, c] = 1.0
    return mask.view(1, 1, 8, 8)


def _check_input(x: torch.Tensor):
    if x.ndim != 4:
        raise ValueError("Expected [B, C, H, W] tensor.")
    if x.shape[-2] % 8 or x.shape[-1] % 8:
        raise ValueError("Height and width must be divisible by 8.")


def block_dct(x: torch.Tensor) -> torch.Tensor:
    """Apply an orthonormal 8x8 DCT independently to every spatial block."""
    _check_input(x)
    B, C, H, W = x.shape
    Cmat = _dct_matrix(8, x.device, x.dtype)
    blocks = x.unfold(2, 8, 8).unfold(3, 8, 8)  # B,C,HB,WB,8,8
    blocks = blocks.contiguous()
    transformed = torch.einsum(
        "ij,bcxyjk,kl->bcxyil", Cmat, blocks, Cmat.transpose(0, 1)
    )
    # Unfold stores block rows/columns before within-block rows/columns.
    # Interleave those dimensions before flattening back to image layout.
    return transformed.permute(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)


def block_idct(X: torch.Tensor) -> torch.Tensor:
    """Apply the inverse orthonormal 8x8 DCT independently to every block."""
    _check_input(X)
    B, C, H, W = X.shape
    Cmat = _dct_matrix(8, X.device, X.dtype)
    blocks = X.unfold(2, 8, 8).unfold(3, 8, 8).contiguous()
    transformed = torch.einsum("ji,bcxyjk,kl->bcxyil", Cmat, blocks, Cmat)
    return transformed.permute(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)


class DCT8x8(nn.Module):
    """Standalone differentiable 8x8 block-DCT/IDCT module."""

    def __init__(self, coefficients):
        super().__init__()
        self.register_buffer("mask", make_dct_mask(coefficients, dtype=torch.float32))

    def dct(self, x):
        return block_dct(x)

    def idct(self, x):
        return block_idct(x)

    def forward(self, x):
        return self.dct(x), self.mask.to(device=x.device, dtype=x.dtype)
