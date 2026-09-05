import torch
from torch import nn


class ChannelSqueeze(nn.Module):
    """CSM from Fig. 1: squeeze DIM output to two wavelet branches and expand it back.

    Forward (embedding):
        DIM final output  [B, 2*n*ch, H/2, W/2]
        → learned 1×1 conv squeeze →
        [B, 2*ch, H/2, W/2]  (stego_wavelet || discarded)

    Inverse / copy (extraction):
        [stego_wavelet || auxiliary_z]  [B, 2*ch, H/2, W/2]
        → learned 1×1 conv expand →
        [B, 2*n*ch, H/2, W/2]  (fed into DIM final block inverse)

    A naive channel-repeat is NOT a valid inverse of the learned squeeze
    convolution, so ``copy`` uses a paired learned expansion convolution
    that is jointly trained with ``squeeze``.
    """

    def __init__(self, branch_channels: int, num_blocks: int):
        super().__init__()
        self.branch_channels = branch_channels
        self.num_blocks = num_blocks
        in_ch  = 2 * branch_channels * num_blocks  # wide  (e.g. 2*12*8 = 192)
        out_ch = 2 * branch_channels               # narrow (e.g. 2*12  =  24)
        # Embedding: wide → narrow (learned projection)
        self.squeeze = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        # Extraction: narrow → wide (paired learned projection)
        self.expand  = nn.Conv2d(out_ch, in_ch, kernel_size=1)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Squeeze DIM output channels (embedding path)."""
        expected = 2 * self.branch_channels * self.num_blocks
        if x.shape[1] != expected:
            raise ValueError(f"CSM squeeze expected {expected} channels, got {x.shape[1]}")
        return self.squeeze(x)

    # ------------------------------------------------------------------
    def copy(self, stego_wavelet: torch.Tensor,
             auxiliary: torch.Tensor) -> torch.Tensor:
        """Expand stego wavelet + auxiliary z to wide channel space (extraction path).

        Args:
            stego_wavelet: [B, ch, H/2, W/2]   stego wavelet subband
            auxiliary:     [B, ch, H/2, W/2]   Gaussian auxiliary variable z

        Returns:
            [B, 2*n*ch, H/2, W/2]  — input for DIM final block inverse
        """
        if stego_wavelet.shape != auxiliary.shape:
            raise ValueError(
                "Stego wavelet and auxiliary tensor must have identical shapes for CSM expand."
            )
        # Concatenate to form the narrow (2*ch) tensor, then project to wide space.
        pair = torch.cat([stego_wavelet, auxiliary], dim=1)  # [B, 2*ch, H/2, W/2]
        return self.expand(pair)                              # [B, 2*n*ch, H/2, W/2]
