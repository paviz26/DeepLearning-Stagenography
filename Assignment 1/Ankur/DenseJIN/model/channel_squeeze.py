import torch
from torch import nn


class ChannelSqueeze(nn.Module):
    """CSM from Fig. 1: squeeze DIM output to two wavelet branches and copy it back.

    The last DIM block has ``num_blocks`` concatenated [cover, secret]
    representations. CSM maps that 8C*num_blocks tensor to the 8C tensor
    required for the stego and discarded-information branches. During
    extraction its copy operation restores the input width of I_n^{-1}.
    """
    def __init__(self, branch_channels: int, num_blocks: int):
        super().__init__()
        self.branch_channels, self.num_blocks = branch_channels, num_blocks
        self.squeeze = nn.Conv2d(2 * branch_channels * num_blocks, 2 * branch_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = 2 * self.branch_channels * self.num_blocks
        if x.shape[1] != expected:
            raise ValueError(f"CSM expected {expected} channels, got {x.shape[1]}")
        return self.squeeze(x)

    def copy(self, stego_wavelet: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        if stego_wavelet.shape != auxiliary.shape:
            raise ValueError("Stego and auxiliary wavelet tensors must match for CSM copy.")
        pair = torch.cat([stego_wavelet, auxiliary], dim=1)
        return pair.repeat(1, self.num_blocks, 1, 1)
