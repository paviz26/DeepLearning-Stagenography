"""
csm.py
=======
Channel Squeeze Module (CSM). The paper states the CSM's job is simply
"to adjust the channel count" of the densely-fused features before they
are consumed by the final invertible block of the DIM (Section III-A,
Eq. 9 / Fig. 1). We implement it as a lightweight 1x1-convolution channel
projector, which is the standard, parameter-efficient way of adjusting
channel counts without altering the spatial resolution.
"""

import torch
import torch.nn as nn


class ChannelSqueezeModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
