"""A reversible series of affine-coupling blocks.

Every operation in ``forward`` has a matching operation in ``inverse``.
The previous dense CSM fusion compressed 192 channels to 24 and therefore
could not be undone by applying the block inverses in series.
"""

import torch
import torch.nn as nn

from .invertible_block import InvertibleBlock


class DenseInvertibleModule(nn.Module):
    def __init__(self, channel_sub: int, num_blocks: int = 8,
                 growth_rate: int = 32, num_layers: int = 5,
                 clamp: float = 1.0):
        """
        channel_sub: number of channels of ONE branch (cover or secret)
                     after the Haar DWT, i.e. 4 * image_channels.
        """
        super().__init__()
        self.n = num_blocks
        self.channel_sub = channel_sub

        self.blocks = nn.ModuleList([
            InvertibleBlock(channel_sub, growth_rate, num_layers, clamp)
            for _ in range(num_blocks)
        ])

    def forward(self, x_cov: torch.Tensor, x_sec: torch.Tensor):
        g_c, g_s = x_cov, x_sec
        for block in self.blocks:
            g_c, g_s = block(g_c, g_s)
        return g_c, g_s

    def inverse(self, x_ste: torch.Tensor, z: torch.Tensor):
        g_c, g_s = x_ste, z
        g_c, g_s = self.blocks[-1].inverse(g_c, g_s)
        for k in range(self.n - 2, -1, -1):
            g_c, g_s = self.blocks[k].inverse(g_c, g_s)
        return g_c, g_s
