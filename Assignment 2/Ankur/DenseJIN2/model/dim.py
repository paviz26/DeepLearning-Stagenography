"""
dim.py
=======
Dense Invertible Module (DIM), Section III-C.

Forward (Eq. 8-9): the first n-1 invertible blocks are chained in simple
series. The n-th (last) block is DENSELY connected: its input is built
by concatenating the outputs of *all* previous n-1 blocks together with
the output of the NIUM, then squeezed back down to the block's native
channel width by the Channel Squeeze Module (CSM):

    X_IB^k  = IB_k( X_IB^{k-1} ),                         k = 1 .. n-1
    X_IB^n  = IB_n( CSM([X_IB^1, ..., X_IB^{n-1}, X_NIUM]) )

Backward (Eq. 10): a plain sequential inverse, one block at a time, with
NO dense concatenation ("in the backward process, we only concatenate
the individual invertible blocks and the NIUM is not involved in the
computation" — the dense fusion is a forward-only mechanism; extraction
simply inverts each block's affine coupling using its shared weights,
exactly as in Algorithm 2 / Eq. 3, which calls the whole DIM+CSM system
as a single black box I_Phi^{-1}(X_ste, Z)):

    X_IB^{k-1} = IB_k^{-1}( X_IB^k ),                     k = n .. 1
"""

import torch
import torch.nn as nn

from .invertible_block import InvertibleBlock
from .csm import ChannelSqueezeModule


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

        # Dense fusion feeding the LAST block: concatenation of the
        # (cover,secret) pair produced by each of the first n-1 blocks
        # (2*channel_sub each) plus the NIUM output (2*channel_sub).
        fused_channels = (self.n - 1) * (2 * channel_sub) + 2 * channel_sub
        self.csm = ChannelSqueezeModule(fused_channels, 2 * channel_sub)

    def forward(self, x_cov: torch.Tensor, x_sec: torch.Tensor,
                x_niun: torch.Tensor):
        g_c, g_s = x_cov, x_sec
        intermediate = []

        for k in range(self.n - 1):
            g_c, g_s = self.blocks[k](g_c, g_s)
            intermediate.append(torch.cat([g_c, g_s], dim=1))

        fused = torch.cat(intermediate + [x_niun], dim=1)
        squeezed = self.csm(fused)
        g_c_in, g_s_in = torch.split(squeezed, self.channel_sub, dim=1)

        g_c_out, g_s_out = self.blocks[-1](g_c_in, g_s_in)
        return g_c_out, g_s_out

    def inverse(self, x_ste: torch.Tensor, z: torch.Tensor):
        g_c, g_s = x_ste, z
        g_c, g_s = self.blocks[-1].inverse(g_c, g_s)
        for k in range(self.n - 2, -1, -1):
            g_c, g_s = self.blocks[k].inverse(g_c, g_s)
        return g_c, g_s
