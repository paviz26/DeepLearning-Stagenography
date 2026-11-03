"""
dense_block.py
===============
The "dense block" of Fig. 3 / Table II. It is the concrete implementation
used for each of the four arbitrary functions delta(.), phi(.), rho(.),
theta(.) that appear in the affine-coupling transform of an invertible
block (Eq. 11-14).

Table II (channel_in = 12, i.e. an RGB image after Haar DWT):
    input   : 12 x 64 x 64
    Conv1   : in=12            -> out=32   (3x3, pad=1)
    Conv2   : in=12+32=44      -> out=32   (3x3, pad=1)
    Conv3   : in=12+64=76      -> out=32   (3x3, pad=1)
    Conv4   : in=12+96=108     -> out=32   (3x3, pad=1)
    Conv5   : in=12+128=140    -> out=12   (3x3, pad=1)   <- output

Every layer inside the block receives the concatenation of the block
input with the outputs of every previous layer (Eq. 15), and all but the
last layer are followed by LeakyReLU (paper: "we process using the
LeakyReLU activation function"). The last layer has no activation because
its output feeds directly into the affine-coupling exponent / bias.
"""

import torch
import torch.nn as nn


class DenseBlock(nn.Module):
    def __init__(self, channel_in: int, growth_rate: int = 32,
                 num_layers: int = 5, channel_out: int = None):
        super().__init__()
        channel_out = channel_out or channel_in
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_c = channel_in + i * growth_rate
            out_c = growth_rate if i < num_layers - 1 else channel_out
            self.layers.append(nn.Conv2d(in_c, out_c, kernel_size=3,
                                          padding=1, bias=True))
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Zero-init the last conv so the invertible block starts close to
        # the identity transform -> stabilises early training (standard
        # practice for affine-coupling INNs).
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        out = x
        for i, layer in enumerate(self.layers):
            out = layer(torch.cat(feats, dim=1))
            if i < self.num_layers - 1:
                out = self.act(out)
            feats.append(out)
        return out
