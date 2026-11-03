"""
invertible_block.py
====================
One invertible block of the Dense Invertible Module (DIM), Fig. 2 /
Eq. (11)-(14).

Forward (embedding direction):
    g_c^{k+1} = g_c^k  (*)  exp( alpha( delta(g_s^k) ) )  +  phi(g_s^k)
    g_s^{k+1} = g_s^k  (*)  exp( alpha( rho(g_c^{k+1}) ) )  +  theta(g_c^{k+1})

Backward (extraction direction) -- shares the SAME delta/phi/rho/theta
weights as the forward pass (paper: "uses the identical network
structure and parameters as the forward process"):
    g_s^k = ( g_s^{k+1} - theta(g_c^{k+1}) ) (*) exp( -alpha( rho(g_c^{k+1}) ) )
    g_c^k = ( g_c^{k+1} - phi(g_s^k) )       (*) exp( -alpha( delta(g_s^k) ) )

where (*) is the Hadamard product and `alpha` is the clamp factor
("obtained by multiplying by a sigmoid function").
"""

import torch
import torch.nn as nn

from .dense_block import DenseBlock


class InvertibleBlock(nn.Module):
    def __init__(self, channel_in: int, growth_rate: int = 32,
                 num_layers: int = 5, clamp: float = 1.0):
        super().__init__()
        self.clamp = clamp

        self.delta = DenseBlock(channel_in, growth_rate, num_layers)
        self.phi = DenseBlock(channel_in, growth_rate, num_layers)
        self.rho = DenseBlock(channel_in, growth_rate, num_layers)
        self.theta = DenseBlock(channel_in, growth_rate, num_layers)

    def _alpha(self, x: torch.Tensor) -> torch.Tensor:
        # clamp factor obtained via a sigmoid, mapped to (-clamp, clamp)
        return self.clamp * (torch.sigmoid(x) * 2 - 1)

    def forward(self, g_c: torch.Tensor, g_s: torch.Tensor):
        """Eq. (11)-(12): embedding direction."""
        g_c1 = g_c * torch.exp(self._alpha(self.delta(g_s))) + self.phi(g_s)
        g_s1 = g_s * torch.exp(self._alpha(self.rho(g_c1))) + self.theta(g_c1)
        return g_c1, g_s1

    def inverse(self, g_c1: torch.Tensor, g_s1: torch.Tensor):
        """Eq. (13)-(14): extraction direction."""
        g_s = (g_s1 - self.theta(g_c1)) * torch.exp(-self._alpha(self.rho(g_c1)))
        g_c = (g_c1 - self.phi(g_s)) * torch.exp(-self._alpha(self.delta(g_s)))
        return g_c, g_s
