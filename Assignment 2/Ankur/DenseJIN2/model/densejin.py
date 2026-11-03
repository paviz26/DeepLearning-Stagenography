"""
densejin.py
============
Top level DenseJIN model (Section III-A, Fig. 1, Algorithms 1 & 2).

embed(x_cov, x_sec)        -> x_ste, r     (Eq. 2, Algorithm 1)
extract(x_ste, z=None)     -> x_cov_rev, x_sec_rev   (Eq. 3, Algorithm 2)
"""

import torch
import torch.nn as nn

from .dwt import HaarDWT, HaarIDWT
from .unet import NIUM
from .dim import DenseInvertibleModule


class DenseJIN(nn.Module):
    def __init__(self, image_channels: int = 3, num_invertible_blocks: int = 8,
                 growth_rate: int = 32, num_layers: int = 5, clamp: float = 1.0,
                 unet_base_channels: int = 64):
        super().__init__()
        self.image_channels = image_channels
        self.channel_sub = image_channels * 4  # after Haar DWT

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()

        self.nium = NIUM(in_channels=2 * self.channel_sub,
                          base_channels=unet_base_channels)

        self.dim = DenseInvertibleModule(
            channel_sub=self.channel_sub,
            num_blocks=num_invertible_blocks,
            growth_rate=growth_rate,
            num_layers=num_layers,
            clamp=clamp,
        )

    # ------------------------------------------------------------------
    # Algorithm 1: Embedding
    # ------------------------------------------------------------------
    def embed(self, x_cov: torch.Tensor, x_sec: torch.Tensor):
        X_cov = self.dwt(x_cov)
        X_sec = self.dwt(x_sec)

        X_NIUM = self.nium(X_cov, X_sec)          # Eq. 16, NIUM(Xcov,Xsec)
        X_ste, R = self.dim(X_cov, X_sec, X_NIUM)  # Eq. 8-9

        x_ste = self.idwt(X_ste)
        r = self.idwt(R)
        return x_ste, r

    # ------------------------------------------------------------------
    # Algorithm 2: Extraction
    # ------------------------------------------------------------------
    def extract(self, x_ste: torch.Tensor, z: torch.Tensor = None):
        if z is None:
            z = torch.randn(x_ste.shape[0], self.image_channels,
                             x_ste.shape[2], x_ste.shape[3],
                             device=x_ste.device, dtype=x_ste.dtype)

        X_ste = self.dwt(x_ste)
        Z = self.dwt(z)

        X_cov_rev, X_sec_rev = self.dim.inverse(X_ste, Z)  # Eq. 10 / Eq. 3

        x_cov_rev = self.idwt(X_cov_rev)
        x_sec_rev = self.idwt(X_sec_rev)
        return x_cov_rev, x_sec_rev

    def forward(self, x_cov: torch.Tensor, x_sec: torch.Tensor):
        """Convenience full round-trip (embed then immediately extract),
        used only for smoke-testing the model; training calls embed()/
        extract() explicitly, see train.py."""
        x_ste, r = self.embed(x_cov, x_sec)
        x_cov_rev, x_sec_rev = self.extract(x_ste)
        return x_ste, r, x_cov_rev, x_sec_rev
