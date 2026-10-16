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
from .dim import DenseInvertibleModule


class DenseJIN(nn.Module):
    def __init__(self, image_channels: int = 3, num_invertible_blocks: int = 8,
                 growth_rate: int = 32, num_layers: int = 5,
                 clamp: float = 1.0):
        super().__init__()
        self.image_channels = image_channels
        self.channel_sub = image_channels * 4  # after Haar DWT

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()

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
        """Return a normalized stego image and its DWT-domain latent."""
        x_cov = x_cov.clamp(0.0, 1.0)
        x_sec = x_sec.clamp(0.0, 1.0)
        X_cov = self.dwt(x_cov)
        X_sec = self.dwt(x_sec)

        X_ste, R = self.dim(X_cov, X_sec)

        x_ste = self.idwt(X_ste).clamp(0.0, 1.0)
        return x_ste, R

    # ------------------------------------------------------------------
    # Algorithm 2: Extraction
    # ------------------------------------------------------------------
    def extract(self, x_ste: torch.Tensor, z: torch.Tensor = None):
        """Recover cover and secret; ``z`` is a DWT-domain latent.

        Omitting ``z`` uses the fixed zero latent trained by default.
        """
        x_ste = x_ste.clamp(0.0, 1.0)
        X_ste = self.dwt(x_ste)
        if z is None:
            Z = torch.zeros_like(X_ste)
        else:
            Z = z.to(device=x_ste.device, dtype=x_ste.dtype)
            if Z.shape != X_ste.shape:
                raise ValueError(
                    f"latent must have DWT shape {tuple(X_ste.shape)}, "
                    f"got {tuple(Z.shape)}"
                )

        X_cov_rev, X_sec_rev = self.dim.inverse(X_ste, Z)

        x_cov_rev = self.idwt(X_cov_rev).clamp(0.0, 1.0)
        x_sec_rev = self.idwt(X_sec_rev).clamp(0.0, 1.0)
        return x_cov_rev, x_sec_rev

    def forward(self, x_cov: torch.Tensor, x_sec: torch.Tensor):
        """Convenience full round-trip (embed then immediately extract),
        used only for smoke-testing the model; training calls embed()/
        extract() explicitly, see train.py."""
        x_ste, r = self.embed(x_cov, x_sec)
        x_cov_rev, x_sec_rev = self.extract(x_ste)
        return x_ste, r, x_cov_rev, x_sec_rev
