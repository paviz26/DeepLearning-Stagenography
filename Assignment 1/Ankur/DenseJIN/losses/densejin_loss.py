"""DenseJIN loss function — Equation (20) of the paper.

L_total = lambda_emb * L_emb + lambda_ext * L_ext + lambda_freq * L_freq

Where:
    L_emb (Eq. 17):  l(cover, stego)                    — embedding fidelity
    L_ext (Eq. 18):  E_z[l(secret, recovered_secret)]    — extraction fidelity
    L_freq (Eq. 19): l(H(cover)_LL, H(stego)_LL)        — low-frequency wavelet

Paper defaults: lambda_emb=10, lambda_ext=1, lambda_freq=10
"""
import torch
import torch.nn.functional as F
from torch import nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from DenseJIN.model.dwt import HaarDWT
except ImportError:
    from model.dwt import HaarDWT


class DenseJINLoss(nn.Module):
    """Paper objective: embedding + extraction + low-frequency Haar loss.

    [PAPER] Loss weights: lambda_emb=10, lambda_ext=1, lambda_freq=10
    [IMPL] Distance metric: configurable (L1 default, paper-unspecified)
    """

    def __init__(self, lambda_emb=10., lambda_ext=1., lambda_freq=10.,
                 distance="l1"):
        super().__init__()
        if distance not in {"l1", "l2"}:
            raise ValueError("distance must be 'l1' or 'l2'")
        self.lambda_emb = lambda_emb
        self.lambda_ext = lambda_ext
        self.lambda_freq = lambda_freq
        self.distance = distance
        self.dwt = HaarDWT()

    def _dist(self, x, y):
        """Compute distance between tensors."""
        if self.distance == "l1":
            return F.l1_loss(x, y)
        else:
            return F.mse_loss(x, y)

    def forward(self, cover, secret, stego, recovered_secret):
        """Compute total loss.

        Args:
            cover: [B, 3, H, W] original cover image
            secret: [B, 3, H, W] original secret image
            stego: [B, 3, H, W] generated stego image
            recovered_secret: [B, 3, H, W] recovered secret image

        Returns:
            (total_loss, dict of individual losses)
        """
        # Eq. (17): Embedding loss - stego should look like cover
        embedding = self._dist(stego, cover)

        # Eq. (18): Extraction loss - recovered should match secret
        extraction = self._dist(recovered_secret, secret)

        # Eq. (19): Low-frequency wavelet loss - LL subbands should match
        # DWT produces [B, 4C, H/2, W/2], LL is the first C channels
        channels = cover.shape[1]  # 3 for RGB
        cover_ll = self.dwt(cover)[:, :channels]     # [B, 3, H/2, W/2]
        stego_ll = self.dwt(stego)[:, :channels]     # [B, 3, H/2, W/2]
        frequency = self._dist(stego_ll, cover_ll)

        # Eq. (20): Total loss
        total = (
            self.lambda_emb * embedding
            + self.lambda_ext * extraction
            + self.lambda_freq * frequency
        )

        parts = {
            "total_loss": total.detach(),
            "embedding_loss": embedding.detach(),
            "extraction_loss": extraction.detach(),
            "low_frequency_loss": frequency.detach(),
        }
        return total, parts
