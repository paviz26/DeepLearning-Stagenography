import torch
import torch.nn.functional as F
from torch import nn
from DenseJIN.model.dwt import HaarDWT


class DenseJINLoss(nn.Module):
    """Paper objective: embedding + extraction + low-frequency Haar loss."""

    def __init__(self, lambda_emb=10., lambda_ext=1., lambda_freq=10., distance="l1"):
        super().__init__()
        if distance not in {"l1", "l2"}: raise ValueError("distance must be 'l1' or 'l2'")
        self.lambda_emb, self.lambda_ext, self.lambda_freq = lambda_emb, lambda_ext, lambda_freq
        self.distance, self.dwt = distance, HaarDWT()

    def _distance(self, x, y): return F.l1_loss(x, y) if self.distance == "l1" else F.mse_loss(x, y)

    def forward(self, cover, secret, stego, recovered_secret):
        embedding = self._distance(stego, cover)
        extraction = self._distance(recovered_secret, secret)
        channels = cover.shape[1]
        frequency = self._distance(self.dwt(stego)[:, :channels], self.dwt(cover)[:, :channels])
        total = self.lambda_emb * embedding + self.lambda_ext * extraction + self.lambda_freq * frequency
        return total, {"total_loss": total.detach(), "embedding_loss": embedding.detach(),
                       "extraction_loss": extraction.detach(), "low_frequency_loss": frequency.detach()}
