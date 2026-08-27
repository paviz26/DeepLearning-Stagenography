import torch
from torch import nn
from .dense_block import DenseBlock


class AffineCouplingBlock(nn.Module):
    """Two-branch affine coupling, equations (11)-(14)-style.

    δ, φ, ρ, θ are independent DenseBlocks. Sigmoid-bounded log-scales avoid
    exponential overflow while retaining an analytic inverse.
    """

    def __init__(self, channels: int, growth: int = 32, layers: int = 4, clamp: float = 1.0):
        super().__init__()
        self.clamp = clamp
        self.delta = DenseBlock(channels, channels, growth, layers)
        self.phi = DenseBlock(channels, channels, growth, layers)
        self.rho = DenseBlock(channels, channels, growth, layers)
        self.theta = DenseBlock(channels, channels, growth, layers)

    def _scale(self, x: torch.Tensor, fn: nn.Module) -> torch.Tensor:
        return self.clamp * (2.0 * torch.sigmoid(fn(x)) - 1.0)

    def forward(self, cover: torch.Tensor, secret: torch.Tensor):
        if cover.shape != secret.shape:
            raise ValueError(f"Coupling branches must match, got {cover.shape} and {secret.shape}")
        cover_out = cover * torch.exp(self._scale(secret, self.delta)) + self.phi(secret)
        secret_out = secret * torch.exp(self._scale(cover_out, self.rho)) + self.theta(cover_out)
        return cover_out, secret_out

    def inverse(self, cover_out: torch.Tensor, secret_out: torch.Tensor):
        secret = (secret_out - self.theta(cover_out)) * torch.exp(-self._scale(cover_out, self.rho))
        cover = (cover_out - self.phi(secret)) * torch.exp(-self._scale(secret, self.delta))
        return cover, secret
