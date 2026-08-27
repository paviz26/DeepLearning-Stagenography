import torch
from torch import nn


class DenseBlock(nn.Module):
    """Dense convolution stack used by the four affine-coupling functions."""

    def __init__(self, in_channels: int, out_channels: int, growth: int = 32, layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        channels = in_channels
        for _ in range(layers):
            self.layers.append(
                nn.Sequential(nn.Conv2d(channels, growth, 3, padding=1), nn.LeakyReLU(0.2, inplace=True)))
            channels += growth
        self.out = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return self.out(torch.cat(features, dim=1))
