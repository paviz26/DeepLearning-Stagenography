"""Optional pre/post enhancers used by MDF-FIIH."""
import torch
import torch.nn as nn


class Enhancer(nn.Module):
    """Lightweight residual RGB enhancer."""
    def __init__(self, c: int = 3, width: int = 32, depth: int = 4):
        super().__init__()
        layers = [nn.Conv2d(c, width, 3, 1, 1), nn.LeakyReLU(0.2)]
        for _ in range(max(0, depth - 2)):
            layers.append(nn.Conv2d(width, width, 3, 1, 1))
            layers.append(nn.LeakyReLU(0.2))
        layers.append(nn.Conv2d(width, c, 3, 1, 1))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
