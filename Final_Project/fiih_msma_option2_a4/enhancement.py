"""Receiver-side enhancement modules; these are outside the exact invertible core."""
import torch.nn as nn

class ResidualEnhancer(nn.Module):
    def __init__(self, width=32, depth=4):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.LeakyReLU(0.2, inplace=False)]
        for _ in range(max(1, depth - 2)):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2, inplace=False)]
        final = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(final.weight); nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return x + self.net(x)
