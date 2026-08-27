import torch
from torch import nn


class _ConvPair(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                                 nn.Conv2d(out_c, out_c, 3, padding=1), nn.LeakyReLU(0.2, inplace=True))

    def forward(self, x): return self.net(x)


class NIUM(nn.Module):
    """Modified four-down/four-up U-Net used only by embedding (Fig. 4)."""

    def __init__(self, in_channels: int, out_channels: int, base: int = 32):
        super().__init__()
        widths = [base, base * 2, base * 4, base * 8, base * 16]
        self.down = nn.ModuleList(
            [_ConvPair(in_channels, widths[0])] + [_ConvPair(widths[i - 1], widths[i]) for i in range(1, 5)])
        self.pool = nn.MaxPool2d(2)
        self.uptrans = nn.ModuleList(
            [nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2) for i in range(4, 0, -1)])
        self.up = nn.ModuleList([_ConvPair(widths[i - 1] * 2, widths[i - 1]) for i in range(4, 0, -1)])
        self.out = nn.Conv2d(base, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError("NIUM needs wavelet spatial dimensions divisible by 16 (input image divisible by 32).")
        skips = []
        for i, block in enumerate(self.down):
            x = block(x);
            skips.append(x)
            if i < 4: x = self.pool(x)
        for trans, block, skip in zip(self.uptrans, self.up, reversed(skips[:-1])):
            x = trans(x)
            x = block(torch.cat([x, skip], dim=1))
        return self.out(x)
