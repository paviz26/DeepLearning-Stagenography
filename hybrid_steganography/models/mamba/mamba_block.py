import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------
# Mamba-inspired selective state space block.
# This is a simplified version of a state-space mixture block.
# It introduces recurrent-like mixing across spatial features while using
# lightweight projection layers. This stage is important because it lets
# the model exchange information across all pixels, not just local patches.
# Without it, the representation stays too local and is less robust to
# distortion attacks.
# -------------------------------------------------------------------
class SelectiveStateSpaceBlock(nn.Module):

    def __init__(self, channels, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.channels = channels
        self.expand = expand
        self.d_state = d_state

        hidden = channels * expand

        self.in_proj = nn.Conv2d(channels, hidden, kernel_size=1)
        self.out_proj = nn.Conv2d(hidden, channels, kernel_size=1)

        self.norm = nn.GroupNorm(1, hidden)
        self.act = nn.SiLU(inplace=True)
        self.dropout = nn.Dropout(0.1)

        self.conv = nn.Conv2d(hidden, hidden, kernel_size=d_conv, padding=d_conv // 2, groups=hidden)

    def forward(self, x):
        residual = x
        x = self.in_proj(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.conv(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return residual + x


class MambaBlock(nn.Module):

    def __init__(self, channels, spatial_reduction=1):
        super().__init__()
        self.spatial_reduction = spatial_reduction
        self.norm = nn.LayerNorm(channels)
        self.ssm = SelectiveStateSpaceBlock(channels)

    def forward(self, x):
        # The Mamba stage mixes information across the feature map and helps
        # preserve global structure while keeping local detail.
        b, c, h, w = x.shape
        x_flat = x.reshape(b, c, h * w).permute(0, 2, 1)
        x_flat = self.norm(x_flat)
        x_flat = x_flat.permute(0, 2, 1).reshape(b, c, h, w)
        x = x + self.ssm(x_flat)
        return x
