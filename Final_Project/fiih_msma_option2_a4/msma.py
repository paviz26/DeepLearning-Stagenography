"""Multi-Scale Median Attention (MSMA), adapted from Paper 15."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def channel_shuffle(x, groups=4):
    b, c, h, w = x.shape
    groups = min(int(groups), c)
    while c % groups:
        groups -= 1
    return x.reshape(b, groups, c // groups, h, w).transpose(1, 2).contiguous().reshape(b, c, h, w)

class MSMA(nn.Module):
    def __init__(self, channels, reduction=16, shuffle_groups=4, spatial_kernels=(5, 7, 11)):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=False),
                                 nn.Conv2d(hidden, channels, 1))
        self.shuffle_groups = shuffle_groups
        self.base = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.spatial = nn.ModuleList()
        for k in spatial_kernels:
            if k == 5:
                self.spatial.append(nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False))
            elif k in (7, 11):
                self.spatial.append(nn.Conv2d(channels, channels, (1, k), padding=(0, k//2), groups=channels, bias=False))
            else:
                raise ValueError("MSMA kernels must be selected from 5, 7, 11")
        self.project = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        med = x.flatten(2).median(dim=-1).values[..., None, None]
        channel = torch.sigmoid(self.mlp(avg)) + torch.sigmoid(self.mlp(mx)) + torch.sigmoid(self.mlp(med))
        y = channel_shuffle(channel * x, self.shuffle_groups)
        base = self.base(y)
        multi = sum(conv(base) for conv in self.spatial)
        spatial = torch.sigmoid(self.project(multi))
        return y * spatial
