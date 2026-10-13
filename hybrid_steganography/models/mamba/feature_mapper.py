import torch.nn as nn

from .mamba_block import MambaBlock


# -------------------------------------------------------------------
# Feature mapper for the Mamba-inspired stage.
# This block refines the fused cover-secret representation before the
# stego head is created. It is needed because the encoder alone produces
# a strong shared feature map, but the spatial correlations still need
# a stronger mixing stage to stabilize the hidden information and improve
# robustness under attack.
# -------------------------------------------------------------------
class FeatureMapper(nn.Module):

    def __init__(self, channels, num_blocks=2, spatial_reduction=1):
        super().__init__()
        self.blocks = nn.ModuleList([
            MambaBlock(channels, spatial_reduction=spatial_reduction)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x
