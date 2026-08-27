import torch
from torch import nn
from .invertible_block import AffineCouplingBlock


class DenseInvertibleModule(nn.Module):
    """DIM exactly following equations (8)-(10).

    I_1 ... I_(n-1) are conventional serial affine blocks. The final I_n
    receives ``[X_IB^1, ..., X_IB^(n-1), X_NIUM]``. In the reverse direction
    I_n^{-1} is followed by the serial I_(n-1)^{-1}, ..., I_1^{-1}; NIUM is
    intentionally absent.
    """

    def __init__(self, channels, blocks=8, growth=32, layers=4, clamp=1.0):
        super().__init__()
        if blocks < 2: raise ValueError("DenseJIN DIM requires at least two invertible blocks.")
        self.channels, self.num_blocks = channels, blocks
        self.serial = nn.ModuleList([AffineCouplingBlock(channels, growth, layers, clamp) for _ in range(blocks - 1)])
        # I_n sees n concatenated [cover, secret] tensors and therefore has
        # n*channels channels in each affine-coupling branch.
        self.final = AffineCouplingBlock(channels * blocks, growth, layers, clamp)

    def forward(self, cover: torch.Tensor, secret: torch.Tensor, nium_features: torch.Tensor) -> torch.Tensor:
        if nium_features.shape[1] != 2 * self.channels:
            raise ValueError(f"NIUM must return {2 * self.channels} channels, got {nium_features.shape[1]}")
        history = []
        for block in self.serial:
            cover, secret = block(cover, secret)
            history.append(torch.cat([cover, secret], dim=1))
        final_input = torch.cat([*history, nium_features], dim=1)
        final_cover, final_secret = final_input.chunk(2, dim=1)
        final_cover, final_secret = self.final(final_cover, final_secret)
        return torch.cat([final_cover, final_secret], dim=1)

    def inverse(self, copied: torch.Tensor):
        expected = self.num_blocks * 2 * self.channels
        if copied.shape[1] != expected:
            raise ValueError(f"DIM inverse expected {expected} channels, got {copied.shape[1]}")
        cover, secret = copied.chunk(2, dim=1)
        recovered = torch.cat(self.final.inverse(cover, secret), dim=1)
        # Equation (10): only the final pre-I_n representation is passed to
        # I_(n-1)^-1; the other densely concatenated forward features and NIUM
        # are not part of backward computation.
        serial_state = recovered.chunk(self.num_blocks, dim=1)[self.num_blocks - 2]
        cover, secret = serial_state.chunk(2, dim=1)
        for block in reversed(self.serial):
            cover, secret = block.inverse(cover, secret)
        return cover, secret
