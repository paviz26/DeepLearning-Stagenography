import torch
from torch import nn
from .invertible_block import AffineCouplingBlock


class DenseInvertibleModule(nn.Module):
    """DIM following equations (8)-(10) of the DenseJIN paper.

    I_1 ... I_(n-1) are conventional serial affine coupling blocks. The final
    block I_n receives the dense concatenation of all prior outputs plus the
    NIUM features, split into semantically consistent cover and secret branches:

        cover_branch  = [b1_cover || b2_cover || ... || b(n-1)_cover || nium_cover]
        secret_branch = [b1_secret || ... || b(n-1)_secret || nium_secret]

    In the reverse direction I_n^{-1} is applied first, the last serial block's
    output is extracted by slicing the correct channel range, and then the serial
    chain I_(n-1)^{-1}, ..., I_1^{-1} is applied. NIUM is not involved in the
    backward pass.
    """

    def __init__(self, channels, blocks=8, growth=32, layers=4, clamp=1.0):
        super().__init__()
        if blocks < 2:
            raise ValueError("DenseJIN DIM requires at least two invertible blocks.")
        self.channels, self.num_blocks = channels, blocks
        # Serial blocks 1 .. n-1: each operates on `channels` per branch.
        self.serial = nn.ModuleList(
            [AffineCouplingBlock(channels, growth, layers, clamp) for _ in range(blocks - 1)]
        )
        # Final block I_n: each branch is n*channels wide (e.g. 8*12=96 for RGB).
        self.final = AffineCouplingBlock(channels * blocks, growth, layers, clamp)

    # ------------------------------------------------------------------
    # Forward (embedding) — Eq. (8) and (9)
    # ------------------------------------------------------------------
    def forward(self, cover: torch.Tensor, secret: torch.Tensor,
                nium_features: torch.Tensor) -> torch.Tensor:
        """Run the dense-connection forward pass.

        Args:
            cover:         [B, ch, H/2, W/2]  cover wavelet branch
            secret:        [B, ch, H/2, W/2]  secret wavelet branch
            nium_features: [B, 2*ch, H/2, W/2]  NIUM output (cover+secret side)

        Returns:
            [B, 2*n*ch, H/2, W/2]  — concatenated final cover/secret branches
        """
        if nium_features.shape[1] != 2 * self.channels:
            raise ValueError(
                f"NIUM must return {2 * self.channels} channels, got {nium_features.shape[1]}"
            )

        # --- Eq. (8): run serial blocks 1 .. n-1 ---
        # Track cover and secret outputs separately so we can build semantically
        # meaningful cover_branch and secret_branch for the final block.
        cover_history = []   # each entry: [B, ch, H/2, W/2]
        secret_history = []  # each entry: [B, ch, H/2, W/2]
        for block in self.serial:
            cover, secret = block(cover, secret)
            cover_history.append(cover)
            secret_history.append(secret)

        # --- Eq. (9): build final block input ---
        # Split NIUM output into a cover-side and secret-side contribution.
        nium_cover, nium_secret = nium_features.chunk(2, dim=1)
        cover_history.append(nium_cover)
        secret_history.append(nium_secret)

        # Each branch: n chunks × ch channels = n*ch (e.g. 8*12=96 for RGB).
        final_cover_in  = torch.cat(cover_history,  dim=1)  # [B, n*ch, H/2, W/2]
        final_secret_in = torch.cat(secret_history, dim=1)  # [B, n*ch, H/2, W/2]

        final_cover, final_secret = self.final(final_cover_in, final_secret_in)
        # Output layout: [cover_branch || secret_branch] = [B, 2*n*ch, H/2, W/2]
        return torch.cat([final_cover, final_secret], dim=1)

    # ------------------------------------------------------------------
    # Inverse (extraction) — Eq. (10)
    # ------------------------------------------------------------------
    def inverse(self, copied: torch.Tensor):
        """Run the sequential backward pass.

        Args:
            copied: [B, 2*n*ch, H/2, W/2]  output of the CSM expand operation

        Returns:
            (cover, secret)  each [B, ch, H/2, W/2]
        """
        expected = self.num_blocks * 2 * self.channels
        if copied.shape[1] != expected:
            raise ValueError(f"DIM inverse expected {expected} channels, got {copied.shape[1]}")

        # Split back into the two n*ch branches that self.final produced.
        cover_branch, secret_branch = copied.chunk(2, dim=1)  # each [B, n*ch, H/2, W/2]

        # --- Invert the final block I_n^{-1} ---
        # Ideally recovers:
        #   recovered_cover  ≈ [b1_c || b2_c || ... || b(n-1)_c || nium_c]
        #   recovered_secret ≈ [b1_s || ... || b(n-1)_s || nium_s]
        recovered_cover, recovered_secret = self.final.inverse(cover_branch, secret_branch)

        # --- Eq. (10): extract the last serial block's output ---
        # Each recovered branch has layout:
        #   [ slot_0 | slot_1 | ... | slot_{n-2} | slot_{n-1}(nium) ]
        # where each slot is self.channels wide.
        # slot_{n-2} (0-based index n-2) is the output of serial block n-1,
        # i.e. the input to the final block's dense concat that came from the
        # last serial block — exactly what we need to start the serial inverse chain.
        ch = self.channels
        last_serial_idx = self.num_blocks - 2          # = n-2 (0-based)
        lo, hi = last_serial_idx * ch, (last_serial_idx + 1) * ch
        cover  = recovered_cover[:,  lo:hi]   # [B, ch, H/2, W/2]
        secret = recovered_secret[:, lo:hi]   # [B, ch, H/2, W/2]

        # --- Eq. (10): serial inverse chain I_(n-1)^{-1}, ..., I_1^{-1} ---
        for block in reversed(self.serial):
            cover, secret = block.inverse(cover, secret)

        return cover, secret
