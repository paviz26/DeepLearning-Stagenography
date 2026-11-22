"""FIIH: Fully Invertible Image Hiding (Huang, Huo, Gan, He; arXiv 2407.17155).

Only the SECRET image goes through the invertible network (the cover is not an input):

    hide:    secret --DWT--> 12ch --split 6+6--> N invertible blocks --concat--> IWT --> S_e
    stego  = cover - S_e                                   (paper eq. 4/5, "method 1")
    reveal:  S_e = cover - stego --DWT--> split --> N inverse blocks --> IWT --> secret

so the receiver needs the cover image (the paper assumes a shared cover database).

Invertible block (paper eqs. 9-10, HiNet-style coupling), phi/rho/theta are dense blocks:
    u1' = u1 + phi(u2)
    u2' = u2 * exp(sigma(rho(u1'))) + theta(u1')
Exact inverse:
    u2  = (u2' - theta(u1')) / exp(sigma(rho(u1')))
    u1  = u1' - phi(u2)
NOTE: the paper's printed eqs. 11-12 write phi(u2^{i+1}) and theta(u1^i), which is a typo; those
would not invert eqs. 9-10. The correct inverse above is what is implemented and tested.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from distortions import field_fill, field_pixel_fill
from wavelet import dwt, iwt
from msma import MSMA
from enhancement import ResidualEnhancer


class DenseBlock(nn.Module):
    """5-conv dense block (as in HiNet / SteganoGAN). Last conv is zero-initialised so every
    coupling block starts as the identity."""

    def __init__(self, c_in: int, c_out: int, gc: int = 32, msma: bool = True,
                 msma_reduction: int = 16, shuffle_groups: int = 4, spatial_kernels=(5, 7, 11)):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, gc, 3, 1, 1)
        self.c2 = nn.Conv2d(c_in + gc, gc, 3, 1, 1)
        self.c3 = nn.Conv2d(c_in + 2 * gc, gc, 3, 1, 1)
        self.c4 = nn.Conv2d(c_in + 3 * gc, gc, 3, 1, 1)
        self.attention = MSMA(c_in + 4 * gc, msma_reduction, shuffle_groups, spatial_kernels) if msma else nn.Identity()
        self.c5 = nn.Conv2d(c_in + 4 * gc, c_out, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2)
        for m in (self.c1, self.c2, self.c3, self.c4):
            nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
            m.weight.data *= 0.1
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.c5.weight)
        nn.init.zeros_(self.c5.bias)

    def forward(self, x):
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(torch.cat([x, x1], 1)))
        x3 = self.act(self.c3(torch.cat([x, x1, x2], 1)))
        x4 = self.act(self.c4(torch.cat([x, x1, x2, x3], 1)))
        features = torch.cat([x, x1, x2, x3, x4], 1)
        return self.c5(self.attention(features))


class InvBlock(nn.Module):
    def __init__(self, c1: int = 6, c2: int = 6, clamp: float = 2.0, **attention):
        super().__init__()
        self.phi = DenseBlock(c2, c1, **attention)
        self.rho = DenseBlock(c1, c2, **attention)
        self.theta = DenseBlock(c1, c2, **attention)
        self.clamp = clamp

    def _scale(self, s):  # "sigma": sigmoid multiplied by a constant, centred so s=0 -> scale 1
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, u1, u2):
        u1 = u1 + self.phi(u2)
        u2 = u2 * self._scale(self.rho(u1)) + self.theta(u1)
        return u1, u2

    def inverse(self, u1, u2):
        u2 = (u2 - self.theta(u1)) / self._scale(self.rho(u1))
        u1 = u1 - self.phi(u2)
        return u1, u2


class FIIH(nn.Module):
    def __init__(self, n_blocks: int = 16, clamp: float = 2.0, sign: str = "minus",
                 msma: bool = True, msma_reduction: int = 16, shuffle_groups: int = 4,
                 spatial_kernels=(5, 7, 11), receiver_enhancement: bool = True,
                 enhancer_width: int = 32, enhancer_depth: int = 4):
        super().__init__()
        assert sign in ("minus", "plus")
        self.sign = sign  # "minus": stego = cover - S_e (FIIH); "plus": cover + S_e (FIIH+)
        attention = dict(msma=msma, msma_reduction=msma_reduction,
                         shuffle_groups=shuffle_groups, spatial_kernels=spatial_kernels)
        self.blocks = nn.ModuleList([InvBlock(6, 6, clamp, **attention) for _ in range(n_blocks)])
        self.pre_enhancer = ResidualEnhancer(enhancer_width, enhancer_depth) if receiver_enhancement else nn.Identity()
        self.post_enhancer = ResidualEnhancer(enhancer_width, enhancer_depth) if receiver_enhancement else nn.Identity()
        self.receiver_enhancement = receiver_enhancement

    # ---- sender ----
    def hide(self, secret: torch.Tensor) -> torch.Tensor:
        z = dwt(secret)
        u1, u2 = z[:, :6], z[:, 6:]
        for blk in self.blocks:
            u1, u2 = blk(u1, u2)
        return iwt(torch.cat([u1, u2], 1))

    def make_stego(self, cover, s_e):
        return cover - s_e if self.sign == "minus" else cover + s_e

    # ---- receiver ----
    def residual(self, cover, stego):
        return cover - stego if self.sign == "minus" else stego - cover

    def receive_residual(self, cover, received, mask=None, fill_iters: int = 1,
                         field_size=None):
        """Recover the embedded residual, optionally filling missing pixels at the receiver."""
        resid = self.residual(cover, received)
        if mask is not None:
            if field_size is None:
                resid = field_fill(resid * mask, mask, k=3, iters=fill_iters)
            else:
                resid = field_pixel_fill(resid * mask, mask, field_size)
        return resid

    def reveal_core(self, s_e: torch.Tensor) -> torch.Tensor:
        z = dwt(s_e)
        u1, u2 = z[:, :6], z[:, 6:]
        for blk in reversed(self.blocks):
            u1, u2 = blk.inverse(u1, u2)
        return iwt(torch.cat([u1, u2], 1))

    def reveal(self, s_e: torch.Tensor) -> torch.Tensor:
        return self.post_enhancer(self.reveal_core(self.pre_enhancer(s_e)))

    def forward(self, cover, secret):
        s_e = self.hide(secret)
        stego = self.make_stego(cover, s_e)
        return stego, self.reveal(self.residual(cover, stego))
