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

Endsem additions (all off by default, see modules.py):
    attn   = "cbam" (A1) | "triplet" (A10)  attention on the dense features inside phi/rho/theta
    swin   = True (B1)                       Swin transformer pair inside phi/rho/theta
    enhance= True (D1)                       PRIS pre-/post-enhancement on the receiver side
    bf16   = True                            subnets run in bfloat16; coupling maths stays fp32
"""
import torch
import torch.nn as nn

from distortions import field_fill
from modules import ATTENTIONS, Enhancer, Gated, SwinBlock
from wavelet import dwt, iwt


class DenseBlock(nn.Module):
    """5-conv dense block (as in HiNet / SteganoGAN). Last conv is zero-initialised so every
    coupling block starts as the identity.

    Optional add-ons (gated, identity at start):
      swin: Swin pair on the 4th dense feature map (gc channels)
      attn: attention on the concatenated features right before the last conv
    """

    def __init__(self, c_in: int, c_out: int, gc: int = 32, attn: str = "none", swin: bool = False,
                 swin_heads: int = 4, swin_window: int = 8):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, gc, 3, 1, 1)
        self.c2 = nn.Conv2d(c_in + gc, gc, 3, 1, 1)
        self.c3 = nn.Conv2d(c_in + 2 * gc, gc, 3, 1, 1)
        self.c4 = nn.Conv2d(c_in + 3 * gc, gc, 3, 1, 1)
        self.c5 = nn.Conv2d(c_in + 4 * gc, c_out, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2)
        for m in (self.c1, self.c2, self.c3, self.c4):
            nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
            m.weight.data *= 0.1
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.c5.weight)
        nn.init.zeros_(self.c5.bias)
        self.swin = Gated(SwinBlock(gc, swin_heads, swin_window)) if swin else None
        self.attn = Gated(ATTENTIONS[attn](c_in + 4 * gc)) if attn != "none" else None

    def forward(self, x):
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(torch.cat([x, x1], 1)))
        x3 = self.act(self.c3(torch.cat([x, x1, x2], 1)))
        x4 = self.act(self.c4(torch.cat([x, x1, x2, x3], 1)))
        if self.swin is not None:
            x4 = self.swin(x4)
        f = torch.cat([x, x1, x2, x3, x4], 1)
        if self.attn is not None:
            f = self.attn(f)
        return self.c5(f)


class ResidualDenseFeatureBlock(nn.Module):
    """MFI-Net-inspired five-layer residual-dense feature extractor.

    Dense concatenation exposes all preceding features to each layer. The final
    projection is zero-initialised so a newly enabled MDFE starts as an identity
    residual branch and does not destabilise a pretrained FIIH checkpoint.
    """
    def __init__(self, channels: int, growth: int = 16, layers: int = 5):
        super().__init__()
        if layers != 5:
            raise ValueError("The MFI-Net-inspired RDB uses exactly five layers")
        self.layers = nn.ModuleList([
            nn.Conv2d(channels + i * growth, growth, 3, padding=1)
            for i in range(4)
        ])
        self.project = nn.Conv2d(channels + 4 * growth, channels, 3, padding=1)
        self.act = nn.PReLU(growth)
        for layer in self.layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        feats = [x]
        for conv in self.layers:
            feats.append(self.act(conv(torch.cat(feats, dim=1))))
        return x + self.project(torch.cat(feats, dim=1))


class UpsamplingConvBranch(nn.Module):
    """MFI-Net-inspired UCB branch with shape-preserving multi-level features.

    GroupNorm is used instead of BatchNorm: coupling subnetworks must be the same
    deterministic function in training and inverse evaluation for exact inversion.
    """
    def __init__(self, channels: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or channels
        self.conv1 = nn.Conv2d(channels, hidden, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(8, hidden), hidden)
        self.conv2 = nn.Conv2d(hidden, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, channels), channels)
        self.act = nn.LeakyReLU(0.2, inplace=False)
        nn.init.kaiming_normal_(self.conv1.weight, a=0.2, nonlinearity="leaky_relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        y = self.act(self.norm1(self.conv1(x)))
        y = self.act(self.norm2(self.conv2(y)))
        # Explicit target size protects odd spatial dimensions and preserves coupling shape.
        y = torch.nn.functional.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + y


class MultiLevelDenseFeatureExtractor(nn.Module):
    """Fuse MFI-Net-style RDB (high-level) and UCB (spatial) features.

    This module replaces only phi/rho/theta feature subnetworks. The affine
    coupling equations themselves remain unchanged and therefore invertible.
    """
    def __init__(self, c_in: int, c_out: int, growth: int = 16):
        super().__init__()
        self.rdb = ResidualDenseFeatureBlock(c_in, growth=growth)
        self.ucb = UpsamplingConvBranch(c_in)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c_in, c_out, 3, padding=1),
            nn.PReLU(c_out),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        # The whole feature transform starts at zero, matching original FIIH identity init.
        nn.init.kaiming_normal_(self.fuse[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.fuse[0].bias)
        nn.init.zeros_(self.fuse[2].weight)
        nn.init.zeros_(self.fuse[2].bias)

    def forward(self, x):
        return self.fuse(torch.cat([self.rdb(x), self.ucb(x)], dim=1))


class InvBlock(nn.Module):
    def __init__(self, c1: int = 6, c2: int = 6, clamp: float = 2.0, bf16: bool = False,
                 feature_mode: str = "dense", growth: int = 16, **sub):
        super().__init__()
        if feature_mode not in ("dense", "mfi_multilevel"):
            raise ValueError(f"unknown feature_mode: {feature_mode}")
        def make(cin, cout):
            if feature_mode == "mfi_multilevel":
                return MultiLevelDenseFeatureExtractor(cin, cout, growth=growth)
            return DenseBlock(cin, cout, **sub)
        self.phi = make(c2, c1)
        self.rho = make(c1, c2)
        self.theta = make(c1, c2)
        self.clamp = clamp
        self.bf16 = bf16

    def _sub(self, net, x):
        """Run a subnet, in bf16 if asked; the result is returned in fp32 so the coupling
        arithmetic (add, multiply, exp, divide) stays exact enough to invert."""
        if self.bf16 and x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return net(x).to(dtype=x.dtype)
        # Coupling arithmetic is deliberately kept in FP32 under external AMP.
        return net(x).to(dtype=x.dtype)

    def _scale(self, s):  # "sigma": sigmoid multiplied by a constant, centred so s=0 -> scale 1
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, u1, u2):
        u1 = u1 + self._sub(self.phi, u2)
        u2 = u2 * self._scale(self._sub(self.rho, u1)) + self._sub(self.theta, u1)
        return u1, u2

    def inverse(self, u1, u2):
        u2 = (u2 - self._sub(self.theta, u1)) / self._scale(self._sub(self.rho, u1))
        u1 = u1 - self._sub(self.phi, u2)
        return u1, u2


class FIIH(nn.Module):
    def __init__(self, n_blocks: int = 16, clamp: float = 2.0, sign: str = "minus", attn: str = "none",
                 swin: bool = False, enhance: bool = False, bf16: bool = False,
                 feature_mode: str = "dense", growth: int = 16):
        super().__init__()
        assert sign in ("minus", "plus")
        assert attn == "none" or attn in ATTENTIONS, f"unknown attention {attn}"
        self.sign = sign  # "minus": stego = cover - S_e (FIIH); "plus": cover + S_e (FIIH+)
        self.feature_mode = feature_mode
        self.growth = growth
        self.blocks = nn.ModuleList([InvBlock(6, 6, clamp, bf16, feature_mode=feature_mode, growth=growth, attn=attn, swin=swin) for _ in range(n_blocks)])
        # D1 (PRIS): receiver-side enhancers, outside the invertible core
        self.pre = Enhancer(3) if enhance else None
        self.post = Enhancer(3) if enhance else None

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

    def receive_residual(self, cover, received, mask=None, fill_iters: int = 1):
        """S_e as the receiver sees it. After dropout, dropped positions are filled from the
        average of their kept 3x3 neighbours (paper's 9-field pixel filling)."""
        resid = self.residual(cover, received)
        if mask is not None:
            resid = field_fill(resid * mask, mask, k=3, iters=fill_iters)
        return resid

    def reveal_core(self, s_e: torch.Tensor) -> torch.Tensor:
        """The exact inverse of hide (no enhancers)."""
        z = dwt(s_e)
        u1, u2 = z[:, :6], z[:, 6:]
        for blk in reversed(self.blocks):
            u1, u2 = blk.inverse(u1, u2)
        return iwt(torch.cat([u1, u2], 1))

    def reveal(self, s_e: torch.Tensor) -> torch.Tensor:
        if self.pre is not None:
            s_e = self.pre(s_e)
        rec = self.reveal_core(s_e)
        if self.post is not None:
            rec = self.post(rec)
        return rec

    def enhancer_parameters(self):
        return [p for m in (self.pre, self.post) if m is not None for p in m.parameters()]

    def forward(self, cover, secret):
        s_e = self.hide(secret)
        stego = self.make_stego(cover, s_e)
        return stego, self.reveal(self.residual(cover, stego))


def build_model(a: dict) -> FIIH:
    """Build FIIH from a checkpoint's saved args (older checkpoints lack the new keys)."""
    return FIIH(a.get("blocks", 16), clamp=a.get("clamp", 2.0), sign=a.get("sign", "minus"),
                attn=a.get("attn", "none"), swin=a.get("swin", False), enhance=a.get("enhance", False),
                bf16=a.get("bf16", False), feature_mode=a.get("feature_mode", "dense"),
                growth=a.get("growth", 16))
