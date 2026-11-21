import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt(x):
    """Differentiable Haar DWT implemented using even/odd pixel slicing."""
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (-a - b + c + d) * 0.5
    hl = (-a + b - c + d) * 0.5
    hh = (a - b - c + d) * 0.5
    return torch.cat([ll, lh, hl, hh], dim=1)


def haar_iwt(x):
    """Inverse of haar_dwt for tensors with 4*C channels."""
    ll, lh, hl, hh = x.chunk(4, dim=1)
    a = (ll - lh - hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll + lh + hl + hh) * 0.5
    n, ch, h, w = ll.shape
    out = x.new_zeros((n, ch, h * 2, w * 2))
    out[..., 0::2, 0::2] = a
    out[..., 0::2, 1::2] = b
    out[..., 1::2, 0::2] = c
    out[..., 1::2, 1::2] = d
    return out


class DenseBlock(nn.Module):
    def __init__(self, in_ch, growth, layers):
        super().__init__()
        self.layers = nn.ModuleList()
        current = in_ch
        for _ in range(layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(current, growth, 3, padding=1),
                nn.LeakyReLU(0.1, inplace=True)
            ))
            current += growth
        self.fuse = nn.Conv2d(current, in_ch, 1)

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            feats.append(layer(torch.cat(feats, dim=1)))
        return x + self.fuse(torch.cat(feats, dim=1))


class DenseFeatureEncoder(nn.Module):
    def __init__(self, in_ch, base, growth, layers):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.d1 = DenseBlock(base, growth, layers)
        self.down = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.d2 = DenseBlock(base * 2, growth, layers)
        self.up = nn.Conv2d(base * 2, base, 3, padding=1)
        self.fuse = nn.Conv2d(base * 2, base, 1)

    def forward(self, x):
        x0 = self.d1(self.stem(x))
        x1 = self.d2(self.down(x0))
        x1 = F.interpolate(x1, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.up(x1)
        return self.fuse(torch.cat([x0, x1], dim=1))


class CouplingSubnet(nn.Module):
    def __init__(self, in_ch, out_ch, growth, layers):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            DenseBlock(in_ch, growth, layers),
            nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )
        # Start close to identity to stabilise early training.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class FIIHAffineCoupling(nn.Module):
    """
    FIIH-inspired affine coupling transform.
    The coupling state itself is invertible. Dense feature conditioning is
    injected into the subnetworks; it is not added to the state outside the
    coupling equations.
    """
    def __init__(self, channels, cond_ch, growth, layers, clamp=1.5):
        super().__init__()
        if channels % 2:
            raise ValueError("Coupling channel count must be even.")
        half = channels // 2
        self.phi = CouplingSubnet(half + cond_ch, half, growth, layers)
        self.rho = CouplingSubnet(half + cond_ch, half, growth, layers)
        self.theta = CouplingSubnet(half + cond_ch, half, growth, layers)
        self.clamp = clamp

    def forward(self, x, cond, reverse=False):
        x1, x2 = x.chunk(2, dim=1)
        if not reverse:
            delta = self.phi(torch.cat([x2, cond], dim=1))
            y1 = x1 + delta
            scale_raw = self.rho(torch.cat([y1, cond], dim=1))
            scale = self.clamp * torch.tanh(scale_raw / self.clamp)
            shift = self.theta(torch.cat([y1, cond], dim=1))
            y2 = x2 * torch.exp(scale) + shift
            return torch.cat([y1, y2], dim=1)
        scale_raw = self.rho(torch.cat([x1, cond], dim=1))
        scale = self.clamp * torch.tanh(scale_raw / self.clamp)
        shift = self.theta(torch.cat([x1, cond], dim=1))
        x2 = (x2 - shift) * torch.exp(-scale)
        x1 = x1 - self.phi(torch.cat([x2, cond], dim=1))
        return torch.cat([x1, x2], dim=1)


class EnhancementNet(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            DenseBlock(width, max(8, width // 4), 3),
            nn.Conv2d(width, width, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(width, channels, 3, padding=1)
        )

    def forward(self, x):
        return torch.clamp(x + self.body(x), 0.0, 1.0)


class DenseFIIHOptionB(nn.Module):
    """
    Option-B model:
      * sender consumes cover + secret
      * receiver consumes stego only
      * internal FIIH-inspired coupling stack
      * learned bottleneck/projection makes the overall mapping non-bijective
    """
    def __init__(self, base=48, growth=16, dense_layers=4,
                 coupling_blocks=6, enhancement_channels=32,
                 use_pre_enhance=True, use_post_enhance=True, image_channels=3):
        super().__init__()
        self.image_channels = image_channels
        wave_ch = image_channels * 4
        self.cover_encoder = DenseFeatureEncoder(wave_ch, base, growth, dense_layers)
        self.secret_encoder = DenseFeatureEncoder(wave_ch, base, growth, dense_layers)
        self.condition_fuse = nn.Sequential(
            nn.Conv2d(base * 2, base, 1),
            nn.LeakyReLU(0.1, inplace=True),
            DenseBlock(base, growth, dense_layers)
        )
        self.state_in = nn.Conv2d(wave_ch * 2, base * 2, 3, padding=1)
        self.blocks = nn.ModuleList([
            FIIHAffineCoupling(base * 2, base, growth, dense_layers)
            for _ in range(coupling_blocks)
        ])
        self.state_out = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            DenseBlock(base, growth, dense_layers),
            nn.Conv2d(base, wave_ch, 3, padding=1)
        )
        self.pre = EnhancementNet(image_channels, enhancement_channels) if use_pre_enhance else nn.Identity()
        self.decoder = nn.Sequential(
            nn.Conv2d(wave_ch, base, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            DenseBlock(base, growth, dense_layers),
            nn.Conv2d(base, base, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base, wave_ch, 3, padding=1)
        )
        self.post = EnhancementNet(image_channels, enhancement_channels) if use_post_enhance else nn.Identity()

    def encode(self, cover, secret):
        cw, sw = haar_dwt(cover), haar_dwt(secret)
        cf = self.cover_encoder(cw)
        sf = self.secret_encoder(sw)
        cond = self.condition_fuse(torch.cat([cf, sf], dim=1))
        state = self.state_in(torch.cat([cw, sw], dim=1))
        for block in self.blocks:
            state = block(state, cond)
        stego_wave = cw + self.state_out(state)
        stego = torch.clamp(haar_iwt(stego_wave), 0.0, 1.0)
        return stego

    def decode(self, stego):
        x = self.pre(stego)
        wave = haar_dwt(x)
        recovered_wave = self.decoder(wave)
        recovered = torch.clamp(haar_iwt(recovered_wave), 0.0, 1.0)
        return self.post(recovered)

    def forward(self, cover, secret):
        # Keep the sender path separate from receiver decoding so training can
        # apply channel distortions between the two operations.
        return {"stego": self.encode(cover, secret)}
