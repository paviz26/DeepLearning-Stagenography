import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt(x):
    """Haar DWT: (B,C,H,W) -> (B,4C,H/2,W/2)."""
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError("Haar DWT requires even height and width.")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (-a - b + c + d) * 0.5
    hl = (-a + b - c + d) * 0.5
    hh = (a - b - c + d) * 0.5
    return torch.cat((ll, lh, hl, hh), dim=1)


def haar_iwt(x):
    """Exact inverse of haar_dwt for 4C input channels."""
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


class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, growth, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, features):
        return self.net(torch.cat(features, dim=1))


class DenseSubnet(nn.Module):
    """
    DenseJIN/FIIH-inspired dense subnetwork used for FIIH coupling functions.
    Each layer receives all preceding feature maps.
    """
    def __init__(self, in_channels, out_channels, hidden_channels,
                 growth_channels, dense_layers):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.layers = nn.ModuleList()
        total = hidden_channels
        for _ in range(dense_layers):
            self.layers.append(DenseLayer(total, growth_channels))
            total += growth_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(total, hidden_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1)
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, x):
        features = [self.stem(x)]
        for layer in self.layers:
            features.append(layer(features))
        return self.fuse(torch.cat(features, dim=1))


class FIIHAffineCoupling(nn.Module):
    """
    FIIH coupling equations:
      u1' = u1 + phi(u2)
      u2' = u2 * exp(clamp(rho(u1'))) + theta(u1')

    The inverse uses the same learned parameters.
    """
    def __init__(self, half_channels, hidden_channels, growth_channels,
                 dense_layers, clamp_factor):
        super().__init__()
        self.phi = DenseSubnet(half_channels, half_channels, hidden_channels,
                               growth_channels, dense_layers)
        self.rho = DenseSubnet(half_channels, half_channels, hidden_channels,
                               growth_channels, dense_layers)
        self.theta = DenseSubnet(half_channels, half_channels, hidden_channels,
                                 growth_channels, dense_layers)
        self.clamp_factor = float(clamp_factor)

    def _scale(self, x):
        # FIIH describes sigmoid multiplied by a constant factor.
        # Centered sigmoid keeps the initial scale close to zero.
        return self.clamp_factor * (2.0 * torch.sigmoid(x) - 1.0)

    def forward(self, x, reverse=False):
        u1, u2 = x.chunk(2, dim=1)
        if not reverse:
            y1 = u1 + self.phi(u2)
            scale = self._scale(self.rho(y1))
            shift = self.theta(y1)
            y2 = u2 * torch.exp(scale) + shift
            return torch.cat((y1, y2), dim=1)
        scale = self._scale(self.rho(u1))
        shift = self.theta(u1)
        x2 = (u2 - shift) * torch.exp(-scale)
        x1 = u1 - self.phi(x2)
        return torch.cat((x1, x2), dim=1)


class FIIHInvertibleNetwork(nn.Module):
    """
    The INN acts on the secret image's 12-channel Haar representation.
    It is exactly reversible before image-domain embedding and distortions.
    """
    def __init__(self, channels=12, blocks=8, hidden_channels=64,
                 growth_channels=16, dense_layers=4, clamp_factor=1.5):
        super().__init__()
        if channels % 2:
            raise ValueError("INN channels must be even.")
        half = channels // 2
        self.blocks = nn.ModuleList([
            FIIHAffineCoupling(half, hidden_channels, growth_channels,
                               dense_layers, clamp_factor)
            for _ in range(blocks)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x, reverse=False)
        return x

    def inverse(self, x):
        for block in reversed(self.blocks):
            x = block(x, reverse=True)
        return x


class FIIHDenseJIN(nn.Module):
    """
    Option A: receiver has the original cover image.
    Sender: secret -> DWT -> FIIH INN -> IWT -> encoded residual;
            stego = cover - encoded residual.
    Receiver: encoded residual = cover - received stego;
              DWT -> inverse FIIH INN -> IWT -> recovered secret.

    DenseJIN's dense connectivity is adopted inside the coupling subnetworks.
    Its forward-only NIUM is not placed inside the bijective transform because
    FIIH's receiver must be able to invert the secret representation exactly.
    """
    def __init__(self, blocks=8, hidden_channels=64, growth_channels=16,
                 dense_layers=4, clamp_factor=1.5, range_mode="bounded_tanh",
                 max_embedding_ratio=0.95, minimum_margin=1e-5):
        super().__init__()
        self.inn = FIIHInvertibleNetwork(
            channels=12, blocks=blocks, hidden_channels=hidden_channels,
            growth_channels=growth_channels, dense_layers=dense_layers,
            clamp_factor=clamp_factor
        )
        self.range_mode = range_mode
        self.max_embedding_ratio = float(max_embedding_ratio)
        self.minimum_margin = float(minimum_margin)

    def _margin(self, cover):
        # Maximum symmetric per-pixel residual that keeps stego in [0,1].
        return torch.minimum(cover, 1.0 - cover) * self.max_embedding_ratio

    def encode(self, cover, secret):
        secret_wave = haar_dwt(secret)
        encoded_wave = self.inn(secret_wave)
        encoded_residual_raw = haar_iwt(encoded_wave)

        if self.range_mode == "bounded_tanh":
            margin = self._margin(cover)
            encoded_residual = margin * torch.tanh(encoded_residual_raw)
        elif self.range_mode == "direct":
            encoded_residual = encoded_residual_raw
        else:
            raise ValueError(f"Unknown range_mode: {self.range_mode}")

        stego = cover - encoded_residual
        # In bounded_tanh mode the output is mathematically within [0,1].
        return stego.clamp(0.0, 1.0), encoded_residual

    def decode(self, stego, cover, dropout_mask=None, field_size=4):
        # FIIH extraction requires the matching original cover.
        residual = cover - stego
        if dropout_mask is not None:
            residual = field_pixel_fill(residual, dropout_mask, field_size)

        if self.range_mode == "bounded_tanh":
            margin = self._margin(cover).clamp_min(self.minimum_margin)
            ratio = (residual / margin).clamp(-0.99999, 0.99999)
            encoded_residual_raw = torch.atanh(ratio)
        else:
            encoded_residual_raw = residual

        encoded_wave = haar_dwt(encoded_residual_raw)
        secret_wave = self.inn.inverse(encoded_wave)
        return haar_iwt(secret_wave)

    def forward(self, cover, secret):
        stego, residual = self.encode(cover, secret)
        recovered = self.decode(stego, cover)
        return {"stego": stego, "residual": residual, "recovered_secret": recovered}


def detect_dropout_mask(stego, threshold=1e-8):
    """
    FIIH-style receiver-side dropout detection: dropped pixels are represented
    by all-zero RGB values. Returns 1 for valid pixels and 0 for missing pixels.
    """
    return (stego.abs().sum(dim=1, keepdim=True) > threshold).to(stego.dtype)


def field_pixel_fill(residual, dropout_mask, field_size=4):
    """
    FIIH-style field pixel filling.
    Missing residual pixels are estimated from the local valid-neighbour
    field. field_size=4 uses cardinal neighbours; 9 uses a 3x3 neighbourhood.
    """
    if field_size not in (4, 9):
        raise ValueError("field_size must be 4 or 9.")
    valid = dropout_mask.to(residual.dtype)
    if field_size == 4:
        kernel = residual.new_tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    else:
        kernel = residual.new_ones((1, 1, 3, 3))
        kernel[..., 1, 1] = 0
    kernel = kernel / kernel.sum()
    channels = residual.shape[1]
    k = kernel.repeat(channels, 1, 1, 1)
    numerator = F.conv2d(residual * valid, k, padding=1, groups=channels)
    denominator = F.conv2d(valid, kernel, padding=1)
    estimate = numerator / denominator.clamp_min(1e-6)
    return torch.where(valid.bool(), residual, estimate)
