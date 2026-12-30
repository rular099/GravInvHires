"""B1. One global velocity field per Heun substep, local evaluation by halo tiles."""

import torch
from torch import nn
from torch.nn import functional as F
from .b_grid import GridFlow


def area_weights(n=200, out=128):
    """Exact overlap of unit pixels with the out equal-width cells on [0,n]."""
    src = torch.arange(n)
    dst = torch.arange(out)[:, None] * (n / out)
    return ((src + 1).minimum(dst + n / out) - src.maximum(dst)).clamp_min(0) * (out / n)


class FourierBlock(nn.Module):
    """Two low-frequency ky bands of the real transform. Real weights keep EMA simple."""

    def __init__(self, width=64, modes=16):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(2 * modes * modes, width, width, 2) / (2 * width) ** 0.5)
        self.point = nn.Conv2d(width, width, 1)
        self.film = nn.Linear(256, 2 * width)

    def forward(self, x, h):
        b, c, ny, nx = x.shape
        k = self.modes
        with torch.autocast(device_type=x.device.type, enabled=False):
            ft = torch.fft.rfft2(x.float(), norm="ortho")
            modes = torch.cat((ft[:, :, :k, :k], ft[:, :, -k:, :k]), dim=2)
            modes = modes.flatten(2).permute(2, 0, 1).contiguous()
            mixed = torch.bmm(modes, torch.view_as_complex(self.weight))
            mixed = mixed.permute(1, 2, 0).reshape(b, c, 2 * k, k)
            out = torch.zeros_like(ft)
            out[:, :, :k, :k], out[:, :, -k:, :k] = mixed.split(k, dim=2)
            y = torch.fft.irfft2(out, s=(ny, nx), norm="ortho")
        scale, bias = self.film(h)[:, :, None, None].chunk(2, 1)
        return F.gelu((y + self.point(x)) * (1 + scale) + bias)


class PixelBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(48), nn.LayerNorm(48)
        self.conv1 = nn.Conv2d(48, 48, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(48, 48, 3, padding=dilation, dilation=dilation)
        self.film = nn.Linear(256, 96)

    def forward(self, x, h):
        scale, bias = self.film(h)[:, None, None].chunk(2, -1)
        features = F.silu(self.norm1(x.movedim(1, -1)))
        features = self.conv1(features.movedim(-1, 1))
        features = F.silu(self.norm2(features.movedim(1, -1)) * (1 + scale) + bias)
        return x + self.conv2(features.movedim(-1, 1))


class B1(GridFlow):
    draw_batch = 8
    core = 128
    halo = 32
    pad = 26
    dilations = (1, 2, 4, 1, 2, 4)

    def __init__(self, encoder, sigma_end=0.001):
        super().__init__(encoder, sigma_end)
        self.register_buffer("overlap", area_weights())
        self.global_in = nn.Conv2d(30 + 17, 64, 1)
        self.blocks = nn.ModuleList(FourierBlock() for _ in range(4))
        self.global_out = nn.Conv2d(64, 64 + 30, 1)
        # auxiliary already contains xy, H and Hmask, plus C2 column grids.
        self.stem = nn.Conv2d(30 + 124 + 12 + 64, 48, 1)
        self.local = nn.ModuleList(PixelBlock(d) for d in self.dilations)
        self.head = nn.Conv2d(48, 30, 1)
        if self.halo < self.radius:
            raise ValueError("insufficient tile halo")

    @property
    def radius(self):
        return sum(
            m.dilation[0] * (m.kernel_size[0] // 2)
            for m in self.local.modules()
            if isinstance(m, nn.Conv2d)
        )

    def reduce(self, x):
        return (self.overlap @ x) @ self.overlap.T

    def context_maps(self, out):
        raster = out["raster"]
        return raster[:, :12], self.reduce(raster)

    def shared(self, state, h, context):
        p = self.pad
        global_in = torch.cat((self.reduce(state), context.maps[1]), 1)
        # The last raster channel is a domain mask. Pad all channels identically.
        x = self.global_in(F.pad(global_in, (p, p, p, p)))
        for block in self.blocks:
            x = block(x, h)
        y = self.global_out(x[:, :, p:-p, p:-p])
        features, coarse = F.interpolate(
            y, size=state.shape[-2:], mode="bilinear", align_corners=False
        ).split([64, 30], 1)
        # The pointwise projection commutes with extracting each tile.
        local = self.stem(torch.cat((state, context.auxiliary, context.maps[0], features), 1))
        return local, coarse

    def patch(self, x, h):
        for block in self.local:
            x = block(x, h)
        return self.head(x)

    def tiled(self, x, h, reverse=False):
        ny, nx = x.shape[-2:]
        k, r = self.core, self.halo
        coords = [(i, j) for i in range(0, ny, k) for j in range(0, nx, k)]
        # Exhaustive, equal inclusion probability. Only the core contributes to FM.
        tiles = {}
        for i, j in reversed(coords) if reverse else coords:
            a, b = max(i - r, 0), max(j - r, 0)
            patch = self.patch(x[..., a : i + k + r, b : j + k + r], h)
            tiles[i, j] = patch[..., i - a : i - a + k, j - b : j - b + k]
        return torch.cat(
            [torch.cat([tiles[i, j] for j in range(0, nx, k)], -1) for i in range(0, ny, k)], -2
        )

    def forward(self, state, t, context):
        h = self.embedding(t, context)
        x, coarse = self.shared(state, h, context)
        return (coarse + self.tiled(x, h)).float().masked_fill(context.exact, 0)
