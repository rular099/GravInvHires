"""17-channel observation pyramid and permutation-invariant well set conditioning."""

import torch
from torch import nn
from torch.nn import functional as F
from ..data.conditions import Condition


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class WellEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 128))
        self.location = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 128))
        self.query = nn.Parameter(torch.randn(1, 4, 128) * 0.02)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.null = nn.Parameter(torch.randn(1, 1, 128) * 0.02)

    def forward(self, w):
        valid = w.valid
        b, n, l = valid.shape
        absent = ~valid.any(-1)
        feat = torch.stack(
            [
                (w.value - 2500) / 500,
                w.z / 30000,
                (w.sigma / 500).clamp_min(1e-6).log(),
                w.exact.float(),
                w.support_dz / 1000,
                w.raw_node.float(),
                (~w.raw_node).float(),
                w.valid.float(),
            ],
            -1,
        )
        nodes = self.input(torch.where(valid[..., None], feat, 0.0)).reshape(b * n, l, 128)
        pad = ~valid.reshape(b * n, l).clone()
        pad[:, 0] = False
        # Missing entries are never attended except a single dummy node on entirely absent columns.
        pad[:, 0] = ~valid[..., 0].flatten() & ~absent.flatten()
        att = self.attn(
            self.query.expand(b * n, -1, -1), nodes, nodes, key_padding_mask=pad, need_weights=False
        )[0]
        tokens = att.reshape(b, n, 4, 128) + self.location(w.xy / 200000)[:, :, None, :]
        tokens = tokens.masked_fill(absent[:, :, None, None], 0.0).flatten(1, 2)
        return (
            torch.cat((tokens, self.null.expand(b, -1, -1)), 1),
            torch.cat((absent.repeat_interleave(4, dim=1), ~absent.all(1, keepdim=True)), 1),
        )


class Encoder(nn.Module):
    def __init__(self, scales, use_background=False, spectrum=False, gravity_input="spatial"):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scales, dtype=torch.float32).reshape(1, 4, 1, 1))
        self.stages = nn.ModuleList()
        prev = 17
        for i, c in enumerate([32, 64, 96, 128]):
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(prev, c, 3, 1 if not i else 2, 1), nn.SiLU(), Residual(c), Residual(c)
                )
            )
            prev = c
        self.wells = WellEncoder()
        self.pos = nn.Parameter(torch.randn(1, 64, 128) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.physical = nn.Sequential(nn.Linear(13, 128), nn.SiLU(), nn.Linear(128, 128))
        self.fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=0.0, batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.to_h = nn.Linear(128, 256)
        self.M = (
            nn.Sequential(
                nn.Conv2d(30, 32, 1),
                nn.SiLU(),
                nn.Conv2d(32, 64, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(64, 128, 3, 2, 1),
            )
            if use_background
            else None
        )

        self.spectral = None
        self.gravity_input = gravity_input
        if spectrum or gravity_input != "spatial":
            from .spectrum import GzSpectrum

            # Preserve the initialization of all pre-existing layers for paired trials.
            with torch.random.fork_rng(devices=[]):
                self.spectral = GzSpectrum(full=not spectrum)

    def forward(self, c):
        if not isinstance(c, Condition):
            raise TypeError("Condition only")
        f = c.obs.field
        b, _, h, w = f.shape
        # Only this raster feeds local maps, including the B1 local path.
        # In F trials the spectrum still sees the unmodified noisy observation.
        v = torch.zeros_like(c.obs.valid) if self.gravity_input == "fourier" else c.obs.valid
        gy, gx = torch.meshgrid(
            (torch.arange(h, device=f.device) + 0.5) / h,
            (torch.arange(w, device=f.device) + 0.5) / w,
            indexing="ij",
        )
        xy = torch.stack((gx, gy)).expand(b, -1, -1, -1)
        raster = torch.cat(
            [
                torch.where(v, f / self.scale, 0.0),
                v.float(),
                torch.where(v, torch.log((c.obs.sigma / self.scale).clamp_min(1e-6)), 0.0),
                xy,
                torch.where(c.seafloor_mask, c.seafloor / 10000, 0.0),
                c.seafloor_mask.float(),
                torch.ones_like(c.seafloor),
            ],
            1,
        )
        x = raster
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(x)
        wt, mask = self.wells(c.wells)
        noise = c.obs.noise
        dx, dy, dz = c.obs.geometry.spacing_xyz_m
        phys = f.new_tensor(
            [
                w * dx / 200000,
                h * dy / 200000,
                c.obs.geometry.shape_zyx[0] * dz / 30000,
                dx / 1000,
                dy / 1000,
                dz / 1000,
                0.1,
                noise.gz_sigma,
                noise.gradient_sigma,
                noise.well_sigma / 500,
                noise.well_bias / 500,
                float(noise.mode == "derived_from_noisy_gz"),
                float(c.profile in ("C3-code", "C2-exact")),
            ]
        )

        def tokens(x):
            return F.adaptive_avg_pool2d(x, (8, 8)).flatten(2).transpose(1, 2) + self.pos

        parts = [
            self.cls.expand(b, -1, -1),
            self.physical(phys).view(1, 1, -1).expand(b, -1, -1),
            tokens(x),
        ]
        if self.M is not None:
            if c.profile != "C3-code" or c.background is None:
                raise ValueError("denied M")
            parts.append(tokens(self.M((c.background - 2500) / 500)))
        if self.spectral is not None:
            parts.append(self.spectral(c.obs))
        parts.append(wt)
        full = torch.cat(parts, 1)
        fused = self.fusion(full, src_key_padding_mask=F.pad(mask, (full.shape[1] - mask.shape[1], 0)))
        return dict(
            h=self.to_h(fused[:, 0]), maps=maps, well_tokens=wt, well_padding_mask=mask, raster=raster
        )
