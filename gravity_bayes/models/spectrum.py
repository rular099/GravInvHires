"""Auxiliary horizontal spectrum from one permitted, already-noised observation."""

import torch
from torch import nn
from ..data.conditions import Observation


def edge_window(n=200, edge=20, dtype=torch.float32):
    """Separable cosine ramps. The unchanged spatial branch retains the perimeter."""
    i = torch.arange(n, dtype=dtype)
    ramp = (i.minimum(n - 1 - i) / edge).clamp_max(1)
    w = torch.sin(ramp * (torch.pi / 2)).square()
    window = w[:, None] * w[None, :]
    return window / window.square().mean().sqrt()


def tapered_fft(gz, window):
    avg = (gz * window).sum((-2, -1), keepdim=True) / window.sum()
    return torch.fft.rfft2((gz - avg) * window, norm="ortho")


class GzSpectrum(nn.Module):
    """Separate k-space coordinates and phase-preserving amplitude compression."""

    def __init__(self, full=False):
        super().__init__()
        self.full = full
        ky = torch.fft.fftshift(torch.fft.fftfreq(200, d=1.0))
        kx = torch.fft.rfftfreq(200, d=1.0)
        # The auxiliary branch resolves wavelengths >=4 km. All shorter
        # wavelengths remain available through the original spatial tensor.
        if not full:
            self.register_buffer("window", edge_window())
            ky, kx = ky[50:151], kx[:51]
        fy, fx = torch.meshgrid(ky, kx, indexing="ij")
        if not full:
            self.register_buffer("passband", torch.hypot(fx, fy) <= 0.25)
        self.register_buffer("cycles_per_km", torch.stack((fx, fy)))
        self.layers = nn.Sequential(
            nn.Conv2d(5, 16, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((8, 4)),
            nn.Conv2d(64, 128, 1),
        )
        self.position = nn.Parameter(torch.randn(1, 32, 128) * 0.02)

    def features(self, obs: Observation):
        if not isinstance(obs, Observation) or obs.noise.mode != "gz_only":
            raise ValueError("spectral experiment requires a gz_only observation")
        if (
            obs.field.shape[1:] != (4, 200, 200)
            or obs.geometry.spacing_xyz_m[:2] != (1000.0, 1000.0)
            or not obs.valid[:, 0].all()
        ):
            raise ValueError("complete 200x200, 1 km gz required")
        # Do not interpolate missing measurements using clean simulation channels.
        gz = obs.field[:, 0].float()
        if not torch.isfinite(gz).all():
            raise ValueError("invalid gz")
        with torch.autocast(device_type=gz.device.type, enabled=False):
            if self.full:
                z = torch.fft.fftshift(torch.fft.rfft2(gz, norm="ortho"), dim=(-2,))
            else:
                z = torch.fft.fftshift(tapered_fft(gz, self.window), dim=(-2,))
                z = z[:, 50:151, :51].masked_fill(~self.passband, 0.0)
            amp = z.abs()
            scale = torch.log1p(amp / obs.noise.gz_sigma)
            gain = scale / amp.clamp_min(1e-12)
            data = torch.stack((z.real * gain, z.imag * gain, scale), 1)
            return torch.cat((data, self.cycles_per_km.expand(len(gz), -1, -1, -1)), 1)

    def forward(self, obs):
        return self.layers(self.features(obs)).flatten(2).transpose(1, 2) + self.position
