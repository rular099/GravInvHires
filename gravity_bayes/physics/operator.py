"""Torch implementation of the finite-cell FFT convention in fast_forward.py."""

from dataclasses import dataclass
from functools import lru_cache
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GridSpec:
    shape_zyx: tuple = (30, 200, 200)
    origin_xyz_m: tuple = (0.0, 0.0, 0.0)
    spacing_xyz_m: tuple = (1000.0, 1000.0, 1000.0)
    z_positive_down: bool = True
    target_semantics: str = "legacy_generator"


@dataclass(frozen=True)
class Survey:
    height_m: float = 100.0
    pad: int = 4


def center(x):
    return x - x.mean((-2, -1), keepdim=True)


@lru_cache(maxsize=3)
def kernels(grid, survey, device, dtype):
    nz, ny, nx = grid.shape_zyx
    dx, dy, dz = grid.spacing_xyz_m
    if not grid.z_positive_down or min(dx, dy, dz) <= 0 or survey.height_m < 0 or survey.pad < 1:
        raise ValueError("invalid geometry")
    # Compute at high precision before casting, including for the float32 operator.
    hp = dict(dtype=torch.float64, device="cpu")
    kx = 2 * torch.pi * torch.fft.rfftfreq(nx * survey.pad, dx, **hp)[None, :]
    ky = 2 * torch.pi * torch.fft.fftfreq(ny * survey.pad, dy, **hp)[:, None]
    k = torch.hypot(kx, ky)
    mask = k != 0
    cell = (
        2
        * torch.pi
        * 6.67430e-11
        * torch.sinc(dx * kx / (2 * torch.pi))
        * torch.sinc(dy * ky / (2 * torch.pi))
    )
    cell = cell * torch.where(mask, -torch.expm1(-dz * k) / k, 0.0)
    z = survey.height_m + dz * torch.arange(nz, **hp)
    weights = (cell * torch.exp(-k * z[:, None, None])).to(device=device, dtype=dtype)
    if nx * survey.pad % 2 == 0:
        kx[0, -1] = 0
    if ny * survey.pad % 2 == 0:
        ky[ny * survey.pad // 2, 0] = 0
    # Nyquist derivative terms vanish after taking the real part. k for gzz is unchanged.
    multipliers = torch.stack(
        torch.broadcast_tensors(torch.ones_like(k) * 1e5, 1j * kx * 1e9, 1j * ky * 1e9, k * 1e9)
    )
    return weights, multipliers.to(
        device=device, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64
    )


class GravityOperator:
    """SI geometry, kg/m³ input. Output gz mGal, gradients E. Batch axes optional."""

    def _setup(self, x, grid, survey, n):
        if x.shape[-3:] != (n, *grid.shape_zyx[1:]) or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected floating physical tensor in ZYX / CYX order")
        h, w = grid.shape_zyx[1:]
        return h, w, (h * survey.pad, w * survey.pad), *kernels(grid, survey, x.device, x.dtype)

    def forward(self, rho_kg_m3, grid=GridSpec(), survey=Survey()):
        x = rho_kg_m3
        h, w, s, k, m = self._setup(x, grid, survey, grid.shape_zyx[0])
        total = (torch.fft.rfft2(center(x), s=s) * k).sum(-3, keepdim=True)
        return center(torch.fft.irfft2(total * m, s=s)[..., :h, :w])

    def adjoint(self, field_dual, grid=GridSpec(), survey=Survey()):
        h, w, s, k, m = self._setup(field_dual, grid, survey, 4)
        total = (torch.fft.rfft2(center(field_dual), s=s) * m.conj()).sum(-3, keepdim=True)
        return center(torch.fft.irfft2(total * k, s=s)[..., :h, :w])

    def whiten(self, residual, noise_spec):
        if noise_spec.mode == "derived_from_noisy_gz":
            # Only the primary observation is independent.
            residual = residual[:, :1]
        scale = residual.new_tensor((noise_spec.gz_sigma,) + (noise_spec.gradient_sigma,) * 3)
        if noise_spec.mode != "independent_joint":
            residual = residual[:, :1]
            scale = scale[:1]
        if (scale <= 0).any():
            raise ValueError("nonzero observational errors required")
        return center(residual) / scale[None, :, None, None]

    def whiten_adjoint(self, value, noise_spec):
        out = self.whiten(value, noise_spec)
        return F.pad(out, (0, 0, 0, 0, 0, 4 - out.shape[1]))


def derived_gradients(gz, grid=GridSpec()):
    """Periodic derivatives on the observed footprint; no clean gradient channel is used."""
    h, w = grid.shape_zyx[1:]
    _, mult = kernels(grid, Survey(pad=1), gz.device, gz.dtype)
    return torch.fft.irfft2(torch.fft.rfft2(gz) * mult / 1e5, s=(h, w))
