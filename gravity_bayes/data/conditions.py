"""Condition builder: access is limited to whitelisted arrays, even before encoding."""

from dataclasses import dataclass, fields, replace
import hashlib
import numpy as np
import torch
from .background import permitted_arrays as permitted_arrays, background, background_key
from ..physics.operator import center, derived_gradients, GridSpec


@dataclass(frozen=True)
class NoiseSpec:
    mode: str = "gz_only"
    gz_sigma: float = 0.05
    gradient_sigma: float = 0.5
    well_sigma: float = 20.0
    well_bias: float = 10.0
    subtract_mean: bool = True

    def __post_init__(self):
        if self.mode not in ("gz_only", "independent_joint", "derived_from_noisy_gz", "conditions_only"):
            raise ValueError(self.mode)
        if (
            self.gz_sigma <= 0
            or self.gradient_sigma <= 0
            or min(self.well_sigma, self.well_bias) < 0
            or not self.subtract_mean
        ):
            raise ValueError("invalid noise model")


class Transfer:
    def to(self, device):
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(device)
                for f in fields(self)
                if isinstance(getattr(self, f.name), (torch.Tensor, Transfer))
            },
        )


@dataclass(frozen=True)
class Observation(Transfer):
    field: torch.Tensor
    valid: torch.Tensor
    sigma: torch.Tensor
    noise: NoiseSpec
    geometry: GridSpec = GridSpec()


@dataclass(frozen=True)
class WellSet(Transfer):
    xy: torch.Tensor
    z: torch.Tensor
    value: torch.Tensor
    sigma: torch.Tensor
    valid: torch.Tensor
    exact: torch.Tensor
    support_dz: torch.Tensor
    raw_node: torch.Tensor


@dataclass(frozen=True)
class Condition(Transfer):
    obs: Observation
    wells: WellSet
    seafloor: torch.Tensor
    seafloor_mask: torch.Tensor
    c_grid: torch.Tensor
    grid_sigma: torch.Tensor
    observed_mask: torch.Tensor
    exact_mask: torch.Tensor
    profile: str
    provenance: tuple
    background: torch.Tensor | None = None
    rock_weight_map: torch.Tensor | None = None

    def digest(self):
        digest = hashlib.sha256()

        def add(x):
            if isinstance(x, Transfer):
                for f in fields(x):
                    digest.update(f.name.encode())
                    add(getattr(x, f.name))
            elif isinstance(x, torch.Tensor):
                digest.update(str((x.dtype, x.shape)).encode())
                digest.update(x.detach().cpu().contiguous().numpy().tobytes())
            else:
                digest.update(repr(x).encode())

        add(self)
        return digest.hexdigest()


@dataclass(frozen=True)
class Target(Transfer):
    rho: torch.Tensor | None
    labels: list


@dataclass(frozen=True)
class SampleMeta:
    sample_id: str
    parent_id: str
    split: str
    scenario: int
    generator_version: str
    hashes: tuple


def metadata(row):
    return SampleMeta(
        row["id"],
        row["id"],
        row["split"],
        int(row["scenario"]),
        "gempy_10000",
        tuple(row[g + "_sha256"] for g in ("density", "fields", "metadata")),
    )


def observed(fields, noise, gen):
    n = len(fields)
    valid = torch.zeros_like(fields, dtype=torch.bool)
    sig = torch.zeros_like(fields)
    if noise.mode == "conditions_only":
        return Observation(torch.zeros_like(fields), valid, sig, noise)
    channels = 4 if noise.mode == "independent_joint" else 1
    sig[:, :channels] = fields.new_tensor([noise.gz_sigma] + [noise.gradient_sigma] * (channels - 1))[
        None, :, None, None
    ]
    valid[:, :channels] = True
    g = torch.where(valid, fields, 0.0) + sig * torch.randn(fields.shape, generator=gen)
    g = center(g)
    if noise.mode == "derived_from_noisy_gz":
        eps = torch.zeros(1, 1, *fields.shape[-2:])
        eps[0, 0, 0, 0] = noise.gz_sigma
        sig[:] = derived_gradients(center(eps)).square().sum((-1, -2), keepdim=True).sqrt()
        sig[:, 0] = noise.gz_sigma
        g = derived_gradients(g[:, :1])
        valid[:] = True
    # sigma denotes pre-Q marginal scale. For independent pixels the covariance is sigma² Q.
    return Observation(g, valid, sig, noise)


def make_condition(items, profile, noise, seed):
    # items consist strictly of (fields, permitted_arrays, optional cache path)
    gen = torch.Generator().manual_seed(seed)
    batch = len(items)
    obs = observed(torch.from_numpy(np.stack([v[0] for v in items])).float(), noise, gen)
    raw = profile == "C3-code"
    hard = raw or profile == "C2-exact"
    if hard and (noise.well_sigma or noise.well_bias):
        raise ValueError("exact column profile requires zero well noise")
    if profile == "C2" and noise.well_sigma <= 0:
        raise ValueError("soft column uncertainty required")
    H = torch.zeros(batch, 1, 200, 200)
    has_h = torch.zeros_like(H, dtype=torch.bool)
    grid = torch.zeros(batch, 30, 200, 200)
    valid_grid = torch.zeros_like(grid, dtype=torch.bool)
    exact_grid = valid_grid.clone()
    sigma_grid = torch.zeros_like(grid)
    n = max(1, max(len(a.get("station_ix", [])) for _, a, _ in items))
    length = 80 if raw else 30
    xy = torch.zeros(batch, n, 2)
    z = torch.zeros(batch, n, length)
    value, sigma, support = (torch.zeros_like(z) for _ in range(3))
    valid, exact, kind = (torch.zeros_like(z, dtype=torch.bool) for _ in range(3))
    ms, weights = [], []
    for b, (_, a, path) in enumerate(items):
        if profile == "C0":
            continue
        H[b, 0] = torch.as_tensor(a["water_bottom_km"] * 1000)
        has_h[b] = True
        if profile == "C1":
            continue
        x, y = a["station_ix"], a["station_iy"]
        size = len(x)
        logs = torch.tensor(a["station_logs"], dtype=torch.float32)
        if not hard:
            logs += noise.well_bias * torch.randn(
                size, 1, generator=gen
            ) + noise.well_sigma * torch.randn(size, 30, generator=gen)
        sd = float(np.hypot(noise.well_sigma, noise.well_bias))
        grid[b, :, y, x] = logs.T
        valid_grid[b, :, y, x] = True
        exact_grid[b, :, y, x] = hard
        sigma_grid[b, :, y, x] = sd
        xy[b, :size] = torch.tensor((np.c_[x, y] + 0.5) * 1000)
        z[b, :size, :30] = (torch.arange(30) + 0.5) * 1000
        value[b, :size, :30] = logs
        sigma[b, :size, :30] = sd
        valid[b, :size, :30] = True
        exact[b, :size, :30] = hard
        if raw:
            for j, (lo, hi) in enumerate(zip(a["starts"][:-1], a["starts"][1:])):
                sl = slice(30, 30 + hi - lo)
                z[b, j, sl] = torch.as_tensor(a["selected_depth_m"][lo:hi])
                value[b, j, sl] = torch.as_tensor(a["selected_density"][lo:hi])
                valid[b, j, sl] = exact[b, j, sl] = kind[b, j, sl] = True
            if path is not None:
                with np.load(path, allow_pickle=False) as f:
                    if f["key"].item() != background_key(a) or f["numpy_version"].item() != "2.4.6":
                        raise ValueError("stale C3 cache")
                    M, w = f["M"], f["w"]
            else:
                if size > 5 and np.__version__ != "2.4.6":
                    raise ValueError("C3 nearest-neighbour ties require validated NumPy 2.4.6 cache")
                M, w = background(a)
            ms.append(torch.as_tensor(M, dtype=torch.float32))
            weights.append(torch.as_tensor(w, dtype=torch.float32))
    source = ("observation:synthetic_measurement",)
    if profile != "C0":
        source += ("sea:generator_condition_as_supplied_depth",)
    if profile not in ("C0", "C1"):
        source += ("well:generator_condition" if hard else "well:simulated_measurement",)
    if raw:
        source += ("M:derived_from_allowed_input",)
    return Condition(
        obs,
        WellSet(xy, z, value, sigma, valid, exact, support, kind),
        H,
        has_h,
        grid,
        sigma_grid,
        valid_grid,
        exact_grid,
        profile,
        source,
        torch.stack(ms) if raw else None,
        torch.stack(weights) if raw else None,
    )
