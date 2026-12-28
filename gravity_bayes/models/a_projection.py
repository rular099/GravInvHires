"""A-v1 projected labels and sampler for the existing 1 km GemPy data.

Only offline fitting and diagnostics see a segmentation. Arrays are ZYX in storage,
depths are positive downwards. Labels use km; the public seafloor input uses metres.
"""

from functools import lru_cache
from math import log, pi

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn
from torch.nn import functional as F

VERSION = "single_stack_bspline_v1"
GRID = (30, 200, 200)
Y, X = np.mgrid[0.5:200, 0.5:200]
Z = np.arange(0.5, 30)[:, None, None]
MIN_GAP = 0.1
ROCK_LO, ROCK_HI = 1000.0, 3800.0


class UnsupportedTopology(ValueError):
    """Record this reason on the input manifest instead of silently dropping the row."""

    def __init__(self, reason):
        super().__init__(f"unsupported_topology: {reason}")


@lru_cache(maxsize=8)
def _basis(n):
    """Open uniform cubic B-spline basis at cell centres, including boundary spans."""
    knots = np.r_[np.zeros(3), np.linspace(0.0, 1.0, 6), np.ones(3)]
    return BSpline(knots, np.eye(8), 3)((np.arange(n) + 0.5) / n)


def horizons(u, ny=200, nx=200):
    """K physical surfaces from K independent log gap ratios at each control."""
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 3 or u.shape[1:] != (8, 8) or not 1 <= len(u) <= 8:
        raise UnsupportedTopology("one to eight 8x8 logit surfaces required")
    if not np.isfinite(u).all():
        raise ValueError("nonfinite gap logits")
    logits = np.concatenate([u, np.zeros_like(u[:1])])
    w = np.exp(logits - logits.max(axis=0))
    gaps = MIN_GAP + (30 - len(w) * MIN_GAP) * w / w.sum(axis=0)
    return _basis(ny) @ gaps[:-1].cumsum(axis=0) @ _basis(nx).T


def _face_points(mask):
    """Midpoints of interfaces between unlike 1 km cells, in xyz order."""
    chunks = []
    for axis in range(3):
        pts = np.column_stack(np.nonzero(np.diff(mask, axis=axis))).astype(float) + 0.5
        pts[:, axis] += 0.5
        chunks.append(pts[:, ::-1])
    return np.concatenate(chunks)


def _project_fault(mask):
    points = _face_points(mask)
    if len(points) < 3:
        raise UnsupportedTopology("unresolved fault plane")
    mean = points.mean(0)
    cloud = points - mean
    n = np.linalg.eigh(cloud.T @ cloud)[1][:, 0]
    if np.linalg.norm(n[:2]) < 1e-8:
        raise UnsupportedTopology("horizontal fault")
    n = n / np.linalg.norm(n[:2])
    if n[2] > 0:
        n = -n
    theta = np.arctan2(n[1], n[0])
    offset = (mean - [100, 100, 15]) @ n
    # Slip is fitted jointly to all horizon transitions below.
    return [float(theta), float(offset), float(-n[2]), 0.0]


def _side(fault):
    theta, offset, kappa, _ = fault
    along = (X - 100) * np.cos(theta) + (Y - 100) * np.sin(theta)
    return along > offset + kappa * (Z - 15)


def _harmonics(x, y, z):
    """Real orthonormal tesseral harmonics ordered by l=2,3 then m=-l,...,l."""
    r = np.sqrt(x * x + y * y + z * z)
    safe = np.where(r == 0, 1, r)
    a, b, c = x / safe, y / safe, z / safe
    aa, bb, cc = a * a, b * b, c * c
    return r, (
        1.09254843059 * a * b,
        1.09254843059 * b * c,
        0.31539156525 * (3 * cc - 1),
        1.09254843059 * a * c,
        0.54627421530 * (aa - bb),
        0.59004358993 * b * (3 * aa - bb),
        2.89061144264 * a * b * c,
        0.45704579946 * b * (5 * cc - 1),
        0.37317633259 * c * (5 * cc - 3),
        0.45704579946 * a * (5 * cc - 1),
        1.44530572132 * c * (aa - bb),
        0.59004358993 * a * (aa - 3 * bb),
    )


def _project_body(mask):
    occupied = np.column_stack(np.nonzero(mask))[:, ::-1] + 0.5
    if len(occupied) < 12:
        raise UnsupportedTopology("unresolved body")
    center = occupied.mean(0)
    # A uniform solid ellipsoid has Cov_ii = r_i^2 / 5.
    radii = np.sqrt(5) * occupied.std(0)
    if (radii <= 0).any():
        raise UnsupportedTopology("degenerate body")
    r, ylm = _harmonics(*((_face_points(mask) - center) / radii).T)
    coeff = np.linalg.lstsq(np.column_stack(ylm), np.log(r), rcond=None)[0]
    return np.r_[center, radii, 0.15 * np.tanh(coeff / 0.15)].tolist()


def body_inside(x, y, z, body):
    params = np.asarray(body, dtype=float)
    if (
        params.shape != (18,)
        or not np.isfinite(params).all()
        or (params[3:6] <= 0).any()
        or (abs(params[6:]) > 0.15).any()
    ):
        raise ValueError("invalid star-convex body")
    cx, cy, cz, rx, ry, rz = params[:6]
    r, ylm = _harmonics((x - cx) / rx, (y - cy) / ry, (z - cz) / rz)
    return r < np.exp(sum(a * y for a, y in zip(params[6:], ylm)))


@lru_cache(maxsize=1)
def _fit_matrices():
    # Pairwise products make fitting separable: no 40,000 x 64 design per horizon.
    b = _basis(200)
    bb = (b[:, :, None] * b[:, None, :]).reshape(200, 64)
    # Small curvature penalty to bridge gaps caused by water and intrusion.
    g = np.array([0, 1, 3, 6, 9, 12, 14, 15], dtype=float)
    d2 = np.diff(np.diff(np.eye(8), axis=0) / np.diff(g)[:, None], axis=0)
    penalty = np.kron(d2.T @ d2, np.eye(8)) + np.kron(np.eye(8), d2.T @ d2)
    return b, bb, 0.1 * penalty + 1e-8 * np.eye(64)


def _project_horizons(rank, k, fault):
    """Fit centre-to-centre transitions. Fault jumps are not stratigraphic contacts."""
    b, bb, reg = _fit_matrices()
    side = _side(fault) if fault else None
    valid = (rank[1:] == rank[:-1] + 1) & (rank[:-1] >= 0)
    if fault:
        valid &= side[1:] == side[:-1]
    zidx, iy, ix = np.nonzero(valid)
    sheets = rank[zidx, iy, ix]
    controls = np.zeros((k, 64))
    directions = np.zeros_like(controls)
    num = den = 0.0
    for j in range(k):
        keep = sheets == j
        if not keep.any():
            raise UnsupportedTopology(f"no observed transitions on interface {j}")
        z, y, x = zidx[keep], iy[keep], ix[keep]
        plane = np.zeros((200, 200))
        np.add.at(plane, (y, x), 1.0)
        gram = (bb.T @ plane @ bb).reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
        plane.fill(0)
        np.add.at(plane, (y, x), z + 1.0)
        rhs = (b.T @ plane @ b).ravel()
        controls[j] = np.linalg.solve(gram + reg, rhs)
        if fault:
            s = side[z, y, x].astype(float)
            plane.fill(0)
            np.add.at(plane, (y, x), s)
            col = (b.T @ plane @ b).ravel()
            directions[j] = np.linalg.solve(gram + reg, col)
            num += s @ (z + 1.0) - col @ controls[j]
            den += s.sum() - col @ directions[j]
    if fault:
        if den < 1e-7:
            raise UnsupportedTopology("fault slip unidentifiable in the projected layout")
        fault[3] = float(num / den)
        controls -= fault[3] * directions
    gaps = np.diff(controls, axis=0, prepend=0.0, append=30.0)
    # Smooth positivity barrier for extrapolated control points. Order and count
    # remain fixed, projection errors include this approximation.
    positive = 1e-8 + 0.1 * np.logaddexp(0.0, (gaps - MIN_GAP) / 0.1)
    return np.log(positive[:-1] / positive[-1]).reshape(k, 8, 8)


def _rock_layout(label, seafloor_m):
    """Pure A renderer. It never reads a recipe, labels, anchors or a segmentation."""
    h = np.asarray(seafloor_m, dtype=np.float64) / 1000.0
    if h.shape != (200, 200) or not np.isfinite(h).all() or np.any((h < 0) | (h >= 29.5)):
        raise ValueError("A-projection requires full external 200x200 seafloor in metres")
    levels = horizons(label["u"])
    if label["k"] != len(levels):
        raise ValueError("interface count differs from logit layout")
    f, body = label["fault"], label["body"]
    restored = Z - f[3] * _side(f) if f else Z
    water = np.clip(h - (Z - 0.5), 0.0, 1.0)
    idx = np.zeros(GRID, dtype=np.uint8)
    for level in levels:
        idx += restored >= level
    edges = np.concatenate((np.zeros_like(levels[:1]), levels, np.full_like(levels[:1], 30)))
    z0 = np.take_along_axis(edges, idx, axis=0)
    z1 = np.take_along_axis(edges, idx + 1, axis=0)
    coord = 2 * (restored - z0) / (z1 - z0) - 1
    if body:
        # Crop only the computation. The orthonormal addition theorem bounds
        # the log-radius perturbation by ||a|| sqrt(12/(4*pi)).
        ext = np.exp(np.linalg.norm(body[6:]) * np.sqrt(12 / (4 * pi)))
        sel = []
        for center, radius, n in zip(body[2::-1], body[5:2:-1], GRID):
            lo = max(0, int(np.floor(center - ext * radius)))
            hi = min(n, int(np.ceil(center + ext * radius)))
            sel.append(slice(lo, max(lo, hi)))
        zz, yy, xx = sel
        inside = body_inside(X[yy, xx], Y[yy, xx], Z[zz], body)
        idx[zz, yy, xx][inside] = label["k"] + 1
        loc = (Z[zz] - body[2]) / body[5]
        coord[zz, yy, xx][inside] = np.broadcast_to(loc, inside.shape)[inside]
    # The rock component of a mixed cell with centre in water uses the
    # shallowest actual rock. No station is injected into the predicted density.
    top = np.argmax(Z >= h, axis=0)[None]
    wet = Z < h
    idx = np.where(wet, np.take_along_axis(idx, top, axis=0), idx)
    coord = np.where(wet, np.take_along_axis(coord, top, axis=0), coord)
    return idx, np.clip(coord, -1.0, 1.0), water


def _fit_beta(idx, s, water, rho, count):
    # Solve independently for the two endpoints of beta0 + beta1*s for each unit.
    rock = 1.0 - water
    y = rho - 1000 * water

    def sums(a):
        return np.bincount(idx.ravel(), a.ravel(), minlength=count)

    w = rock**2
    total, first, second = sums(w), sums(w * s), sums(w * s * s)
    if (total < 1).any():
        raise UnsupportedTopology("empty projected unit")
    # Vanishingly small slope shrinkage stabilizes single-depth units.
    mean = sums(rock * y) / total
    slope = (sums(rock * y * s) - mean * first) / (second - first**2 / total + 1.0)
    base = mean - slope * first / total
    ends = np.stack([base - slope, base + slope], axis=1)
    # Smooth bounded shoulders for the *projection fit* (no sample clipping).
    for j, limit in ((1, ROCK_HI), (-1, ROCK_LO)):
        t = j * (ends - limit) + 100.0
        ends = np.where(t > 0.0, limit - j * 100.0 / (1.0 + np.maximum(t, 0.0) / 100.0), ends)
    return np.column_stack([ends.mean(axis=1), (ends[:, 1] - ends[:, 0]) * 0.5])


def _apply_beta(beta, idx, s, water):
    return 1000.0 * water + (1.0 - water) * (beta[idx, 0] + beta[idx, 1] * s)


def render_projection(label, seafloor_m):
    beta = np.asarray(label["beta"], dtype=float)
    if beta.shape != (label["k"] + 1 + int(bool(label["body"])), 2):
        raise ValueError("wrong number of active rock properties")
    return _apply_beta(beta, *_rock_layout(label, seafloor_m)).astype("f4")


def density_boundaries(label, numeric_merge_tol=1e-8):
    """True jumps for the stratigraphic interfaces, excluding fault and body contacts."""
    beds = np.asarray(label["beta"])[: label["k"] + 1]
    jump = (beds[1:, 0] - beds[1:, 1]) - (beds[:-1, 0] + beds[:-1, 1])
    return np.abs(jump) > numeric_merge_tol


def representation_error(rho, pred, *, forward=None, wells=None):
    """Rho/contrast residuals; optional independent field and held-out column checks."""

    def norm(a):
        return float(np.sqrt(np.mean(a * a)))

    def rel(d, ref):
        n = norm(ref)
        return norm(d) / n if n > 1e-12 else None

    rho, pred = np.asarray(rho, float), np.asarray(pred, float)
    diff = pred - rho
    residual = diff - diff.mean((1, 2), keepdims=True)
    target = rho - rho.mean((1, 2), keepdims=True)
    out = dict(
        rho_rmse=norm(diff),
        contrast_rmse=norm(residual),
        contrast_rel=rel(residual, target),
        deep_rel=rel(residual[15:], target[15:]),
    )
    if forward is not None:
        out["field_rmse"] = [norm(v) for v in forward(pred.astype("f4")) - forward(rho.astype("f4"))]
    if wells is not None:
        iy, ix = wells
        out["well_rmse"] = norm(diff[:, iy, ix])
    return out


def _a2_rock_residual(sea, fit_water, residual):
    """Fit a low-frequency 6x8x8 tensor spline in depth below seafloor, y, x.

    Fit to the mixed-cell residual. The horizontal and vertical Gram factors
    avoid constructing the 1,200,000 by 384 voxel design matrix.
    """
    b, bb, _ = _fit_matrices()
    eta = np.clip((Z - sea) / (30.0 - sea), 0.0, 1.0)
    knots = np.r_[np.zeros(3), np.linspace(0.0, 1.0, 4), np.ones(3)]
    bz = BSpline(knots, np.eye(6), 3)(eta)
    rock = 1 - fit_water
    rhs = b.T @ np.einsum("zyxp,zyx->pyx", bz, rock * residual) @ b
    local = np.einsum("zyxp,zyxq,zyx->pqyx", bz, bz, rock**2)
    gram = (bb.T @ local @ bb).reshape(6, 6, 8, 8, 8, 8)
    gram = gram.transpose(0, 2, 4, 1, 3, 5).reshape(384, 384)
    coeff = np.linalg.solve(gram + np.eye(384), rhs.ravel()).reshape(6, 8, 8)
    return np.einsum("zyxp,pyx->zyx", bz, b @ coeff @ b.T)


def partition_diagnostic(rho, meta, probes, fields=None):
    """Offline A0, A1 and A2 controls using the exact partition, never posterior inputs.

    The fitting set excludes entire probe columns. A1's local depth is measured
    within each contiguous run of true cells in a column. Multiple runs of one
    unit share physical coefficients. Only error statistics are returned.
    """
    unit = np.asarray(meta["unit_id"])
    sea = np.asarray(meta["water_bottom_km"], dtype=float)
    wet = unit == list(meta["unit_names"]).index("Water")
    if unit.shape != GRID or not np.array_equal(wet, Z < sea):
        raise ValueError("inconsistent seafloor and water segmentation")
    top = np.argmax(~wet, axis=0)[None]
    if wet[-1].any():
        raise ValueError("no rock in column")
    change = unit[1:] != unit[:-1]
    edge = np.arange(1, 30)[:, None, None]
    origin = np.zeros_like(top)
    z0 = np.maximum.accumulate(np.concatenate([origin, np.where(change, edge, 0)]), axis=0)
    stops = np.concatenate([np.where(change, edge, 30), origin + 30])
    z1 = np.minimum.accumulate(stops[::-1], axis=0)[::-1]
    s = 2 * (Z - z0) / (z1 - z0) - 1
    # Mixed cells use the rock properties at the shallowest rock centre.
    s = np.where(wet, np.take_along_axis(s, top, axis=0), s)
    rock = np.where(wet, np.take_along_axis(unit, top, axis=0), unit)
    ids = np.unique(rock)
    idx = np.searchsorted(ids, rock)
    water = np.clip(sea - (Z - 0.5), 0.0, 1.0)
    fit_water = water.copy()
    iy, ix = probes
    fit_water[:, iy, ix] = 1.0  # Set regression weights to zero at every held-out cell.
    results = {}

    def evaluate(name, material):
        pred = 1000 * water + (1.0 - water) * material
        values = representation_error(rho, pred, wells=probes)
        active = material[water < 1]
        values["out_of_range_rock_fraction"] = float(np.mean((active < ROCK_LO) | (active > ROCK_HI)))
        if fields is not None:
            from gravity_bayes.physics.operator import GravityOperator

            residual = GravityOperator().forward(torch.from_numpy(pred)).numpy() - fields
            values["field_rmse_gz_gxz_gyz_gzz"] = np.sqrt(np.mean(residual**2, (1, 2))).tolist()
        results.update({f"{name}_{key}": value for key, value in values.items()})
        return pred

    beta0 = _fit_beta(idx, np.zeros_like(s), fit_water, rho, len(ids))
    evaluate("A0", beta0[idx, 0])
    beta1 = _fit_beta(idx, s, fit_water, rho, len(ids))
    a1 = beta1[idx, 0] + beta1[idx, 1] * s
    pred = evaluate("A1", a1)
    # One shared, smooth residual field across the volume. It is deliberately
    # not exposed to the A1 renderer, targets, or posterior.
    evaluate("A2", a1 + _a2_rock_residual(sea, fit_water, rho - pred))
    return results


def project(rho, meta):
    """Offline supervised target extraction. Uses no raw recipe or original anchor."""
    names = list(map(str, meta["unit_names"]))
    unit = np.asarray(meta["unit_id"])
    if unit.shape != GRID or np.shape(rho) != GRID or not np.isfinite(rho).all():
        raise ValueError("expected finite 30x200x200 density and segmentation")
    if "Cover1" in names or "Lower1" in names:
        raise UnsupportedTopology("multiple groups")
    beds = [n for n in names if n not in ("Water", "Body", "Slip", "Basement")]
    k = len(beds)
    if not 1 <= k <= 8 or "Basement" not in names:
        raise UnsupportedTopology("unrecognized stack")
    if not any(
        beds == [f"{prefix}{i + 1}" for i in range(k)] for prefix in ("Sediment", "Series", "Fold")
    ):
        raise UnsupportedTopology("unrecognized layer order")
    if any(names.count(n) > 1 for n in names):
        raise UnsupportedTopology("nonunique unit names")
    rank = np.full(len(names), -1, dtype=np.int8)
    for i, name in enumerate(beds + ["Basement"]):
        rank[names.index(name)] = i
    fault = _project_fault(meta["fault_block"]) if "Slip" in names else None
    body = _project_body(unit == names.index("Body")) if "Body" in names else None
    u = _project_horizons(rank[unit], k, fault)
    out = dict(target_kind="projection", version=VERSION, k=k, fault=fault, body=body, u=u.tolist())
    h = np.asarray(meta["water_bottom_km"], dtype=float) * 1000
    idx, s, water = _rock_layout(out, h)
    beta = _fit_beta(idx, s, water, rho, k + 1 + int(body is not None))
    out["beta"] = beta.tolist()
    out["metrics"] = representation_error(rho, _apply_beta(beta, idx, s, water))
    out["metrics"]["constant_rmse"] = float(
        np.sqrt(np.mean((_apply_beta(beta, idx, 0.0, water) - rho) ** 2))
    )
    out["metrics"]["visible_density_contacts"] = int(density_boundaries(out).sum())
    return out


# Fixed layout, active-coordinate density only. Beta endpoints use a logit
# transform. The fault and body each occupy a fixed optional block.
BETA_DIM, FAULT_DIM, BODY_DIM = 20, 4, 18
SCALARS = BETA_DIM + FAULT_DIM + BODY_DIM
LOWER = np.array([ROCK_LO] * 20 + [-pi, -80, 0, -15] + [0] * 6 + [-0.15] * 12)
UPPER = np.array([ROCK_HI] * 20 + [pi, 80, 2, 15] + [200, 200, 30, 100, 100, 15] + [0.15] * 12)


def _pack(label):
    """Physical coefficient density w.r.t. d(beta0,beta1) d(fault,body) du."""
    if label["target_kind"] != "projection" or label["version"] != VERSION:
        raise ValueError("A requires the matching projection target, never a native recipe")
    k, fault, body = label["k"], label["fault"], label["body"]
    if k not in (4, 5, 6, 7) or (fault and (k < 6 or body)):
        raise UnsupportedTopology("outside the supported GemPy projection prior")
    n = k + 1 + int(body is not None)
    beta = np.asarray(label["beta"], dtype=float)
    u = np.asarray(label["u"], dtype=float)
    if beta.shape != (n, 2) or u.shape != (k, 8, 8):
        raise ValueError("label dimensions disagree with active layout")
    physical = 0.5 * (UPPER + LOWER)
    physical[: 2 * n] = (beta[:, :1] + beta[:, 1:] * [-1.0, 1.0]).ravel()
    if fault is not None:
        physical[20:24] = fault
    if body is not None:
        physical[24:] = body
    if (
        not np.isfinite(physical).all()
        or not np.isfinite(u).all()
        or not ((LOWER < physical) & (physical < UPPER)).all()
    ):
        raise ValueError("projection outside open support; do not jitter or clip")
    active = np.arange(SCALARS) < 2 * n
    active[20:24] = fault is not None
    active[24:] = body is not None
    q = (physical - LOWER) / (UPPER - LOWER)
    scalar = np.log(q / (1.0 - q))
    log_jac = n * log(2.0) - np.log((UPPER - LOWER) * q * (1.0 - q))[active].sum()
    # Compress extrapolated controls without dropping their likelihood or fixing tails.
    field = np.zeros((8, 8, 8))
    field[:k] = np.arcsinh(u)
    log_jac -= 0.5 * np.log1p(u * u).sum()
    return (k, int(fault is not None), int(body is not None)), scalar, field, log_jac


def _unpack(code, scalar, field):
    from scipy.special import expit

    k, f, b = map(int, code)
    n = k + 1 + b
    physical = LOWER + (UPPER - LOWER) * expit(scalar.astype(float))
    pairs = physical[: 2 * n].reshape(n, 2)
    beta = np.stack([pairs.mean(axis=1), (pairs[:, 1] - pairs[:, 0]) * 0.5], axis=1)
    return dict(
        target_kind="projection",
        version=VERSION,
        k=k,
        fault=physical[20:24].tolist() if f else None,
        body=physical[24:].tolist() if b else None,
        u=np.sinh(field[:k].astype(float)).tolist(),
        beta=beta.tolist(),
    )


def _active(code):
    k, f, b = code.unbind(-1)
    arange = torch.arange(SCALARS, device=k.device)
    scalars = arange < (2 * (k + 1 + b))[:, None]
    scalars[:, 20:24] = f.bool()[:, None]
    scalars[:, 24:] = b.bool()[:, None]
    fields = arange[:8][None, :] < k[:, None]
    return scalars, fields[:, :, None, None]


class _SurfaceCoupling(nn.Module):
    """One RQ coupling, conditioning only on unchanged, active spatial entries."""

    def __init__(self, i, context_dim, width, bins):
        super().__init__()
        c, y, x = torch.meshgrid(*([torch.arange(8)] * 3), indexing="ij")
        select = c if i % 2 else x + y
        self.register_buffer("select", select % 2 == (i // 2) % 2)
        self.conv1 = nn.Conv2d(8, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Conv2d(width, 8 * (3 * bins - 1), 3, padding=1)
        self.film = nn.Linear(context_dim, 4 * width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, h, active, inverse=False):
        from .flow import rqs

        update = self.select & active
        x = x.masked_fill(~active, 0.0)
        a, b, c, d = self.film(h)[:, :, None, None].chunk(4, dim=1)
        u = F.silu(self.conv1(x.masked_fill(update, 0.0)) * (1 + a) + b)
        u = F.silu(self.conv2(u) * (1 + c) + d)
        params = self.out(u).reshape(len(x), 8, -1, 8, 8).movedim(2, -1)
        y, ld = rqs(x, params, inverse=inverse)
        return torch.where(update, y, x), ld.masked_fill(~update, 0.0).flatten(1).sum(1)


class SurfaceFlow(nn.Module):
    """RQ spline flow on K independent 8x8 gap-logit fields conditioned on the scalars."""

    def __init__(self, context_dim, layers=8, width=64, bins=8):
        super().__init__()
        self.layers = nn.ModuleList(_SurfaceCoupling(i, context_dim, width, bins) for i in range(layers))

    def transform(self, x, context, active, inverse=False):
        total = x.new_zeros(len(x))
        for layer in reversed(self.layers) if inverse else self.layers:
            x, ld = layer(x, context, active, inverse)
            total = total + ld
        return x, total

    def log_prob(self, x, context, active):
        z, ld = self.transform(x, context, active)
        normal = -0.5 * (z.square() + log(2 * pi))
        return ld + normal.masked_fill(~active, 0.0).flatten(1).sum(1)

    def sample(self, context, active, generator):
        z = torch.randn((len(context), 8, 8, 8), device=context.device, generator=generator)
        return self.transform(z, context, active, inverse=True)[0]


def _head(width, categories):
    return nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, categories))


class AProjection(nn.Module):
    """Discrete grammar, conditional scalar flow, then conditional spatial flow."""

    def __init__(self, encoder):
        super().__init__()
        from .flow import MaskedFlow

        self.encoder = encoder
        self.count_head = _head(256, 4)
        self.fault_head = _head(256 + 4, 2)
        self.body_head = _head(256 + 4 + 1, 2)
        self.embedding = nn.Embedding(16, 32)
        self.scalar_flow = MaskedFlow(SCALARS, 288, layers=12, bins=8, hidden=256)
        self.surface_flow = SurfaceFlow(288 + SCALARS)

    def encode_condition(self, condition):
        if not bool(condition.seafloor_mask.all()):
            raise ValueError("A-projection requires external seafloor (C1/C2)")
        if condition.profile not in {"C1", "C2"} or bool(condition.exact_mask.any()):
            raise ValueError("A-projection v1 accepts soft wells only")
        return dict(h=self.encoder(condition)["h"].float(), seafloor=condition.seafloor)

    def _discrete(self, h, code=None, generator=None):
        def pick(logits, i):
            p = F.log_softmax(logits, dim=-1)
            if code is None:
                j = torch.multinomial(p.exp(), 1, generator=generator)[:, 0]
            else:
                j = code[:, i] - (4 if i == 0 else 0)
            return j, p.gather(1, j[:, None]).squeeze(1)

        idx, lpk = pick(self.count_head(h), 0)
        hk = torch.cat([h, F.one_hot(idx, 4).float()], dim=1)
        # Supported empirical topologies are prescribed by the GemPy generator.
        f_logits = self.fault_head(hk)
        f_logits = torch.stack([f_logits[:, 0], f_logits[:, 1].masked_fill(idx < 2, -torch.inf)], 1)
        f, lpf = pick(f_logits, 1)
        b_logits = self.body_head(torch.cat([hk, f[:, None].float()], dim=1))
        b_logits = torch.stack([b_logits[:, 0], b_logits[:, 1].masked_fill(f.bool(), -torch.inf)], 1)
        b, lpb = pick(b_logits, 2)
        d = torch.stack([idx + 4, f, b], dim=1)
        embedding = self.embedding(4 * idx + 2 * f + b)
        return d, torch.cat([h, embedding], dim=1), lpk + lpf + lpb

    def log_prob(self, target, context):
        labels = target.labels if hasattr(target, "labels") else target
        h = context["h"]
        if len(labels) != len(h):
            raise ValueError("condition and target batch sizes disagree")
        args = list(zip(*(_pack(label) for label in labels)))
        code, x, u, jac = [
            torch.as_tensor(np.stack(values), dtype=dtype, device=h.device)
            for values, dtype in zip(args, (torch.long, torch.float32, torch.float32, torch.float32))
        ]
        with torch.autocast(device_type=h.device.type, enabled=False):
            _, hd, discrete = self._discrete(h.float(), code)
            sm, um = _active(code)
            xs = x.masked_fill(~sm, 0.0)
            scalar_lp = self.scalar_flow.log_prob(xs, hd, sm)
            field_lp = self.surface_flow.log_prob(u, torch.cat([hd, xs], dim=1), um)
            return discrete + scalar_lp + field_lp + jac

    def loss(self, condition, target, generator=None):
        return -self.log_prob(target, self.encode_condition(condition)).mean()

    @torch.no_grad()
    def sample(self, context, n_samples, seed):
        if n_samples < 1:
            raise ValueError("expected at least one sample")
        h = context["h"]
        rng = torch.Generator(device=h.device).manual_seed(seed)
        rows = []
        with torch.autocast(device_type=h.device.type, enabled=False):
            for _ in range(n_samples):
                d, hd, _ = self._discrete(h.float(), generator=rng)
                sm, um = _active(d)
                x = self.scalar_flow.sample(hd, sm, rng).masked_fill(~sm, 0.0)
                u = self.surface_flow.sample(torch.cat([hd, x], dim=1), um, rng)
                rows.append(
                    [_unpack(*v) for v in zip(d.cpu().numpy(), x.cpu().numpy(), u.cpu().numpy())]
                )
        return rows

    def iter_render(self, samples, context):
        """CPU reference renderer. Stream one S x B row at a time."""
        h = context["seafloor"].detach().float().cpu().numpy()
        for row in samples:
            if len(row) != len(h):
                raise ValueError("condition and sample batch sizes disagree")
            fields = [render_projection(label, sea.squeeze()) for label, sea in zip(row, h)]
            yield torch.from_numpy(np.stack(fields))

    def render(self, samples, context):
        return torch.stack(list(self.iter_render(samples, context)))


def _project_file(task):
    """Project exactly one indexed parent. Never persist a raw segmentation or recipe."""
    import resource
    from hashlib import sha256
    from io import BytesIO

    root, row, checks, true_partition = task
    record = {key: row[key] for key in ("id", "split", "scenario")}

    def load(key):
        raw = (root / row[key]).read_bytes()
        if sha256(raw).hexdigest() != row[key + "_sha256"]:
            raise ValueError(f"{key} hash mismatch")
        return np.load(BytesIO(raw), allow_pickle=False)

    try:
        rho = load("density")
        with load("metadata") as meta:
            if meta["model"].item() != row["id"] or meta["split"].item() != row["split"]:
                raise ValueError("metadata identity mismatch")
            label = project(rho, meta)
            _pack(label)  # Check all log-density transforms before training.
            if checks:
                from gravity_bayes.physics.operator import GravityOperator

                h = meta["water_bottom_km"].astype(float) * 1000
                pred = render_projection(label, h)
                fields = GravityOperator().forward(torch.from_numpy(pred).double()).numpy()
                observed = load("fields")
                residual = fields - observed
                available = np.ones(GRID[1:], dtype=bool)
                available[meta["station_iy"], meta["station_ix"]] = False
                # These probes exclude input wells. The projected labels still use
                # the entire truth volume, so this is a representation diagnostic.
                iy, ix = np.where(available)
                probes = np.linspace(0, len(iy) - 1, 32, dtype=int)
                point_delta = (pred - rho)[:, iy[probes], ix[probes]].astype(float)
                label["metrics"].update(
                    probe32_rmse=float(np.sqrt(np.mean(point_delta**2))),
                    field_rmse_gz_gxz_gyz_gzz=np.sqrt(np.mean(residual**2, (1, 2))).tolist(),
                )
                if true_partition:
                    record["partition_diagnostic"] = partition_diagnostic(
                        rho, meta, (iy[probes], ix[probes]), observed
                    )
        record.update(status="ok", label=label)
    except UnsupportedTopology as exc:
        record.update(status="unsupported_topology", reason=str(exc))
    except Exception as exc:
        import traceback

        record.update(
            status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
    return record, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def build_labels(
    root,
    output,
    *,
    workers=1,
    limit=None,
    checks_per_scenario=3,
    true_partition=False,
    cache_progress=None,
):
    """One manifest row per parent, with explicit exclusions and failed IDs."""
    import json
    import time
    from collections import Counter, defaultdict
    from contextlib import nullcontext
    from hashlib import sha256
    from multiprocessing import get_context
    from pathlib import Path

    from gravity_bayes.data.audit import read_index, write

    start = time.monotonic()
    root, output = Path(root), Path(output)
    if workers < 1 or (limit is not None and limit < 1) or checks_per_scenario < 0:
        raise ValueError("invalid projection job limits")
    output.parent.mkdir(exist_ok=True, parents=True)
    summary_path = output.with_suffix(".summary.json")
    if output.exists() or summary_path.exists():
        raise FileExistsError(f"use a new projection output path: {output}")
    seen = Counter()
    counts, split, scene = Counter(), defaultdict(Counter), defaultdict(Counter)
    metrics = defaultdict(lambda: defaultdict(list))
    tasks = []
    for row in read_index(root)[:limit]:
        check = row["split"] == "train" and seen[row["scenario"]] < checks_per_scenario
        seen[row["scenario"]] += int(check)
        tasks.append((root, row, check, true_partition))
    if not tasks or len({r["id"] for _, r, _, _ in tasks}) != len(tasks):
        raise ValueError("empty or duplicate projection IDs")

    def ready_tasks():
        # Optional concurrent staging. cache_check publishes complete, hash-checked
        # cohorts of 100. Each worker also verifies its input hashes independently.
        if cache_progress is None:
            yield from tasks
            return
        if limit is not None:
            raise ValueError("cache staging requires the entire index")
        index_hash = sha256((root / "index.csv").read_bytes()).hexdigest()
        cached_order = sorted((t[1] for t in tasks), key=lambda row: row["scenario"] != "1")
        stage = {r["id"]: i for i, r in enumerate(cached_order, 1)}
        last_ready = 0
        last_progress = time.monotonic()
        for task in tasks:
            required = stage[task[1]["id"]]
            while required > last_ready:
                info = json.loads(Path(cache_progress).read_text())
                if (
                    info["errors"]
                    or info["index_sha256"] != index_hash
                    or info["verified"] != info["rows"] * 3
                ):
                    raise RuntimeError("verified staging failed or index changed")
                if last_ready < info["rows"]:
                    last_ready = info["rows"]
                    last_progress = time.monotonic()
                if time.monotonic() - last_progress > 1200:
                    raise TimeoutError("staging stopped making progress")
                if required > last_ready:
                    time.sleep(15)
            yield task

    failures = []
    peak = 0
    with (
        output.open("x", encoding="utf-8") as out,
        get_context("spawn").Pool(workers) if workers > 1 else nullcontext(None) as pool,
    ):
        stream = (
            pool.imap(_project_file, ready_tasks(), chunksize=1)
            if pool
            else map(_project_file, ready_tasks())
        )
        for i, (obj, rss) in enumerate(stream, 1):
            peak = max(peak, rss)
            status = obj["status"]
            counts[status] += 1
            split[obj["split"]][status] += 1
            scene[obj["scenario"]][status] += 1
            if status == "ok":
                values = obj["label"]["metrics"] | obj.get("partition_diagnostic", {})
                for key, value in values.items():
                    if value is not None:
                        metrics[obj["split"]][key].append(value)
            elif status == "failed":
                failures.append([obj["id"], obj["reason"]])
            out.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 100 == 0 or i == len(tasks):
                out.flush()
                print(f"projection {i}/{len(tasks)} {dict(counts)}", flush=True)
    medians = {
        group: {k: dict(n=len(v), median=np.median(v, axis=0).tolist()) for k, v in values.items()}
        for group, values in metrics.items()
    }
    report = dict(
        index_sha256=sha256((root / "index.csv").read_bytes()).hexdigest(),
        version=VERSION,
        target_kind="projection",
        scope="subset" if limit else "all",
        count=len(tasks),
        counts=counts,
        by_split=split,
        by_scenario=scene,
        metrics_by_split=medians,
        failures=failures,
        workers=workers,
        max_worker_rss_kib=peak,
        elapsed_s=round(time.monotonic() - start, 3),
        physics_checks="first training rows per scenario, excludes input wells for probes",
        checks_per_scenario=checks_per_scenario,
        true_partition_diagnostic=true_partition,
    )
    write(summary_path, report)
    if failures or not counts["ok"]:
        raise RuntimeError(f"blocked: see {summary_path}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", dest="root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--cache-progress", help="Optional audit/cache.json of the active verified cache job"
    )
    parser.add_argument("--checks-per-scenario", type=int, default=3)
    parser.add_argument(
        "--true-partition", action="store_true", help="also evaluate A0/A1/A2 on known units"
    )
    build_labels(**vars(parser.parse_args()))
