"""CPU algorithm checks for conditional FM and the B0 Heun solver.

These are explicitly synthetic, low-dimensional tests. Neither network here is
the 200×200 velocity U-Net, and neither score estimates geological performance.
Run with python -m gravity_bayes.models.b_benchmark (JSON on standard output).
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time

import torch
from torch import Tensor, nn

from .b_grid import flow_path, heun, velocity_loss


def _velocity_draws(velocity, noise: Tensor, steps: int) -> Tensor:
    state = noise[:, :, None, None]
    return heun(
        lambda x, t: velocity(x.flatten(1), t.flatten(1))[:, :, None, None],
        state, torch.zeros_like(state, dtype=torch.bool), torch.zeros_like(state), steps,
    ).flatten(1)


def _gaussian_data(g: torch.Generator, n: int, operator: Tensor, sigma: float):
    x = torch.randn((n, 8), generator=g, dtype=torch.float64)
    y = x @ operator.T + sigma * torch.randn(x.shape, generator=g, dtype=x.dtype)
    return x, y


@torch.no_grad()
def gaussian(seed: int, n_test: int = 512, draws: int = 128, steps: int = 32) -> dict:
    """Learn a time-varying linear conditional velocity by empirical FM regressions."""
    if n_test < 500 or draws < 128:
        raise ValueError("G benchmark needs >=500 datasets and >=128 draws")
    g = torch.Generator().manual_seed(seed)
    # A dense, depth-attenuating linear operator. The posterior is evaluated
    # only after training. Piecewise linear interpolation links time knots.
    i = torch.arange(8, dtype=torch.float64)
    dct = 0.5 * torch.cos(math.pi / 8 * i[:, None] * (i[None, :] + 0.5))
    dct[0] /= math.sqrt(2)
    operator = dct * torch.linspace(1.0, 0.15, 8, dtype=i.dtype)
    sigma = 0.35
    train_count, segments = 131072, 64
    x, y = _gaussian_data(g, train_count, operator, sigma)
    eps = torch.randn(x.shape, generator=g, dtype=x.dtype)
    weights = []
    # Each knot optimizes the same squared conditional flow objective as B0.
    # Paired draws across times reduce Monte Carlo jitter in the interpolant.
    for k in range(segments + 1):
        t = x.new_full((train_count, 1, 1, 1), k / segments)
        state, u = flow_path(
            x[:, :, None, None], eps[:, :, None, None], t,
            torch.zeros_like(t, dtype=torch.bool).expand(-1, 8, 1, 1),
            torch.zeros_like(t).expand(-1, 8, 1, 1), 0.0,
        )
        design = torch.cat([state.flatten(1), y], dim=1)
        weights.append(torch.linalg.lstsq(design, u.flatten(1), driver="gels").solution)
    w = torch.stack(weights)
    truth, observed = _gaussian_data(g, n_test, operator, sigma)
    repeated = observed.repeat_interleave(draws, dim=0)

    def velocity(state, t):
        pos = float(t[0, 0]) * segments
        j = min(math.floor(pos), segments - 1)
        return torch.cat([state, repeated], dim=1) @ torch.lerp(w[j], w[j + 1], pos - j)

    samples = _velocity_draws(
        velocity, torch.randn((n_test * draws, 8), generator=g, dtype=x.dtype), steps
    ).view(n_test, draws, 8)
    variance = sigma**2 / (operator.square().sum(0) + sigma**2)
    mean = (observed @ operator) * variance / sigma**2
    normalized = (samples - mean[:, None]) / variance.sqrt()
    deviations = normalized - normalized.mean(1, keepdim=True)
    cov = (deviations.transpose(1, 2) @ deviations).mean(0) / (draws - 1)
    mean_bias = normalized.mean((0, 1)).abs().max().item()
    cov_bias = (cov - torch.eye(8)).abs().max().item()
    # Four Monte Carlo standard errors plus 1% fit/ODE approximation allowance.
    mean_limit = 4 / math.sqrt(n_test * draws) + 0.01
    cov_limit = 4 * math.sqrt(2 / (n_test * (draws - 1))) + 0.01
    coverage = {}
    for p in (0.5, 0.8, 0.9, 0.95):
        # Order-statistic intervals have an exact finite-draw expected coverage.
        k = max(1, round((draws + 1) * (1 - p) / 2))
        rank = (samples < truth[:, None]).sum(1)
        fraction = ((rank >= k) & (rank <= draws - k)).double().mean(1)
        expected = 1 - 2 * k / (draws + 1)
        se = float(fraction.std()) / math.sqrt(n_test)
        coverage[str(p)] = {
            "empirical": float(fraction.mean()), "finite_draw_expected": expected,
            "dataset_se": se, "pass": abs(float(fraction.mean()) - expected) < 4 * se + 0.01,
        }
    return {
        "velocity": "empirical_FM_linear_at_65_time_knots", "parameters": w.numel(),
        "seed": seed, "train": train_count, "test": n_test, "draws": draws,
        "sigma_observation": sigma, "sigma_end": 0.0, "heun_steps": steps,
        "max_abs_standardized_mean_bias": mean_bias, "mean_limit": mean_limit,
        "max_abs_standardized_cov_bias": cov_bias, "cov_limit": cov_limit,
        "coverage": coverage,
        "pass": mean_bias < mean_limit and cov_bias < cov_limit and all(
            x["pass"] for x in coverage.values()
        ),
    }


def _summary(x: Tensor, weights: Tensor) -> Tensor:
    """x = (log volume, log density contrast), positive excess mass."""
    volume = x[..., 0].exp()
    mass = x.sum(-1).exp()
    mass_c = mass - (weights * mass).sum(-1, keepdim=True)
    vol_c = volume - (weights * volume).sum(-1, keepdim=True)
    corr = (weights * mass_c * vol_c).sum(-1) / (
        (weights * mass_c.square()).sum(-1) * (weights * vol_c.square()).sum(-1)
    ).sqrt()
    return torch.stack([(weights * (x[..., 0] > 0)).sum(-1), corr], dim=-1)


def _quadrature(test_y: Tensor, centers: Tensor, std: Tensor, noise: float, bins: int) -> Tensor:
    # Midpoint rule, integrating log-volume and log-contrast on [-3,3]^2.
    z = (torch.arange(bins, dtype=torch.float64) + 0.5) * (6.0 / bins) - 3
    grid = torch.cartesian_prod(z, z)
    log_prior = torch.logsumexp(
        -0.5 * ((grid[:, None] - centers) / std).square().sum(-1), dim=-1
    )
    weights = torch.softmax(
        log_prior - 0.5 * ((test_y[:, None] - grid.sum(-1)) / noise).square(), dim=-1
    )
    return _summary(grid, weights)


def bimodal(seed: int, train_steps: int = 5000, draws: int = 8192, steps: int = 32) -> dict:
    """Learn log-mass inversion. Compare conditional mode weights and mass-volume correlation."""
    if draws < 128 or draws % 32:
        raise ValueError("M benchmark needs >=128 draws in 32 replicate groups")
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.2, 0.95], [1.2, -0.95]])
    std = torch.tensor([0.25, 0.30])
    sigma = 0.30
    batch_size = 768
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2),
        )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, train_steps, eta_min=0.0001)
    exact = torch.zeros((batch_size, 2, 1, 1), dtype=torch.bool)
    values = torch.zeros(exact.shape)
    for _ in range(train_steps):
        x = centers[torch.randint(2, (batch_size,), generator=g)]
        x += torch.randn(x.shape, generator=g) * std
        y = x.sum(-1, keepdim=True) + sigma * torch.randn((batch_size, 1), generator=g)
        t = torch.rand((batch_size, 1, 1, 1), generator=g)
        eps = torch.randn(exact.shape, generator=g)
        state, u = flow_path(x[:, :, None, None], eps, t, exact, values, 0.0)
        v = net(torch.cat([state.flatten(1), t.flatten(1), y], dim=1))
        loss = velocity_loss(v[:, :, None, None], u, exact)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        decay.step()
    test_y = torch.linspace(-0.7, 0.7, 5)
    y = test_y.repeat_interleave(draws)[:, None]
    net.eval()
    samples = _velocity_draws(
        lambda x, t: net(torch.cat([x, t, y], dim=1)),
        torch.randn((len(y), 2), generator=g), steps,
    ).double().view(-1, draws, 2)
    est = _summary(samples, samples.new_full(samples.shape[:-1], 1 / draws))
    groups = samples.reshape(len(test_y), 32, draws // 32, 2)
    se = _summary(groups, groups.new_full(groups.shape[:-1], 32 / draws)).std(1) / math.sqrt(32)
    ref = _quadrature(test_y, centers, std, sigma, 400)
    diff = float((ref - _quadrature(test_y, centers, std, sigma, 200)).abs().max())
    # Absolute allowances for finite training and integration, plus Monte Carlo uncertainty.
    limits = se * 4 + se.new_tensor([0.05, 0.08])
    return {
        "velocity": "empirical_FM_SiLU_MLP", "parameters": sum(p.numel() for p in net.parameters()),
        "seed": seed, "train_steps": train_steps, "batch": batch_size, "draws": draws,
        "heun_steps": steps, "sigma_observation": sigma, "sigma_end": 0.0,
        "test_log_mass": test_y.tolist(), "statistics": ["Pr(log V>0)", "corr(mass,volume)"],
        "predicted": est.tolist(), "quadrature": ref.tolist(), "grid_refinement_delta": diff,
        "replicate_se": se.tolist(), "limits": limits.tolist(),
        "pass": diff < 0.001 and bool(((ref - est).abs() < limits).all()),
    }


@torch.no_grad()
def endpoint_perturbation(seed: int) -> dict:
    """Additive smoothing in the soft-well regime. By linearity F(r+d)-F(r)=F(d)."""
    from ..physics.operator import GravityOperator

    operator = GravityOperator()
    results = {}
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn((1, 30, 200, 200), generator=g, dtype=torch.float64)
    zero = torch.zeros_like(eps)
    hard = torch.zeros_like(eps, dtype=torch.bool)
    for sigma in (0.0, 0.001, 0.002):
        t = torch.ones((1, 1, 1, 1), dtype=eps.dtype)
        residual = flow_path(zero, eps, t, hard, zero, sigma)[0] * 500
        field = operator.forward(residual)
        results[str(sigma)] = {
            "density_rms_kg_m3": residual.square().mean().sqrt().item(),
            "field_rms_mGal_E_E_E": field[0].square().mean((-1, -2)).sqrt().tolist(),
        }
    return {
        "scope": "soft_grid_endpoint_additive_perturbation_only",
        "seed": seed, "shape_zyx": [30, 200, 200],
        "field_order": ["gz", "gxz", "gyz", "gzz"], "sigma_end": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=32, help="Heun steps per draw")
    parser.add_argument("--smoothing-only", action="store_true",
                        help="Only measure the soft-grid additive perturbation through the FFT operator")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    start = time.perf_counter()
    if args.smoothing_only:
        report = endpoint_perturbation(args.seed)
    else:
        g = gaussian(args.seed, steps=args.steps)
        m = bimodal(args.seed, steps=args.steps)
        report = {
            "scope": "synthetic_low_dimensional_FM_solver_checks_only",
            "G": g, "M": m, "pass": g["pass"] and m["pass"],
        }
    report.update({
        "wall_seconds": time.perf_counter() - start,
        "cpu_threads": torch.get_num_threads(), "torch": torch.__version__,
        "rss_max_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    print(json.dumps(report, indent=2, allow_nan=False))
    if report.get("pass") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
