"""Synthetic G/M algorithm checks for the MaskedFlow used by A and A-code.

The statistical problems, estimands and gates match b_benchmark. This small
calibration harness deliberately uses empirical affine preconditioning. Neither
the geological encoder nor a trained geological posterior is evaluated here.
"""

import argparse
import json
import math
import resource
import time

import torch
from torch import nn
from torch.nn import functional as F

from .b_benchmark import _gaussian_data, _quadrature, _summary
from .flow import MaskedFlow

N_TRAIN = 131072
BATCH = 256


class _Conditional(nn.Module):
    """Empirically standardized splines, optionally with sign as discrete state."""

    def __init__(self, x, y, bimodal):
        super().__init__()
        self.sign_head = None
        if bimodal:
            self.sign_head = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        # Fit only training joint draws. Neither Bayes moments nor quadrature
        # enter the predictor, transform, objective or model selection.
        z, h, _, _ = self._coords(x.double(), y.double())
        coefficients = torch.linalg.lstsq(h, z, driver="gels").solution
        residuals = z - h @ coefficients
        chol = torch.linalg.cholesky((residuals.T @ residuals) / len(z))
        self.register_buffer("coefficients", coefficients.float())
        self.register_buffer("chol", chol.float())
        self.flow = MaskedFlow(x.shape[1], h.shape[1], layers=4, bins=8, hidden=64)

    def _coords(self, x, y):
        ctx = torch.cat([torch.ones_like(y[:, :1]), y], 1)
        if self.sign_head is None:
            return x, ctx, None, torch.zeros(len(x), dtype=x.dtype)
        # M uses a single binary category, sign(log V), determined by training
        # parameters. At test time the sign must be sampled solely from y.
        sign = torch.sign(x[:, :1])
        logabs = x[:, 0].abs().log()
        z = torch.stack([logabs, x.sum(dim=1)], dim=1)
        return z, torch.cat([ctx, sign], 1), sign, -logabs

    def nll(self, x, y):
        z, h, sign, jac = self._coords(x, y)
        white = torch.linalg.solve_triangular(
            self.chol, (z - h @ self.coefficients).T, upper=False
        ).T.contiguous()
        lp = self.flow.log_prob(white, h, torch.ones_like(white, dtype=torch.bool))
        lp = lp + jac - self.chol.diagonal().log().sum()
        if sign is not None:
            lp = lp + F.logsigmoid(sign * self.sign_head(y)).squeeze(1)
        return -lp.mean()

    @torch.no_grad()
    def sample(self, y, rng):
        h = torch.cat([torch.ones_like(y[:, :1]), y], 1)
        if self.sign_head is not None:
            sign = torch.bernoulli(torch.sigmoid(self.sign_head(y)), generator=rng) * 2 - 1
            h = torch.cat([h, sign], 1)
        active = torch.ones((len(h), len(self.chol)), dtype=torch.bool)
        w = self.flow.sample(h, active, rng)
        z = h @ self.coefficients + w @ self.chol.T
        if self.sign_head is None:
            return z
        log_volume = sign[:, 0] * z[:, 0].exp()
        return torch.stack([log_volume, z[:, 1] - log_volume], dim=1)


def _fit(x, y, seed, bimodal):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = _Conditional(x, y, bimodal)
    x, y = x.float(), y.float()
    rng = torch.Generator().manual_seed(seed + 13)
    steps = 1600 if bimodal else 750
    opt = torch.optim.AdamW(net.parameters(), lr=0.003 if bimodal else 0.0008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)
    for _ in range(steps):
        i = torch.randint(len(x), (BATCH,), generator=rng)
        loss = net.nll(x[i], y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
    return net.eval(), dict(
        seed=seed,
        train=len(x),
        train_steps=steps,
        batch=BATCH,
        train_last_batch_nll=float(loss.detach()),
        trainable_parameters=sum(p.numel() for p in net.parameters()),
        affine_buffer_parameters=net.chol.numel() + net.coefficients.numel(),
    )


def _samples(model, observed, draws, seed):
    rng = torch.Generator().manual_seed(seed + 37)
    y = observed.repeat_interleave(draws, dim=0).float()
    result = torch.cat([model.sample(batch, rng) for batch in y.split(2048)])
    return result.double().reshape(len(observed), draws, -1)


def gaussian(seed, n_test=512, draws=128):
    if n_test < 500 or draws < 128:
        raise ValueError("G needs >=500 datasets and >=128 draws")
    start = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    i = torch.arange(8, dtype=torch.float64)
    dct = 0.5 * torch.cos(math.pi / 8 * i[:, None] * (i[None, :] + 0.5))
    dct[0] /= math.sqrt(2)
    operator = dct * torch.linspace(1.0, 0.15, 8, dtype=i.dtype)
    sigma = 0.35
    x, y = _gaussian_data(g, N_TRAIN, operator, sigma)
    net, report = _fit(x, y, seed, False)
    # Advance past the same path-noise draws as b_benchmark so G evaluates
    # the exact same held-out data for each training seed.
    torch.randn(x.shape, generator=g, dtype=x.dtype)
    truth, observed = _gaussian_data(g, n_test, operator, sigma)
    samples = _samples(net, observed, draws, seed)
    variance = sigma**2 / (operator.square().sum(0) + sigma**2)
    mean = (observed @ operator) * variance / sigma**2
    normalized = (samples - mean[:, None]) / variance.sqrt()
    deviations = normalized - normalized.mean(1, keepdim=True)
    cov = (deviations.transpose(1, 2) @ deviations).mean(0) / (draws - 1)
    mean_bias = normalized.mean((0, 1)).abs().max().item()
    cov_bias = (cov - torch.eye(8)).abs().max().item()
    mean_limit = 4 / math.sqrt(n_test * draws) + 0.01
    cov_limit = 4 * math.sqrt(2 / (n_test * (draws - 1))) + 0.01
    coverage = {}
    rank = (samples < truth[:, None]).sum(1)
    for p in (0.5, 0.8, 0.9, 0.95):
        k = max(1, round((draws + 1) * (1 - p) / 2))
        fraction = ((rank >= k) & (rank <= draws - k)).double().mean(1)
        expected = 1 - 2 * k / (draws + 1)
        se = float(fraction.std()) / math.sqrt(n_test)
        coverage[str(p)] = {
            "empirical": float(fraction.mean()),
            "finite_draw_expected": expected,
            "dataset_se": se,
            "pass": abs(float(fraction.mean()) - expected) < 4 * se + 0.01,
        }
    report.update(
        test=n_test,
        draws=draws,
        sigma_observation=sigma,
        max_abs_standardized_mean_bias=mean_bias,
        mean_limit=mean_limit,
        max_abs_standardized_cov_bias=cov_bias,
        cov_limit=cov_limit,
        coverage=coverage,
    )
    report["pass"] = (
        mean_bias < mean_limit
        and cov_bias < cov_limit
        and all(record["pass"] for record in coverage.values())
    )
    report["wall_seconds"] = time.perf_counter() - start
    return report


def bimodal(seed, draws=8192):
    if draws < 128 or draws % 32:
        raise ValueError("M requires >=128 samples split into 32 equal replicate groups")
    start = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.2, 0.95], [1.2, -0.95]])
    std = torch.tensor([0.25, 0.30])
    sigma = 0.30
    x = centers[torch.randint(2, (N_TRAIN,), generator=g)]
    x += torch.randn(x.shape, generator=g) * std
    y = x.sum(1, keepdim=True) + sigma * torch.randn((N_TRAIN, 1), generator=g)
    net, report = _fit(x, y, seed, True)
    test_y = torch.linspace(-0.7, 0.7, 5)
    samples = _samples(net, test_y[:, None], draws, seed)
    est = _summary(samples, samples.new_full(samples.shape[:-1], 1 / draws))
    groups = samples.reshape(len(test_y), 32, draws // 32, 2)
    se = _summary(groups, groups.new_full(groups.shape[:-1], 32 / draws)).std(1) / math.sqrt(32)
    ref = _quadrature(test_y, centers, std, sigma, 400)
    diff = float((ref - _quadrature(test_y, centers, std, sigma, 200)).abs().max())
    limits = se * 4 + se.new_tensor([0.05, 0.08])
    report.update(
        draws=draws,
        sigma_observation=sigma,
        test_log_mass=test_y.tolist(),
        statistics=["Pr(log V>0)", "corr(mass,volume)"],
        predicted=est.tolist(),
        quadrature=ref.tolist(),
        grid_refinement_delta=diff,
        replicate_se=se.tolist(),
        limits=limits.tolist(),
    )
    report["pass"] = diff < 0.001 and bool(((ref - est).abs() < limits).all())
    report["wall_seconds"] = time.perf_counter() - start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 2718, 3141])
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    start = time.perf_counter()
    data = [{"G": gaussian(seed), "M": bimodal(seed)} for seed in args.seeds]
    report = {
        "scope": "synthetic_low_dimensional_masked_rqs_only",
        "architecture": "empirical train affine + 4 conditional RQ coupling layers, 8 bins, width64",
        "records": data,
        "wall_seconds": time.perf_counter() - start,
        "cpu_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "rss_max_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "pass": all(r["G"]["pass"] and r["M"]["pass"] for r in data),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
