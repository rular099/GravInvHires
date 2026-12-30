"""B2 representation diagnostic. True coefficients are only used in offline scoring."""

import torch
from .models.b_latent import analyze, synthesize, laplace_noise
from .physics.operator import GravityOperator, center


def rms(x):
    return float(x.square().mean().sqrt())


def compression_errors(rho, c, key):
    low, detail = analyze((rho - 2500) / 500)
    exact = 2500 + 500 * synthesize(low, detail)
    smooth = 2500 + 500 * synthesize(low, torch.zeros_like(detail))
    err = smooth - rho
    full = exact - rho
    deep = center(err[:, 15:]).norm() / center(rho[:, 15:]).norm().clamp_min(1e-6)
    # Interface proxy: compare the strongest vertical density transition in rock
    # below the water contact, over columns with >=50 kg/m³ contrast.
    valid = (torch.arange(29, device=rho.device)[None, :, None, None] + 0.5) * 1000 >= c.seafloor

    def strongest(x):
        return x.diff(dim=1).abs().masked_fill(~valid, -1).max(dim=1)

    amp, iz = strongest(rho)
    _, pred = strongest(smooth)
    support = amp >= 50
    op = GravityOperator()
    diagnostic = dict(
        id=key,
        density_rmse=rms(err),
        contrast_rmse=rms(err.diff(dim=1)),
        well_rmse=rms(err[c.observed_mask]),
        deep_anomaly_relative=float(deep),
        interface_columns=int(support.sum()),
        interface_mae_km=float((iz - pred).abs()[support].float().mean()) if support.any() else None,
        gz_rms=rms(op.forward(err)[:, 0]),
        exact_max=float(full.abs().max()),
        exact_gz_rms=rms(op.forward(full)[:, 0]),
    )
    if not (diagnostic["exact_max"] < 0.002 and diagnostic["exact_gz_rms"] < 0.0001):
        raise RuntimeError(("Haar inverse or forward error", diagnostic))
    return diagnostic


@torch.no_grad()
def audit(model, store, condition, device):
    # First validation case of each scenario, never test or a prior-derived model input.
    rows = []
    for scenario in range(1, 13):
        key = next(k for k in store.splits["val"] if int(store.records[k]["scenario"]) == scenario)
        c, target = store.batch([key], 710000 + int(key[1:]), device)
        rows.append(dict(scenario=scenario, **compression_errors(target.rho, c, key)))
    means = {
        k: sum(vals) / len(vals)
        for k in rows[0]
        if k not in ("scenario", "id")
        if (vals := [r[k] for r in rows if r[k] is not None])
    }
    # Independently test stochastic support at fixed latent state from soft inputs.
    ctx = model.encode_condition(condition)
    low = analyze(ctx.values)[0]
    loc, scale = model.details(low, ctx)

    def draw(rng):
        return synthesize(low, loc + scale * laplace_noise(loc, rng))

    generator = torch.Generator(device=device).manual_seed(store.cfg.seed)
    a, b = draw(generator), draw(generator)
    mean_error = float((analyze(a)[0] - low).abs().max())
    residual_rms = rms((a - b) * 500)
    if not (mean_error < 1e-5 and residual_rms > 0 and torch.isfinite(scale).all()):
        raise RuntimeError("stochastic Haar residual failed")
    return dict(
        rows=rows,
        coarse_only=means,
        fixed_state_mean_error=mean_error,
        untrained_detail_difference_rms=residual_rms,
        note="12 validation codec cases. Exact uses all coefficients only as an algebraic control. No inversion.",
    )
