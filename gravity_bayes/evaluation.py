"""Streaming forecasts, with truth used only after sampling. All errors in physical units."""

import time
import numpy as np
import torch
from .models.a_code import pack
from .physics.operator import GravityOperator, center
from .profile import sync, guard
from .data.audit import write


def forecasts(model, context, cfg, n, seed):
    if n < 1:
        raise ValueError("empty posterior")
    if cfg.grid:
        return None, model.iter_samples(context, n, seed, steps=cfg.heun_steps)
    params = model.sample(context, n, seed)
    return params, model.iter_render(params, context)


def parameter_dict(draws):
    if isinstance(draws, list):
        return draws
    return {k: getattr(draws, k).cpu().tolist() for k in ("count", "atoms", "values")}


def intervals(samples, truth):
    # Empirical CRPS, including diagonal pairs. No Gaussian interval approximation.
    x = samples.float().sort(0).values
    n = len(x)
    coeff = (2 * torch.arange(1, n + 1, device=x.device) - n - 1).to(x) / n
    crps = (x - truth).abs().mean() - (coeff[:, None] * x).mean()
    q = torch.quantile(x, x.new_tensor([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]), dim=0)
    out = dict(crps=crps.item(), median_mae=(q[4] - truth).abs().mean().item())
    for j, k in enumerate((95, 90, 80, 50)):
        out[f"cover{k}"] = ((truth >= q[j]) & (truth <= q[-1 - j])).float().mean().item()
        out[f"width{k}"] = (q[-1 - j] - q[j]).mean().item()
    return out


def acode_diagnostics(model, ctx, draws, target):
    h, _ = ctx
    truth = pack(target.labels, h.device)
    k = int(truth.count.item())
    probs = model.count(h).softmax(-1)[0]
    result = dict(
        count_brier=float((probs - torch.eye(4, device=h.device)[k - 4]).square().sum()),
        count_correct=int(probs.argmax() == k - 4),
        count_p_true=probs[k - 4].item(),
    )
    x = draws.values[:, 0]
    a = x[:, 0] - truth.values[0, 0]
    angle = torch.atan2(a.sin(), a.cos())
    result.update(
        angle_mae_deg=angle.abs().mean().rad2deg().item(),
        seam_case=int(abs(truth.values[0, 0]) > np.pi * 0.9),
    )
    valid = draws.count[:, 0] == k
    result["same_count_draws"] = int(valid.sum())
    # Physical horizon/rock indices are comparable only within the correct count.
    if valid.sum() >= 2:
        for name, sl in [("horizon_km", slice(3, 3 + k)), ("rock_kg_m3", slice(10, 11 + k))]:
            for key, value in intervals(x[valid, sl], truth.values[0, sl]).items():
                result[f"{name}_given_n_{key}"] = value
    for key, value in intervals(x[:, 1:3], truth.values[0, 1:3]).items():
        if key.startswith("cover"):
            result["slope_alpha_" + key] = value
    return result


def physical_scores(mean, truth, c):
    op = GravityOperator()
    residual = op.forward(mean) - op.forward(truth)
    edges = torch.ones_like(residual[0], dtype=torch.bool)
    edges[10:-10, 10:-10] = False
    out = {}
    for field, x in zip(("gz", "gxz", "gyz", "gzz"), residual):
        out[field + "_rms"] = float(x.square().mean().sqrt())
        out[field + "_interior_rms"] = float(x[~edges].square().mean().sqrt())
        out[field + "_edge_rms"] = float(x[edges].square().mean().sqrt())
    if c.obs.noise.mode != "conditions_only":
        # For derived-gradient inputs only gz contributes an innovation.
        data_misfit = op.whiten(op.forward(mean)[None] - c.obs.field, c.obs.noise)
        out["whitened_rms"] = float(data_misfit.square().mean().sqrt())
    return out


@torch.no_grad()
def score_case(model, store, key, n, device, seed, output=None):
    cfg = store.cfg
    t0 = time.monotonic()
    c = store.condition([key], seed).to(device)
    sync(device)
    t1 = time.monotonic()
    ctx = model.encode_condition(c)
    sync(device)
    t2 = time.monotonic()
    draws, stream = forecasts(model, ctx, cfg, n, seed + 1000003)
    sync(device)
    t3 = time.monotonic()
    mean = torch.zeros_like(c.c_grid[0])
    m2 = torch.zeros_like(mean)
    depth = torch.arange(30, device=device)[:, None, None] * 1000 + 500
    unknown = (depth >= c.seafloor[0]) & ~c.observed_mask[0]
    # Fixed spatial subgrid for proper scores. Never infer quantiles from means.
    sub = unknown[:, 4::10, 4::10]
    pieces = []
    fine_pieces = []
    if cfg.route == "b2":
        from .models.b_latent import analyze

        # Keep only 2x2 patches for which all four pixels are unknown rock.
        fine_mask = unknown.unfold(1, 2, 2).unfold(2, 2, 2).all((-2, -1))[:, 2::5, 2::5].repeat(3, 1, 1)

        def fine(volume):
            return analyze(volume.unsqueeze(0))[1][0, :, 2::5, 2::5][fine_mask]

    for i, rho in enumerate(stream, 1):
        x = rho[0].to(device=device, dtype=torch.float32)
        diff = x - mean
        mean += diff / i
        m2 += diff * (x - mean)
        pieces.append(x[:, 4::10, 4::10][sub])
        if cfg.route == "b2":
            fine_pieces.append(fine(x))
        if output is not None:
            np.save(output / f"draw_{i:05}.npy", x.cpu().numpy(), allow_pickle=False)
    if i != n or not torch.isfinite(mean).all():
        raise RuntimeError(f"invalid sample stream {key}")
    sync(device)
    t4 = time.monotonic()
    if output is not None:
        np.save(output / "mean.npy", mean.cpu().numpy())
        np.save(output / "variance.npy", (m2 / n).cpu().numpy())
        if draws is not None:
            write(output / "parameters.json", parameter_dict(draws))
    result = dict(
        id=key,
        draws=n,
        noise_seed=seed,
        draw_seed=seed + 1000003,
        io_s=t1 - t0,
        encode_s=t2 - t1,
        parameter_sample_s=t3 - t2,
        sample_render_and_export_s=t4 - t3,
        query_voxels=int(sub.sum()),
    )
    # Inference ends here. Only the evaluator can request a label or a true volume.
    target = store.target([key], with_volume=True).to(device)
    truth = target.rho[0]
    error = mean - truth
    volume = center(error)

    def rmse(x):
        return float(x.square().mean().sqrt())

    def rel(x, y):
        return float(x.norm() / y.norm().clamp_min(1e-8))

    valid = (~c.observed_mask[0, 0]).flatten().nonzero().flatten()
    held = valid[torch.linspace(0, len(valid) - 1, 32, device=device).long()]
    result.update(
        absolute_rmse=rmse(error),
        unknown_rmse=rmse(error[unknown]),
        anomaly_rmse=rmse(volume),
        background_rmse=rmse(error.mean((-1, -2))),
        deep_anomaly_relative=rel(volume[15:], center(truth)[15:]),
        contrast_rmse=rmse(error.diff(dim=0)),
        holdout_rmse=rmse(error.flatten(1)[:, held]),
        posterior_sd=float((m2[unknown].clamp_min(0) / n).sqrt().mean()),
    )
    result.update(intervals(torch.stack(pieces), truth[:, 4::10, 4::10][sub]))
    if cfg.route == "b2":
        result.update(
            {"haar_detail_" + k: v for k, v in intervals(torch.stack(fine_pieces), fine(truth)).items()}
        )
    if cfg.route == "acode":
        result.update(acode_diagnostics(model, ctx, draws, target))
    result.update(physical_scores(mean, truth, c))
    sync(device)
    result.update(scoring_s=time.monotonic() - t4, total_s=time.monotonic() - t0)
    return result


def aggregate(rows):
    if not rows:
        raise ValueError("no evaluation cases")
    means, ci, counts = {}, {}, {}
    rng = np.random.default_rng(1729)
    # Parent bootstrap. No voxel-level pseudo-replication.
    for k in sorted(set().union(*(r.keys() for r in rows)) - {"id", "noise_seed", "draw_seed"}):
        x = np.array([r[k] for r in rows if k in r])
        means[k] = float(x.mean())
        counts[k] = len(x)
        if len(x) > 1:
            ci[k] = np.quantile(rng.choice(x, size=(500, len(x))).mean(1), [0.025, 0.975]).tolist()
    return dict(mean=means, ci95_by_parent=ci, count=counts)


@torch.no_grad()
def validate(model, store, keys, device):
    model.eval()
    cfg = store.cfg
    scores = []
    for i in range(0, len(keys), cfg.microbatch):
        ids = keys[i : i + cfg.microbatch]
        c, t = store.batch(ids, 210000 + i, device)
        loss = model.loss(c, t, torch.Generator(device=device).manual_seed(310000 + i))
        scores.extend([float(loss)] * len(ids))
    if not np.isfinite(scores).all():
        raise RuntimeError("non-finite validation")
    return float(np.mean(scores))


def evaluate(model, store, keys, n, device, file, version):
    model.eval()
    rows = []
    for i, key in enumerate(keys):
        if i % 5 == 0:
            guard(store.cfg, device, store.root)
        row = score_case(model, store, key, n, device, 710000 + int(key[1:]))
        rows.append(row)
        if len(rows) % 10 == 0:
            print("posterior", len(rows), "/", len(keys), flush=True)
    report = dict(
        aggregate(rows),
        rows=rows,
        config=store.cfg.resolve(),
        version=version,
        resources=guard(store.cfg, device, store.root),
        split_hash=store.split_hash,
        physical_check="posterior mean vs truth, all cases",
        empirical_intervals="unknown rock only, every tenth x,y from (4,4), all z",
    )
    write(file, report)
    return report["mean"]
