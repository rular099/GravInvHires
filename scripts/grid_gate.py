"""Architecture checks on audited 45 arrays only, outside the training process."""

import argparse
import fcntl
import os
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from gravity_bayes.config import Config
from gravity_bayes.data.audit import write
from gravity_bayes.data.store import Store
from gravity_bayes.models.factory import build
from gravity_bayes.profile import guard
from gravity_bayes.training import identity, setup


@torch.no_grad()
def tile_errors(model, c):
    ctx = model.encode_condition(c)
    t = ctx.h.new_full((1, 1, 1, 1), 0.43)
    h = model.embedding(t, ctx)
    # A deterministic solver state from a measured C2 well grid. No clean field.
    state = ctx.values
    x, coarse = model.shared(state, h, ctx)
    actual = model(state, t, ctx)
    result = dict(radius=model.radius, halo=model.halo, core=model.core)
    for n in (200, 256):
        # Extend just the measured-case features to probe the 256 local kernel.
        # This is an algebraic test, never a 256 geology or physical forecast.
        features = x if n == 200 else F.pad(x, (0, 56, 0, 56), mode="reflect")
        full = model.patch(features, h)
        tiled = model.tiled(features, h)
        rev = model.tiled(features, h, reverse=True)
        rel = float((full - tiled).norm() / full.norm())
        order = float((rev - tiled).norm() / tiled.norm())
        if not (rel < 1e-5 and order < 1e-5):
            raise RuntimeError((n, rel, order))
        result[str(n)] = dict(relative=rel, order=order, norm=float(full.norm()))
        if n == 200:
            err = float((actual - coarse - full).norm() / full.norm())
            if not err < 1e-5:
                raise RuntimeError(("velocity", err))
            result["velocity_relative"] = err
    return result


def check(cfg, root, runs, device):
    start = time.monotonic()
    initial = setup(cfg, device, root)
    store = Store(root, runs, cfg)
    key = store.splits["train"][0]
    c, target = store.batch([key], 12345, device)
    baseline = Store(root, runs, Config.read("configs/b_grid_200.yaml"))
    if (
        baseline.split_hash != store.split_hash
        or baseline.condition([key], 12345).digest() != c.to("cpu").digest()
        or c.exact_mask.any()
        or c.background is not None
        or target.labels
    ):
        raise RuntimeError("paired C2 policy violation")
    model = build(cfg, store.scales).to(device)
    model.eval()
    if cfg.route == "b1":
        diagnostic = tile_errors(model, c)
    elif cfg.route == "b2":
        from gravity_bayes.codec_audit import audit

        diagnostic = audit(model, store, c, device)
    else:
        raise ValueError(cfg.route)
    model.train()
    loss = model.loss(c, target, torch.Generator(device=device).manual_seed(577))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not (torch.isfinite(loss) and norm > 0):
        raise RuntimeError("nonfinite or missing gradient")
    grads = {}
    if cfg.gravity_input != "spatial":
        grads["spectrum"] = float(model.encoder.spectral.layers[0].weight.grad.norm())
    if cfg.route == "b1":
        grads.update(
            fno=float(model.blocks[0].weight.grad.norm()), local=float(model.head.weight.grad.norm())
        )
    if cfg.route == "b2":
        grads.update(
            details=float(model.detail_out.weight.grad.norm()),
            latent=float(model.head.weight.grad.norm()),
        )
    if not all(x > 0 for x in grads.values()):
        raise RuntimeError(("inactive path", grads))
    report = dict(
        passed=True,
        train_key=key,
        split_hash=store.split_hash,
        code_hash=identity(store)["code_hash"],
        config=cfg.resolve(),
        device=str(device),
        parameters=sum(p.numel() for p in model.parameters()),
        initial=initial,
        peak=guard(cfg, device, root),
        loss=float(loss.detach()),
        grad_norm=float(norm),
        gradient_checks=grads,
        elapsed_s=time.monotonic() - start,
        optimizer_steps=0,
        diagnostic=diagnostic,
    )
    write(runs / "profiles" / f"{cfg.experiment}_gate_{device.type}.json", report)
    print(
        cfg.experiment,
        report["elapsed_s"],
        report["peak"]["rss_peak_kib"],
        grads,
        diagnostic.get("coarse_only", diagnostic),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    args = parser.parse_args()
    root, runs = (Path(os.environ[s]) for s in ("CACHE_ROOT", "RUN_ROOT"))
    device = torch.device(args.device)
    with (root / ("training.lock" if device.type == "cuda" else "cpu_checks.lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in args.configs:
            check(Config.read(path), root, runs, device)
