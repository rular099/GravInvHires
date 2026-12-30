"""Reproducible CLI. The condition identifier addresses an audited index row."""

import argparse, fcntl, os, json, time, shutil
from pathlib import Path
from dataclasses import replace
import torch
from .config import Config
from .data.audit import audit, write
from .evaluation import forecasts, parameter_dict, evaluate
from .training import run_training, restore_model
from .profile import profile, guard, sync


def paths():
    return Path(os.environ["CACHE_ROOT"]), Path(os.environ["RUN_ROOT"])


def arguments():
    p = argparse.ArgumentParser(prog="python -m gravity_bayes.cli")
    sub = p.add_subparsers(required=True, dest="action")
    for name in ("audit", "build-labels", "audit-renderer", "profile", "train", "sample", "evaluate"):
        q = sub.add_parser(name)
        if name in ("sample", "evaluate", "train", "profile"):
            q.add_argument("--device", default="cuda:0")
        if name not in ("sample", "evaluate"):
            q.add_argument("--config", required=name != "audit", type=Path)
        if name == "build-labels":
            q.add_argument("--route", choices=["acode", "projection"])
            q.add_argument("--workers", type=int, default=2)
        if name in ("sample", "evaluate"):
            q.add_argument("--samples", type=int, default=32)
            q.add_argument("--output", type=Path)
        if name == "evaluate":
            q.add_argument("--run", type=Path, required=True)
            q.add_argument("--suite", choices=["calibration"], default="calibration")
            q.add_argument("--split", choices=["val", "test"], default="val")
            q.add_argument("--limit", type=int, default=100)
        if name == "sample":
            q.add_argument("--checkpoint", type=Path, required=True)
            q.add_argument("--condition", required=True)
            q.add_argument("--seed", type=int, default=1729)
        if name == "train":
            q.add_argument("--seed", type=int)
            q.add_argument("--resume", action="store_true")
            q.add_argument("--pilot-steps", type=int)
            q.add_argument("--run", type=Path)
        if name == "audit":
            q.add_argument("--scope", choices=["all", "s1"], default="all")
    return p.parse_args()


@torch.no_grad()
def sample(args, root, runs, device):
    model, store, version = restore_model(args.checkpoint, device, root, runs)
    cfg = store.cfg
    key = args.condition
    if key not in store.records or args.samples <= 0:
        raise ValueError("invalid ID or sample count")
    out = args.output or runs / "samples" / f"{key}_{args.seed}_{int(time.time())}"
    out.mkdir(exist_ok=False, parents=True)
    if shutil.disk_usage(out).free < cfg.min_free_disk_gib * 2**30 + 4801000 * args.samples:
        raise RuntimeError("insufficient space for draws")
    start = time.monotonic()
    c = store.condition([key], 710000 + int(key[1:])).to(device)
    context = model.encode_condition(c)
    sync(device)
    begin = time.monotonic()
    draws, stream = forecasts(model, context, cfg, args.samples, args.seed)
    if draws is not None:
        write(out / "parameters.json", parameter_dict(draws))
    import numpy as np

    mean = torch.zeros_like(c.c_grid[0])
    m2 = torch.zeros_like(mean)
    for i, draw in enumerate(stream, 1):
        x = draw[0].to(mean)
        if not torch.isfinite(x).all():
            raise RuntimeError(f"nonfinite draw {i}")
        delta = x - mean
        mean += delta / i
        m2 += delta * (x - mean)
        np.save(out / f"draw_{i:05}.npy", x.cpu().numpy(), allow_pickle=False)
    np.save(out / "mean.npy", mean.cpu().numpy())
    np.save(out / "variance.npy", (m2 / i).cpu().numpy())
    write(
        out / "manifest.json",
        dict(
            config=cfg.resolve(),
            id=key,
            code_hash=version,
            split_hash=store.split_hash,
            input_hash=c.digest(),
            samples=i,
            seed=args.seed,
            weights="equal",
            resources=guard(cfg, device, out),
            condition_and_encode_s=begin - start,
            total_s=time.monotonic() - start,
            observed_noise_seed=710000 + int(key[1:]),
            layout="S separate ZYX float32 arrays, kg/m3",
        ),
    )
    print(out)


def main():
    args = arguments()
    root, runs = paths()
    runs.mkdir(exist_ok=True, parents=True)
    if args.action == "audit":
        if args.config:
            raise ValueError("audit uses --scope and environment paths, no design YAML")
        s1 = args.scope == "s1"
        return audit(
            root, os.environ["GENERATOR_ROOT"], runs / ("audit_s1" if s1 else "audit"), scene1=s1
        )
    if getattr(args, "config", None):
        cfg = Config.read(args.config)
    if args.action == "build-labels":
        if args.route and cfg.route != args.route:
            raise ValueError("route mismatch")
        if cfg.route == "acode":
            return audit(root, os.environ["GENERATOR_ROOT"], runs / "audit_s1", scene1=True)
        if cfg.route != "projection":
            raise ValueError("B0 reads existing volumes directly")
        from .models.a_projection import build_labels

        return build_labels(root, runs / "projections.jsonl", workers=args.workers, true_partition=True)
    if args.action == "audit-renderer":
        if cfg.route != "acode":
            raise ValueError("projection diagnostics are in build-labels")
        from scripts.real_gate import check

        return check(root, runs / "audit_s1")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    with (root / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "profile":
            return profile(cfg, root, runs, device)
        if args.action == "train":
            if args.seed is not None:
                cfg = replace(cfg, seed=args.seed)
            path = (
                args.run
                or runs
                / ("train" if args.pilot_steps is None else "pilots")
                / f"{cfg.experiment}_{cfg.mode}_{cfg.seed}"
            )
            try:
                return run_training(cfg, root, runs, device, path, args.resume, args.pilot_steps)
            except Exception:
                print(
                    json.dumps(
                        dict(
                            config=cfg.resolve(),
                            last=str(path / "last.pt"),
                            checkpoint_exists=(path / "last.pt").exists(),
                        )
                    ),
                    flush=True,
                )
                raise
        if args.action == "sample":
            return sample(args, root, runs, device)
        model, store, version = restore_model(args.run / "best.pt", device, root, runs)
        keys = store.splits[args.split][: args.limit]
        out = args.output or args.run / f"{args.split}_calibration_{int(time.time())}.json"
        if out.exists() or args.limit <= 0:
            raise ValueError("output exists or invalid case count")
        print(evaluate(model, store, keys, args.samples, device, out, version))


if __name__ == "__main__":
    main()
