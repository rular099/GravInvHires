"""Paired validation summary from actual completed runs, without opening any arrays or weights."""

import argparse
import json
import os
from itertools import combinations
from pathlib import Path
import numpy as np

METRICS = (
    "unknown_rmse",
    "deep_anomaly_relative",
    "contrast_rmse",
    "holdout_rmse",
    "crps",
    "cover90",
    "width90",
    "gz_rms",
    "whitened_rms",
)
INPUTS = [("S", "spatial", ""), ("F", "fourier", "_fullfft"), ("SF", "joint", "_joint")]


def read(path):
    return json.loads(path.read_text())


def signature(source):
    rows = source["rows"]
    cfg = source["config"]
    keys = [(r["id"], r["noise_seed"], r["draw_seed"], r["draws"]) for r in rows]
    if (
        len(set(k[0] for k in keys)) != 100
        or len(keys) != 100
        or any(k[3] != 32 for k in keys)
        or cfg["seed"] != 1729
        or cfg["profile"] != "C2"
        or cfg["mode"] != "gz_only"
        or cfg["heun_steps"] != 16
    ):
        raise ValueError("unexpected validation protocol")
    return source["split_hash"], cfg["noise"], keys


def paired(rows_a, rows_b):
    x = np.array([[b[k] - a[k] for k in METRICS] for a, b in zip(rows_a, rows_b, strict=True)])
    rng = np.random.default_rng(1729)
    indices = rng.integers(len(x), size=(1000, len(x)))
    confidence = np.quantile(x[indices].mean(1), [0.025, 0.975], axis=0)
    return {
        k: dict(mean=float(x[:, i].mean()), ci95=confidence[:, i].tolist())
        for i, k in enumerate(METRICS)
    }


def summary(train):
    experiments, contrasts = {}, {}
    reference = None
    for route in ("b0", "b1", "b2"):
        completed = {}
        for tag, kind, suffix in INPUTS:
            job = train / f"{route}{suffix}_gz_only_1729"
            name = route.upper() + "-" + tag
            entry = experiments[name] = dict(status="no_heartbeat")
            if not (job / "heartbeat.json").exists():
                continue
            h = read(job / "heartbeat.json")
            entry.update(status=h["status"], step=h["step"], utc=h["utc"])
            if h["status"] not in ("finished", "early_stopped"):
                continue
            with (job / "metrics.jsonl").open() as f:
                scores = [json.loads(line) for line in f if '"score"' in line and line.endswith("\n")]
            best = min(scores, key=lambda r: r["score"])
            data = read(job / f"posterior_{best['step']}.json")
            cfg = data["config"]
            if (
                cfg["route"] != route
                or cfg.get("spectrum", False)
                or cfg.get("gravity_input", "spatial") != kind
            ):
                raise ValueError("unexpected input for " + name)
            this = signature(data)
            if reference is not None and this != reference:
                raise ValueError("validation parents, noise or sampler mismatch for " + name)
            reference = this
            entry.update(
                selected_step=best["step"],
                cases=len(data["rows"]),
                mean={k: data["mean"][k] for k in METRICS},
            )
            completed[tag] = data["rows"]
        for a, b in combinations(completed, 2):
            contrasts[route.upper() + " " + b + " minus " + a] = paired(completed[a], completed[b])
    return dict(
        seed=1729,
        split="val",
        selected="minimum existing validation score",
        runs=experiments,
        paired_differences=contrasts,
        bootstrap="1000 resamples of matched validation parents",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summary(args.train or Path(os.environ["RUN_ROOT"]) / "train")
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered)
