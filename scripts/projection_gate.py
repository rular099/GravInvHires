"""Diagnostic of low frequency density correction on fitted A geometry. Training split only."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from gravity_bayes.data.audit import read_index, write
from gravity_bayes.models.a_projection import (
    UnsupportedTopology,
    _a2_rock_residual,
    _fit_beta,
    _rock_layout,
    _pack,
    project,
    representation_error,
    ROCK_LO,
    ROCK_HI,
)
from gravity_bayes.physics.operator import GravityOperator

SCENES = (1, 2, 5, 6, 7, 8, 11)


def diagnostic(task):
    root, row = task
    if row["split"] != "train":
        raise ValueError("training data only")

    def load(key):
        raw = (root / row[key]).read_bytes()
        if sha256(raw).hexdigest() != row[key + "_sha256"]:
            raise ValueError(row["id"])
        return np.load(BytesIO(raw), allow_pickle=False)

    out = dict(id=row["id"], scenario=int(row["scenario"]))
    try:
        rho = load("density")
        fields = load("fields")
        with load("metadata") as meta:
            label = project(rho, meta)
            _pack(label)
            sea = meta["water_bottom_km"].astype(float)
            free = np.ones(sea.shape, bool)
            free[meta["station_iy"], meta["station_ix"]] = False
        # Fitted geometry only. Refit physical parameters excluding every probe.
        where = np.flatnonzero(free)
        probes = np.unravel_index(where[np.linspace(0, len(where) - 1, 32, dtype=int)], free.shape)
        ids, s, water = _rock_layout(label, sea * 1000)
        fit_water = water.copy()
        fit_water[:, probes[0], probes[1]] = 1.0
        beta = _fit_beta(ids, s, fit_water, rho, len(label["beta"]))
        a1 = beta[ids, 0] + beta[ids, 1] * s
        mixed = 1000 * water + (1 - water) * a1
        a2 = a1 + _a2_rock_residual(sea, fit_water, rho - mixed)
        for name, material in [("A1", a1), ("A2", a2)]:
            pred = 1000 * water + (1 - water) * material
            metrics = representation_error(rho, pred, wells=probes)
            active = material[water < 1]
            metrics["fraction_outside"] = float(((active < ROCK_LO) | (active > ROCK_HI)).mean())
            residual = GravityOperator().forward(torch.from_numpy(pred)).numpy() - fields
            metrics["field_rms"] = np.sqrt((residual**2).mean((1, 2))).tolist()
            out[name] = metrics
        out.update(status="ok", rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except UnsupportedTopology as exc:
        out.update(status="unsupported_topology", reason=str(exc))
    except (ValueError, RuntimeError, OSError) as exc:
        out.update(status="failed", reason=str(exc))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = Path(os.environ["CACHE_ROOT"])
    out = Path(os.environ["RUN_ROOT"]) / "audit" / f"projection_geometry_{args.count}.json"
    if out.exists() or not 1 <= args.workers <= 4 or args.count < 1:
        raise ValueError("invalid job")
    start = time.monotonic()
    records = read_index(root)
    tasks = [
        (root, row)
        for s in SCENES
        for row in [r for r in records if int(r["scenario"]) == s and r["split"] == "train"][
            : args.count
        ]
    ]
    if len(tasks) != args.count * len(SCENES):
        raise ValueError("missing indexed cases")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(diagnostic, tasks), 1):
            rows.append(result)
            if i % 10 == 0:
                print(i, result["status"], time.monotonic() - start, flush=True)
    good = [r for r in rows if r["status"] == "ok"]
    if not good:
        raise RuntimeError("no supported geometry")
    metrics = {}
    for scene in (*SCENES, "all"):
        group = [r for r in good if scene == "all" or r["scenario"] == scene]
        if not group:
            continue
        metrics[scene] = {"n": len(group)}
        for name in ("A1", "A2"):
            metrics[scene][name] = {
                k: np.median([r[name][k] for r in group], axis=0).tolist() for k in group[0][name]
            }
    report = dict(
        phase="fitted geometry with refit properties on training cases only",
        target_kind="projection",
        oracle="offline segmentation for fitting only",
        workers=args.workers,
        count=len(rows),
        usable=len(good),
        exceptions=[r for r in rows if r["status"] != "ok"],
        seconds=time.monotonic() - start,
        max_worker_rss_kib=max(r["rss"] for r in good),
        medians=metrics,
        grid_zyx=[30, 200, 200],
        spacing_m=1000,
        noise="clean stored fields",
        unphysical_A2=sum(r["A2"]["fraction_outside"] > 0 for r in good),
    )
    write(out, report)
    write(out.with_name(out.stem + "_rows.json"), rows)
    print(metrics["all"], flush=True)
    if any(r["status"] == "failed" for r in rows):
        raise RuntimeError("projection failure")


if __name__ == "__main__":
    main()
