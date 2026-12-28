"""Pre-training acceptance tests on frozen real validation cases. No optimizer or posterior."""

import os, sys, resource, json, time
from pathlib import Path
import numpy as np
import torch
from gravity_bayes.data.audit import read_index, write
from gravity_bayes.data.conditions import make_condition, permitted_arrays, NoiseSpec, background
from gravity_bayes.models.a_code import pack, render
from gravity_bayes.physics.operator import GravityOperator, GridSpec, Survey


def prism():
    from fast_forward import prism_fields

    # Compensated positive/negative voxels at 10 km, same depth -> no layer mean.
    x = np.zeros((11, 41, 41))
    x[-1, 20, 13] = 500
    x[-1, 20, 27] = -500
    yv, xv = (np.indices((41, 41)) + 0.5) * 1000
    left = prism_fields(xv, yv, -100.0, (13000, 14000, 20000, 21000, 10000, 11000), 500.0)
    right = prism_fields(xv, yv, -100.0, (27000, 28000, 20000, 21000, 10000, 11000), -500.0)
    ref = np.stack([left[k] + right[k] for k in ["gz", "gxz", "gyz", "gzz"]])
    ref -= ref.mean((1, 2), keepdims=True)
    errs = []
    for pad in [4, 8, 16]:
        y = (
            GravityOperator()
            .forward(torch.from_numpy(x), GridSpec(shape_zyx=x.shape), Survey(pad=pad))
            .numpy()
        )
        errs.append((np.linalg.norm(y - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))).tolist())
    return errs


def check(root, audit):
    sys.path.insert(0, os.environ["GENERATOR_ROOT"])
    import gravity

    start = time.monotonic()
    np_op = gravity.operators()
    op = GravityOperator()
    labels = json.loads((audit / "labels.json").read_text())
    rows = [r for r in read_index(root) if r["split"] == "val" and r["scenario"] == "1"][:32]
    stats = []
    for i, r in enumerate(rows):
        rho = np.load(root / r["density"], allow_pickle=False)
        obs = np.load(root / r["fields"], allow_pickle=False)
        with np.load(root / r["metadata"], allow_pickle=False) as m:
            a = permitted_arrays(m, "C3-code")
            unit = m["unit_id"]
            p = m["reference_kg_m3"]
        cached = root / "M246" / f"{r['id']}.npz"
        with np.load(cached, allow_pickle=False) as bg:
            M, w = bg["M"], bg["w"]
        alternate = background(a)[0]
        differing_columns = int((abs(alternate - M).max(0) > 1.0e-6).sum())
        water = np.clip(a["water_bottom_km"].astype(float) - np.arange(30)[:, None, None], 0, 1)
        scale = (1 - water) * w
        alpha = labels[r["id"]]["alpha"]
        rock = np.where(unit == 0, np.take_along_axis(unit, (unit > 0).argmax(0)[None], axis=0), unit)
        linear = 1000 * water + (1 - water) * M + alpha * scale * (2800 - M)
        for j in np.unique(rock):
            linear += alpha * (p[j] - 2800) * scale * (rock == j)
        y, x = a["station_iy"], a["station_ix"]
        linear[:, y, x] = a["station_logs"].T
        lin_err = float(abs(linear - rho).max())
        c = make_condition([(obs, a, cached)], "C3-code", NoiseSpec(well_sigma=0, well_bias=0), 1729)
        state = pack([labels[r["id"]]], "cpu")
        pred, ids = render(state, c, True)
        pred = pred[0].numpy()
        truth = gravity.compute(rho, np_op)[1]
        fwd = gravity.compute(pred, np_op)[1]
        diff = pred.astype(float) - rho
        unknown = (unit > 0) & ~c.exact_mask[0].numpy()
        candidates = np.flatnonzero(~c.observed_mask[0, 0].numpy().ravel())
        held = np.random.default_rng(1729 + i).choice(candidates, 32, replace=False)

        def rms(x, axis=None):
            return np.sqrt((x * x).mean(axis))

        result = dict(
            id=r["id"],
            alternate_bg_columns=differing_columns,
            lin_max=lin_err,
            rho_rmse=float(rms(diff[unknown])),
            unit_mismatch=int((ids[0].numpy() != unit).sum()),
            holdout_rmse=float(rms(diff.reshape(30, -1)[:, held])),
            scene_rms=rms(fwd - truth, (1, 2)).tolist(),
            original_to_file=abs(truth - obs).max((1, 2)).tolist(),
            exact_column=bool(np.array_equal(pred[:, y, x], rho[:, y, x])),
        )
        if i < 3:
            val = op.forward(torch.from_numpy(rho).double()).numpy()
            low = op.forward(torch.from_numpy(rho)).numpy()
            result.update(
                torch64_max=float(abs(val - truth).max()),
                torch32_rel=float(np.linalg.norm(low - truth) / np.linalg.norm(truth)),
            )
        stats.append(result)
        if i % 8 == 0:
            print(i, result, flush=True)
    errors = prism()
    # Prespecified validation thresholds. Grid logs retained solely for C3 conditions,
    # independent holdouts use 20 kg/m3 as the design scale of a new soft measurement.
    limits = dict(
        unknown_rock_rmse=5,
        field_rms=[0.01, 0.1, 0.1, 0.1],
        independent_column_rmse=4,
        stored_max=2e-5,
        linear_max=0.00013,
        torch64_max=1e-8,
        torch32_rel=1e-4,
    )
    gate = all(
        s["rho_rmse"] <= 5
        and s["holdout_rmse"] <= 4
        and s["exact_column"]
        and np.all(np.array(s["scene_rms"]) <= limits["field_rms"])
        and s["lin_max"] < 0.00013
        for s in stats
    )
    physics = all(
        max(s["original_to_file"]) <= 2e-5
        and s.get("torch64_max", 0) < 1e-8
        and s.get("torch32_rel", 0) < 1e-4
        for s in stats
    )
    physics = physics and max(errors[-1]) < 0.001 and max(errors[-1]) < max(errors[0])
    result = dict(
        decoder=bool(gate and len(rows) >= 30),
        physics=bool(physics),
        prism_relative_pad4_8_16=errors,
        limits=limits,
        rows=stats,
        elapsed_s=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(audit / "representation.json", result)
    print("representation", gate, "physics", physics, "prism", errors)
    if not result["decoder"] or not physics:
        raise RuntimeError("representation/physics blocked")


if __name__ == "__main__":
    check(Path(os.environ["CACHE_ROOT"]), Path(os.environ["RUN_ROOT"]) / "audit_s1")
