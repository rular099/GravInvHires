import numpy as np
import hashlib
from pathlib import Path


def permitted_arrays(m, profile):
    if profile not in ("C0", "C1", "C2", "C2-exact", "C3-code"):
        raise ValueError(profile)
    keys = [] if profile == "C0" else ["water_bottom_km"]
    if profile not in ("C0", "C1"):
        keys += ["station_ix", "station_iy", "station_logs"]
    if profile == "C3-code":
        keys += ["selected_depth_m", "selected_density"]
        # Node runs follow column order. Do not expose station IDs to the encoder.
        starts = np.r_[
            0, 1 + np.flatnonzero(np.diff(m["selected_station_id"])), len(m["selected_depth_m"])
        ]
        return dict(**{k: m[k] for k in keys}, starts=starts)
    return {k: m[k] for k in keys}


def background(a):
    """C3 only. Use native 25m selected nodes, not the 30-point log."""
    h = a["water_bottom_km"].astype("f8")
    x, y = a["station_ix"], a["station_iy"]
    j, i = np.indices(h.shape)
    d2 = ((i.ravel()[:, None] - x) ** 2 + (j.ravel()[:, None] - y) ** 2).astype("f8")
    idx = np.argsort(d2, axis=1)[:, :5]
    weights = np.maximum(np.take_along_axis(d2, idx, axis=1), 1e-12) ** (-1.3)
    weights /= weights.sum(1, keepdims=True)
    out = np.zeros((30, h.size))
    for col, (lo, hi) in enumerate(zip(a["starts"][:-1], a["starts"][1:])):
        cells, pos = np.where(idx == col)
        floor = h[y[col], x[col]]
        level = h.ravel()[cells]
        aligned = floor + np.maximum(
            0.5, (np.arange(30)[:, None] + 0.5 - level) * (30 - floor) / (30 - level)
        )
        depth = a["selected_depth_m"][lo:hi]
        vals = a["selected_density"][lo:hi]
        out[:, cells] += np.interp(aligned * 1000, depth, vals) * weights[cells, pos]
    return out.reshape(30, *h.shape), 1 - np.exp(-d2.min(1).reshape(h.shape) / 50.0)


def prepare_background(a, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    arrays = background(a)
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f, M=arrays[0], w=arrays[1], numpy_version=np.__version__, key=background_key(a))
    path.with_suffix(".part").replace(path)


def background_key(a):
    h = hashlib.sha256(b"C3-v2")
    for k in sorted(a):
        h.update(k.encode())
        h.update(np.asarray(a[k]).tobytes())
    return h.hexdigest()
