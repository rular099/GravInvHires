"""T06, T07, T11, T13, T15. Synthetic geometry unit checks plus opt-in real data."""

import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.ndimage import label as connected_components
from torch import nn

from gravity_bayes.models import a_projection as ap


def _flat(k=4, fault=None, body=None):
    return dict(
        target_kind="projection",
        version=ap.VERSION,
        k=k,
        fault=fault,
        body=body,
        beta=[[2200 + 80 * i, 0.0] for i in range(k + 1 + int(body is not None))],
        u=np.zeros((k, 8, 8)).tolist(),
    )


def test_order_and_boundary_convergence():
    u = np.linspace(-8, 8, 8 * 64).reshape(8, 8, 8)
    h = ap.horizons(u)
    assert np.all(np.diff(h, axis=0, prepend=0.0, append=30.0) >= ap.MIN_GAP - 1.0e-12)
    assert ap._basis(200).min() >= 0.0
    np.testing.assert_allclose(ap._basis(200).sum(-1), 1.0, atol=1e-14)
    # Odd refinement aligns centres exactly. Boundary cells must not shift.
    np.testing.assert_allclose(ap.horizons(u, 600, 600)[:, 1::3, 1::3], h, atol=1e-12)
    with pytest.raises(ap.UnsupportedTopology):
        ap.horizons(np.zeros((9, 8, 8)))


def test_mixed_water_reverse_fault_and_density_boundaries():
    m = _flat(6, fault=[0.0, 0.0, 0.6, -6.0])
    rho = ap.render_projection(m, np.full((200, 200), 2250.0))
    np.testing.assert_array_equal(rho[:2], 1000.0)
    assert rho[2, 100, 0] == 0.25 * 1000 + 0.75 * 2200
    assert np.any(np.diff(rho[:, 100, 99]) < 0)
    m["beta"][2] = m["beta"][1]
    assert ap.density_boundaries(m).sum() == m["k"] - 1


def test_star_center_and_priority():
    body = [100.5, 100.5, 15.5, 18.0, 19.0, 7.0] + [0.04] * 12
    m = _flat(body=body)
    with np.errstate(all="raise"):
        mask = ap.body_inside(ap.X, ap.Y, ap.Z, body)
    assert mask[15, 100, 100] and connected_components(mask)[1] == 1
    rho = ap.render_projection(m, np.full((200, 200), 3000.0))
    np.testing.assert_array_equal(rho[mask], m["beta"][-1][0])


def test_fit_and_reject_multi_group():
    m = _flat()
    sea = np.full((200, 200), 2.25)
    rho = ap.render_projection(m, sea * 1000)
    unit = 1 + (np.arange(30) // 6)[:, None, None] + np.zeros((1, 200, 200), int)
    unit[:2] = 0
    meta = dict(
        unit_id=unit,
        water_bottom_km=sea,
        unit_names=["Water", "Series1", "Series2", "Series3", "Series4", "Basement"],
    )
    p = ap.project(rho, meta)
    assert p["target_kind"] == "projection" and p["k"] == 4
    assert p["metrics"]["rho_rmse"] < 1e-4
    assert p["metrics"]["contrast_rel"] is None
    assert not ({"unit_id", "anchor", "model_recipe", "background_kg_m3"} & set(p))
    meta["unit_names"][1] = "Cover1"
    with pytest.raises(ap.UnsupportedTopology, match="multiple groups"):
        ap.project(rho, meta)


def test_true_partition_ablation_excludes_probes():
    # One homogeneous rock unit with a linear depth gradient. A0 must recover
    # only its mean. Perturbing held-out columns must not influence the fit.
    wet = np.broadcast_to(ap.Z < 2, ap.GRID)
    meta = dict(
        unit_id=(~wet).astype(np.uint8),
        water_bottom_km=np.full((200, 200), 2.0),
        unit_names=["Water", "Basement"],
    )
    rho = np.where(wet, 1000.0, 2200.0 + (ap.Z - 16) * 5.0)
    probes = (np.arange(200), np.arange(200))
    rho[2:, probes[0], probes[1]] += 300.0
    diag = ap.partition_diagnostic(rho, meta, probes)
    assert diag["A0_rho_rmse"] > diag["A1_rho_rmse"]
    assert diag["A1_well_rmse"] == pytest.approx(300.0 * (28 / 30) ** 0.5, abs=1e-6)
    assert diag["A2_well_rmse"] == pytest.approx(diag["A1_well_rmse"], abs=1e-6)
    assert diag["A2_out_of_range_rock_fraction"] == 0
    assert not ({"unit_id", "beta", "s"} & set(diag))


def test_a2_recovers_low_frequency_rock_trend():
    sea = 2.0 + 0.01 * ap.X
    water = np.clip(sea + 0.5 - ap.Z, 0, 1)
    eta = np.clip((ap.Z - sea) / (30.0 - sea), 0, 1)
    trend = 0.5 * (ap.Y - ap.X) * (2 * eta - 1)
    pred = ap._a2_rock_residual(sea, water, trend * (1 - water))
    assert np.linalg.norm((pred - trend) * (1 - water)) < 0.01 * np.linalg.norm(trend * (1 - water))


def test_physical_coordinate_roundtrip():
    body = [100.5, 100.5, 15.5, 18.0, 19.0, 7.0] + [0.04] * 12
    for a in [_flat(), _flat(7, body=body), _flat(6, [3.14, 20.0, 0.4, -6.0])]:
        code, x, u, log_jac = ap._pack(a)
        assert np.isfinite(log_jac)
        b = ap._unpack(code, x, u)
        for key in ("u", "beta", "fault", "body"):
            if a[key] is not None:
                np.testing.assert_allclose(b[key], a[key], atol=1e-9)
    with pytest.raises(ap.UnsupportedTopology):
        ap._pack(_flat(6, [0.0, 0.0, 0.6, -6.0], body))


def test_surface_inverse_mask_and_logdet():
    torch.manual_seed(3141)
    flow = ap.SurfaceFlow(8, layers=4, width=8)
    with torch.no_grad():
        for layer in flow.layers:
            layer.out.weight.normal_(std=0.02)
    h = torch.randn(2, 8)
    x = torch.randn(2, 8, 8, 8)
    mask = (torch.arange(8)[None, :] < torch.tensor([[4], [7]]))[:, :, None, None]
    z, ld = flow.transform(x, h, mask)
    back, rev = flow.transform(z, h, mask, inverse=True)
    assert (x.masked_fill(~mask, 0.0) - back).abs().max().item() < 1.0e-5
    torch.testing.assert_close(ld, -rev, atol=2e-5, rtol=5e-5)
    assert torch.equal(flow.log_prob(x, h, mask), flow.log_prob(x.masked_fill(~mask, 1e5), h, mask))
    # Finite active subspace, compare the analytic log-Jacobian to autograd.
    flow = flow.double()
    sparse = torch.zeros_like(x[:1], dtype=torch.bool)
    sparse[:, :2, 3:5, 3:5] = True

    def small(v):
        full = torch.zeros_like(sparse, dtype=v.dtype).masked_scatter(sparse, v)
        out, jac = flow.transform(full, h[:1].double(), sparse)
        return out[sparse], jac

    v = x[:1][sparse].double()
    explicit = torch.autograd.functional.jacobian(lambda a: small(a)[0], v)
    np.testing.assert_allclose(
        torch.linalg.slogdet(explicit).logabsdet.item(), small(v)[1].item(), atol=1e-9
    )


class _Dummy(nn.Module):
    def forward(self, condition):
        return dict(h=condition.h)


def test_joint_posterior_reproducible_and_condition_separated():
    torch.manual_seed(1729)
    net = ap.AProjection(_Dummy())
    c = SimpleNamespace(
        profile="C2",
        h=torch.randn(2, 256),
        exact_mask=torch.zeros(2, dtype=torch.bool),
        seafloor_mask=torch.ones(2, dtype=torch.bool),
        seafloor=torch.full((2, 1, 200, 200), 2000.0),
    )
    target = SimpleNamespace(labels=[_flat(), _flat(6, [0.0, 0.0, 0.6, -6.0])])
    loss = net.loss(c, target)
    assert torch.isfinite(loss)
    loss.backward()
    for layer in (net.scalar_flow, net.surface_flow, net.count_head, net.body_head, net.fault_head):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0.0
            for p in layer.parameters()
        )
    ctx = net.encode_condition(c)
    draws = net.sample(ctx, 2, 999)
    assert draws == net.sample(ctx, 2, 999)
    assert draws != net.sample(ctx, 2, 1000)
    assert torch.isfinite(net.log_prob(draws[0], ctx)).all()
    assert net.render(draws[:1], ctx).shape == (1, 2, 30, 200, 200)
    c.profile = "C3-code"
    with pytest.raises(ValueError, match="soft"):
        net.encode_condition(c)
    c.profile = "C2"
    c.exact_mask[0] = True
    with pytest.raises(ValueError, match="soft"):
        net.encode_condition(c)
    c.seafloor_mask[1] = False
    with pytest.raises(ValueError, match="seafloor"):
        net.encode_condition(c)


def test_real_indexed_labels():
    if not os.getenv("DATA_ROOT"):
        pytest.skip("DATA_ROOT is required for the real file check")
    root = Path(os.environ["DATA_ROOT"])
    with (root / "index.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[:12]
    for r in rows:
        for key in ["density", "metadata"]:
            assert hashlib.sha256((root / r[key]).read_bytes()).hexdigest() == r[key + "_sha256"]
        rho = np.load(root / r["density"], allow_pickle=False)
        with np.load(root / r["metadata"], allow_pickle=False) as meta:
            if int(r["scenario"]) in {3, 4, 9, 10, 12}:
                with pytest.raises(ap.UnsupportedTopology):
                    ap.project(rho, meta)
                continue
            proj = ap.project(rho, meta)
            recovered = ap.render_projection(
                json.loads(json.dumps(proj, allow_nan=False)),
                meta["water_bottom_km"].astype(float) * 1000,
            )
        err = ap.representation_error(rho, recovered)
        assert err["rho_rmse"] == pytest.approx(proj["metrics"]["rho_rmse"], abs=1e-3)
        assert np.isfinite(ap._pack(proj)[3])


def test_blocked_staging(tmp_path):
    # A staging error must stop at the manifest boundary, before workers read a sample.
    (tmp_path / "index.csv").write_text("id,scenario,split\nD00001,1,train\n")
    progress = tmp_path / "cache.json"
    progress.write_text(json.dumps({"errors": ["unavailable"]}))
    with pytest.raises(RuntimeError, match="verified staging"):
        ap.build_labels(tmp_path, tmp_path / "labels.jsonl", cache_progress=progress)
