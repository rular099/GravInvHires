import dataclasses
import pytest
import torch
import numpy as np
from gravity_bayes.data.conditions import NoiseSpec, make_condition, permitted_arrays, Target
from gravity_bayes.models.encoder import Encoder
from gravity_bayes.physics.operator import GridSpec, GravityOperator, Survey, center


@pytest.mark.parametrize("dtype,tol", [(torch.double, 1e-9), (torch.float, 1e-4)])
def test_physics(dtype, tol):
    torch.manual_seed(7)
    op = GravityOperator()
    grid = GridSpec(shape_zyx=(3, 9, 10))
    x = torch.randn(2, 3, 9, 10, dtype=dtype, requires_grad=True)
    d = torch.randn_like(x)
    y = torch.randn(2, 4, 9, 10, dtype=dtype)
    f = lambda t: op.forward(t, grid)
    ax = f(x)
    assert torch.allclose(2 * ax + f(d), f(2 * x + d), atol=tol, rtol=tol)
    assert f(torch.arange(3, dtype=dtype).view(3, 1, 1).expand_as(x)).abs().max() < tol
    at = op.adjoint(y, grid)
    assert torch.allclose((ax * y).sum(), (at * x).sum(), atol=tol, rtol=tol)
    gradient = torch.autograd.grad((ax * y).sum(), x)[0]
    assert torch.allclose(gradient, at, atol=tol, rtol=tol)
    if dtype == torch.double:
        e = 1e-5
        fd = ((f(x + e * d) - f(x - e * d)) * y).sum() / (2 * e)
        assert ((gradient * d).sum() - fd).abs() / fd.abs() < 1e-5


def test_signs():
    rho = torch.zeros(1, 1, 21, 21, dtype=torch.double)
    rho[:, :, 10, 10] = 1000.0
    gz, gxz, gyz, gzz = GravityOperator().forward(rho, GridSpec(shape_zyx=(1, 21, 21)))[0]
    assert gz[10, 10] > 0 and gzz[10, 10] > 0
    assert gxz[10, 9] > 0 > gxz[10, 11] and gyz[9, 10] > 0 > gyz[11, 10]


@pytest.mark.parametrize("mode", ["gz_only", "independent_joint", "derived_from_noisy_gz"])
def test_whiten(mode):
    noise = NoiseSpec(mode)
    op = GravityOperator()
    x = torch.randn(2, 4, 8, 8, dtype=torch.double)
    wx = op.whiten(x, noise)
    y = torch.randn_like(wx)
    assert torch.allclose((wx * y).sum(), (op.whiten_adjoint(y, noise) * x).sum())
    assert op.whiten(torch.ones_like(x), noise).abs().max() == 0


def fixture(profile="C2", mode="gz_only"):
    # Independent permission test fixture. No model metrics use it.
    a = {
        "station_ix": np.arange(5),
        "station_iy": np.arange(5),
        "water_bottom_km": np.full((200, 200), 4.5, np.float32),
        "station_logs": np.full((5, 30), 2300, np.float32),
    }
    a.update(
        selected_depth_m=np.tile([0.0, 30000.0], 5),
        selected_density=np.full(10, 2300.0),
        selected_station_id=np.repeat(np.arange(5), 2),
    )
    g = np.ones((4, 200, 200), np.float32)
    noise = NoiseSpec(mode, well_sigma=0, well_bias=0) if profile.startswith("C3") else NoiseSpec(mode)

    def build():
        return make_condition([(g, permitted_arrays(a, profile), None)], profile, noise, 52)

    baseline = build()
    for k in [
        "unit_id",
        "background_kg_m3",
        "reference_kg_m3",
        "fault_block",
        "model_recipe",
        "anchor",
        "scenario",
    ]:
        a[k] = "forbidden"
    if mode != "independent_joint":
        g[1:] = 999
    assert baseline.digest() == build().digest()
    return baseline


@pytest.mark.parametrize("profile", ["C0", "C1", "C2", "C3-code"])
def test_encoder(profile):
    c = fixture(profile)
    enc = Encoder([70.0, 26.0, 25.0, 40.0], use_background=profile == "C3-code").eval()
    with torch.no_grad():
        out = enc(c)
        assert out["h"].shape == (1, 256) and torch.isfinite(out["h"]).all()
        assert out["raster"].shape == (1, 17, 200, 200)
        assert [m.shape[-1] for m in out["maps"]] == [200, 100, 50, 25]
        assert c.seafloor_mask.any().item() == (profile != "C0")
        assert c.exact_mask.any().item() == (profile == "C3-code")
        assert c.observed_mask.any().item() == (profile in ("C2", "C3-code"))
        w = dataclasses.replace(
            c.wells, **{f.name: getattr(c.wells, f.name).flip(1) for f in dataclasses.fields(c.wells)}
        )
        assert torch.allclose(enc(dataclasses.replace(c, wells=w))["h"], out["h"], atol=1e-5)
        with pytest.raises(TypeError):
            enc(Target(None, []))


def test_derived():
    fixture(mode="derived_from_noisy_gz")


def test_invalid_cache():
    import tempfile
    from gravity_bayes.data.conditions import background_key

    x = {"v": np.array([10.0])}
    old = background_key(x)
    x["v"][0] = 20
    assert old != background_key(x)
