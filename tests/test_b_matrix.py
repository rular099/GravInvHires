"""Algebraic unit tests, not real measurements."""

from dataclasses import replace
import pytest
import torch
from torch import nn
from gravity_bayes.config import Config
from gravity_bayes.models.b_tiled import B1, FourierBlock, area_weights


def test_area_and_mode_gradients():
    a = area_weights()
    torch.testing.assert_close(a.sum(1), torch.ones(128))
    torch.testing.assert_close(a.sum(0), torch.full((200,), 128 / 200))
    model = FourierBlock(width=4, modes=3)
    x = torch.randn(2, 4, 18, 18, requires_grad=True)
    y = model(x, torch.zeros(2, 256))
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.norm() > 0 for p in model.weight.grad.chunk(2))


@torch.no_grad()
def test_halo():
    model = B1(nn.Identity()).eval()
    assert model.halo >= model.radius == 28
    assert not any(
        isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.Dropout)) for m in model.local.modules()
    )
    x = torch.randn(1, 48, 256, 256)
    h = torch.randn(1, 256)
    full = model.patch(x, h)
    tiled = model.tiled(x, h)
    assert (full - tiled).norm() / full.norm() < 1e-5
    assert torch.equal(tiled, model.tiled(x, h, reverse=True))
    model.halo = 0
    assert (full - model.tiled(x, h)).norm() / full.norm() > 1e-5


@pytest.mark.parametrize("route", ["b0", "b1", "b2"])
def test_single_seed_matrix(route):
    expected = Config.read("configs/b_grid_200.yaml")
    for tag, kind in (("s", "spatial"), ("f", "fourier"), ("sf", "joint")):
        filename = "b_grid_200" if route == "b0" and tag == "s" else f"{route}_{tag}"
        cfg = Config.read("configs/" + filename + ".yaml")
        assert cfg == replace(expected, route=route, gravity_input=kind)
        assert cfg.resolve()["training_seeds"] == [1729]


def test_mean_detail_and_stochastic_decoding():
    from gravity_bayes.models.b_latent import analyze, synthesize, laplace_noise

    x = torch.linspace(-1, 1, 2 * 4 * 12 * 14).reshape(2, 4, 12, 14)
    low, detail = analyze(x)
    torch.testing.assert_close(low, torch.nn.functional.avg_pool2d(x, 2))
    torch.testing.assert_close(x, synthesize(low, detail))
    a = laplace_noise(detail, torch.Generator().manual_seed(123))
    b = laplace_noise(detail, torch.Generator().manual_seed(123))
    assert torch.equal(a, b) and torch.isfinite(a).all() and a.std() > 0
    torch.testing.assert_close(analyze(synthesize(low, a))[0], low)
    with pytest.raises(ValueError):
        analyze(x[:, :, :-1])


def test_b2_solver_uses_generated_latent_and_stochastic_detail():
    from gravity_bayes.models.b_latent import B2, analyze
    from types import SimpleNamespace

    model = B2(nn.Identity()).eval()
    ctx = SimpleNamespace(
        h=torch.zeros(1, 256),
        maps=[torch.zeros(1, c, n, n) for c, n in [(64, 100), (96, 50), (128, 25)]],
    )
    first = model.sample(ctx, 1, 434, steps=1)
    assert first.shape == (1, 1, 30, 200, 200)
    assert torch.isfinite(first).all() and torch.equal(first, model.sample(ctx, 1, 434, steps=1))
    assert not torch.equal(first, model.sample(ctx, 1, 435, steps=1))
    _, detail = analyze((first[0] - 2500) / 500)
    assert detail.std() > 0
    with pytest.raises(ValueError):
        model.encode_condition(SimpleNamespace(profile="C2", exact_mask=torch.ones(1, dtype=torch.bool)))


@pytest.mark.parametrize("route", ["b1", "b2"])
@torch.no_grad()
def test_draw_batches(route):
    from gravity_bayes.models.factory import build
    from gravity_bayes.models.b_grid import GridContext

    torch.manual_seed(1729)
    model = build(Config.read(f"configs/{route}_s.yaml"), [70, 26, 25, 40]).eval()
    z = torch.zeros(1, 30, 200, 200)
    maps = (
        (torch.zeros(1, 12, 200, 200), torch.zeros(1, 17, 128, 128))
        if route == "b1"
        else tuple(torch.zeros(1, c, n, n) for c, n in [(64, 100), (96, 50), (128, 25)])
    )
    ctx = GridContext(
        torch.zeros(1, 256),
        maps,
        torch.zeros(1, 1, 128),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 124, 200, 200),
        z.bool(),
        z,
        z,
    )
    model.draw_batch = 2
    multiple = model.sample(ctx, 3, 100, steps=1)
    model.draw_batch = 1
    serial = model.sample(ctx, 3, 100, steps=1)
    assert (multiple - serial).norm() / serial.norm() < 1e-5
    assert not torch.equal(multiple[0], multiple[1])
