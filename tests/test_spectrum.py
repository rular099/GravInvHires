"""Algebra, permissions and parameter isolation, separate from real data checks."""

from dataclasses import replace
import pytest
import torch

from gravity_bayes.config import Config
from gravity_bayes.data.conditions import NoiseSpec, observed
from gravity_bayes.models.factory import build
from gravity_bayes.models.spectrum import GzSpectrum, edge_window, tapered_fft


def ob():
    grid = torch.arange(200, dtype=torch.float32)
    clean = torch.zeros(1, 4, 200, 200)
    clean[:, 0] = 20 * torch.sin(2 * torch.pi * (grid * 0.025 - grid[:, None] * 0.035))
    return observed(clean, NoiseSpec(), torch.Generator().manual_seed(123))


def test_no_hidden_channels_or_randomness():
    m = GzSpectrum()
    obs = ob()
    x = m.features(obs)
    obs.field[:, 1:] = float("nan")
    assert torch.equal(x, m.features(obs))
    assert torch.isfinite(x).all()
    assert torch.allclose(m(obs), m(obs))
    obs.field[:, 0].neg_()
    neg = m.features(obs)
    assert torch.allclose(neg[:, :2], -x[:, :2])
    assert torch.allclose(neg[:, 2:], x[:, 2:])
    assert not torch.equal(x[:, :2], neg[:, :2])


def test_wavenumber_and_window():
    m = GzSpectrum()
    x = m.features(ob())[0]
    assert x.shape == (5, 101, 51)
    assert x[:3, ~m.passband].count_nonzero() == 0
    p = x[2].argmax()
    assert torch.allclose(x[3:].flatten(1)[:, p], torch.tensor([0.025, -0.035]), atol=1e-6)
    assert torch.allclose(x[0].hypot(x[1]), x[2], atol=1e-5)
    w = edge_window(dtype=torch.float64)
    assert torch.allclose(w.square().mean(), torch.tensor(1.0, dtype=w.dtype))
    assert w[0].count_nonzero() == w[:, -1].count_nonzero() == 0
    gz = ob().field[:, 0].double()
    spec = tapered_fft(gz, w)
    assert spec[:, 0, 0].abs().max() < 1e-10
    assert torch.allclose(spec, tapered_fft(gz + 500, w), atol=1e-10)
    assert torch.allclose(
        torch.fft.irfft2(spec, norm="ortho"), (gz - (w * gz).sum() / w.sum()) * w, atol=1e-10
    )


def test_denies_no_gravity_and_incomplete_grid():
    m = GzSpectrum()
    obs = ob()
    with pytest.raises(ValueError):
        m(replace(obs, noise=NoiseSpec(mode="conditions_only")))
    obs.valid[0, 0, 0, 0] = False
    with pytest.raises(ValueError):
        m(obs)
    with pytest.raises(ValueError):
        replace(Config.read("configs/acode_s1_prior.yaml"), spectrum=True)
    with pytest.raises(ValueError):
        replace(Config.read("configs/b_grid_200.yaml"), spectrum="false")


@pytest.mark.parametrize("name", ["acode_s1", "b_grid_200"])
def test_preserve_baseline_and_separate_artifacts(name):
    cfg = Config.read("configs/" + name + ".yaml")
    exp = Config.read("configs/" + name + "_gzfft.yaml")
    assert exp == replace(cfg, spectrum=True) and cfg.experiment != exp.experiment
    assert exp.resolve()["spectral_input"]["independent_observation"] is False
    torch.manual_seed(3141)
    original = build(cfg, [70, 26, 25, 40])
    torch.manual_seed(3141)
    augmented = build(exp, [70, 26, 25, 40])
    before, after = original.state_dict(), augmented.state_dict()
    assert before.keys() < after.keys()
    assert all(torch.equal(v, after[k]) for k, v in before.items())
    assert all(k.startswith("encoder.spectral.") for k in after.keys() - before.keys())
    assert augmented.encoder.spectral(ob()).shape == (1, 32, 128)


def test_complete_spectrum_inverse_and_paired_routing():
    from gravity_bayes.data.conditions import Condition, WellSet

    obs = ob()
    zeros = torch.zeros(1, 1, 1)
    mask = zeros.bool()
    wells = WellSet(torch.zeros(1, 1, 2), zeros, zeros, zeros, mask, mask, zeros, mask)
    ocean = torch.ones(1, 1, 200, 200)
    c = Condition(obs, wells, ocean, ocean.bool(), zeros, zeros, mask, mask, "C2", ())
    f = Config.read("configs/b0_f.yaml")
    joint = Config.read("configs/b0_sf.yaml")
    with pytest.raises(ValueError):
        replace(f, seed=3141)
    with pytest.raises(ValueError):
        replace(f, spectrum=True)
    encoders = []
    for cfg in [Config.read("configs/b_grid_200.yaml"), f, joint]:
        torch.manual_seed(cfg.seed)
        encoders.append(build(cfg, [70, 26, 25, 40]).encoder.eval())
    with torch.no_grad():
        s, freq, both = [e(c) for e in encoders]
        x = encoders[1].spectral.features(obs)
        assert torch.equal(x, encoders[2].spectral.features(obs))
        assert x.shape == (1, 5, 200, 101)
        z = torch.complex(x[:, 0], x[:, 1]) * (
            obs.noise.gz_sigma * x[:, 2].expm1() / x[:, 2].clamp_min(1e-12)
        )
        recovered = torch.fft.irfft2(torch.fft.ifftshift(z, dim=-2), norm="ortho")
        torch.testing.assert_close(recovered, obs.field[:, 0], atol=5e-5, rtol=1e-5)
        assert torch.equal(s["raster"], both["raster"])
        assert freq["raster"][:, :12].count_nonzero() == 0
        assert torch.equal(freq["raster"][:, 12:], s["raster"][:, 12:])
        obs.field[:, 0].neg_()
        neg = encoders[1](c)
        assert all(torch.equal(a, b) for a, b in zip(freq["maps"], neg["maps"]))
        assert not torch.equal(freq["h"], neg["h"])
        assert not torch.equal(both["maps"][0], encoders[2](c)["maps"][0])
