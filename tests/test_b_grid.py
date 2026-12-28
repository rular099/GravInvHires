"""B0 solver/architecture unit fixtures. No training data or empirical claims."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gravity_bayes.models.b_grid import B0, flow_path, heun, velocity_loss


@pytest.mark.parametrize("sigma", [0.0, 0.001, 0.002])
def test_endpoint_and_flow_derivative(sigma):
    clean = torch.tensor([1.3, 0.8, -2.0], dtype=torch.float64).reshape(1, 3, 1, 1)
    eps = clean.flip(1)
    known = torch.full_like(clean, -0.33)
    hard = clean > 1

    def at(t):
        return flow_path(clean, eps, clean.new_full((1, 1, 1, 1), t), hard, known, sigma)

    start, velocity = at(0)
    end, _ = at(1)
    assert torch.equal(start[hard], known[hard]) and torch.equal(end[hard], known[hard])
    assert torch.equal(start[~hard], eps[~hard])
    torch.testing.assert_close(end[~hard], clean[~hard] + sigma * eps[~hard])
    torch.testing.assert_close(at(0.4)[0], start + 0.4 * velocity)
    torch.testing.assert_close(end, start + velocity)
    assert velocity[hard].count_nonzero() == 0


def test_equal_per_case_normalization_and_empty_unknown_set():
    prediction = torch.tensor([[20., 1.], [2., 2.], [20., 20.]]).view(3, 2, 1, 1)
    prediction.requires_grad_()
    exact = prediction > 10
    loss = velocity_loss(prediction, torch.zeros_like(prediction), exact)
    assert loss.item() == 2.5
    loss.backward()
    assert prediction.grad[exact].count_nonzero() == 0
    assert (prediction.grad[~exact] != 0).all()
    prediction.grad = None
    loss = velocity_loss(prediction, torch.zeros_like(prediction), torch.ones_like(exact))
    assert loss.item() == 0.0
    loss.backward()
    assert prediction.grad.count_nonzero() == 0


@pytest.mark.parametrize("steps", [4, 8, 16, 32])
def test_heun_all_substeps_exact_and_analytical_time_integral(steps):
    eps = torch.linspace(-2, 2, 24).reshape(2, 3, 2, 2)
    hard = eps > 1
    known = torch.full_like(eps, 0.2)
    times = []

    def velocity(state, t):
        assert torch.equal(state[hard], known[hard])
        times.append(float(t[0, 0, 0, 0]))
        # Deliberately predict nonzero velocities even at constrained points.
        return (3.0 * t + 1.0).expand_as(state)

    output = heun(velocity, eps, hard, known, steps)
    assert times == [j / steps for i in range(steps) for j in (i, i + 1)]
    assert torch.equal(output[hard], known[hard])
    torch.testing.assert_close(output[~hard], eps[~hard] + 2.5)


def test_heun_uses_the_trial_state():
    x = torch.ones(1, 1, 1, 2)
    hard = torch.tensor([[[[False, True]]]])
    values = torch.zeros_like(x)
    # dy/dt=y at the trial state, one step from t=0 to 1.
    result = heun(lambda y, t: y, x, hard, values, steps=1)
    torch.testing.assert_close(result, torch.tensor([[[[2.5, 0.]]]]))


class _FixtureEncoder(nn.Module):
    """A small encoder double supplies shapes and a trainable well-token path."""

    def __init__(self):
        super().__init__()
        self.well = nn.Linear(1, 128)
        self.calls = 0

    def forward(self, c):
        self.calls += 1
        z = c.c_grid.new_zeros
        tokens = self.well(c.c_grid[:, :2, :1, 0] / 500)
        return {
            "well_tokens": tokens,
            "well_padding_mask": torch.tensor([[False, True]]),
            "raster": z((1, 17, 200, 200)),
            "h": z((1, 256)),
            "maps": [z((1, width, 200 // 2**i, 200 // 2**i))
                     for i, width in enumerate([32, 64, 96, 128])],
        }


def _inputs():
    grid = torch.zeros(1, 30, 200, 200)
    grid[:, 0, 0, 0] = 1123.4567
    grid[:, 1, 0, 0] = 2750
    observed = grid > 0
    exact = (grid < 2000) & observed
    return SimpleNamespace(
        c_grid=grid, observed_mask=observed, exact_mask=exact, grid_sigma=(observed & ~exact) * 20.
    )


def test_full_size_velocity_and_well_gradient():
    torch.manual_seed(1729)
    model = B0(_FixtureEncoder())
    c = _inputs()
    target = SimpleNamespace(rho=torch.full_like(c.c_grid, 2600.0))
    target.rho[c.exact_mask] = c.c_grid[c.exact_mask]
    seed = torch.Generator().manual_seed(1)
    assert model.head.weight.count_nonzero() == 0
    shapes = []

    def save_shape(module, args, out):
        shapes.append(tuple(out.shape[1:]))

    hooks = [layer.register_forward_hook(save_shape) for layer in model.enc]
    # The mandated zero head initially blocks all upstream gradients. Take
    # a real head step before testing the well-token gradient in T10.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = model.loss(c, target, seed)
    assert loss.isfinite() and loss.item() > 0
    loss.backward()
    assert model.head.weight.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for hook in hooks:
        hook.remove()
    assert shapes == [(32, 208, 208), (64, 104, 104), (96, 52, 52), (128, 26, 26), (192, 13, 13)]
    recorded = []

    def capture_head(module, args, out):
        out.retain_grad()
        recorded.append(out)

    hook = model.head.register_forward_hook(capture_head)
    model.loss(c, target, seed).backward()
    hook.remove()
    grad = recorded[0].grad[:, :, :200, :200]
    assert grad[c.exact_mask].count_nonzero() == 0
    assert grad[c.observed_mask & ~c.exact_mask].abs().sum() > 0
    assert model.encoder.well.weight.grad.abs().sum() > 0
    assert model.well_attention.in_proj_weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        context = model.encode_condition(c)
    draw = model.sample(context, 1, seed=2718, steps=1)
    assert torch.equal(draw, model.sample(context, 1, seed=2718, steps=1))
    assert torch.equal(draw[0][c.exact_mask], c.c_grid[c.exact_mask])
    assert torch.isfinite(draw).all() and not draw.requires_grad


def test_stream_and_seed_with_hard_soft_points(monkeypatch):
    model = B0(_FixtureEncoder()).eval()
    c = _inputs()
    context = model.encode_condition(c)

    def velocity(state, t, encoded):
        assert not torch.is_grad_enabled()
        return torch.zeros_like(state)

    monkeypatch.setattr(model, "forward", velocity)
    output = model.sample(context, 2, seed=44, steps=1)
    assert output.shape == (2, 1, 30, 200, 200)
    assert torch.equal(output, torch.stack(list(model.iter_samples(context, 2, 44, steps=1))))
    assert not torch.equal(output[0], output[1])
    assert not torch.equal(output[0], model.sample(context, 1, 45, steps=1)[0])
    assert torch.equal(output[0][c.exact_mask], c.c_grid[c.exact_mask])
    soft = c.observed_mask & ~c.exact_mask
    assert not torch.equal(output[0][soft], c.c_grid[soft])
    assert model.encoder.calls == 1
    grid = SimpleNamespace(
        shape_zyx=(30, 200, 200), spacing_xyz_m=(1000, 1000, 1000),
        origin_xyz_m=(0, 0, 0), z_positive_down=True,
    )
    assert model.render(output, grid) is output
    grid.spacing_xyz_m = (250, 250, 250)
    with pytest.raises(ValueError):
        model.render(output, grid)
    with pytest.raises(NotImplementedError):
        model.log_prob(None, context)


def test_invalid_soft_noise_and_trivial_batch(monkeypatch):
    model = B0(_FixtureEncoder())
    c = _inputs()
    c.grid_sigma.zero_()
    with pytest.raises(ValueError):
        model.encode_condition(c)
    c.exact_mask = c.exact_mask.float()
    c.exact_mask[0, 1, 0, 0] = 0.5
    with pytest.raises(ValueError):
        model.encode_condition(c)
    c.c_grid.fill_(2299.5678)
    c.observed_mask.fill_(True)
    c.exact_mask.fill_(True)

    def unexpected(*args, **kwargs):
        pytest.fail("a fully constrained batch should not run the velocity U-Net")

    monkeypatch.setattr(model, "forward", unexpected)
    loss = model.loss(c, SimpleNamespace(rho=c.c_grid))
    loss.backward()
    assert loss.item() == 0.0
    out = model.sample(model.encode_condition(c), 1, 100)
    assert torch.equal(out[0], c.c_grid)


def test_shared_encoder_exact_condition_receives_gradient():
    import numpy as np

    from gravity_bayes.data.conditions import NoiseSpec, Target, make_condition
    from gravity_bayes.models.encoder import Encoder

    torch.manual_seed(1729)
    allowed = {
        "water_bottom_km": np.full((200, 200), 4.5, dtype="f4"),
        "station_ix": np.array([99]),
        "station_iy": np.array([75]),
        "station_logs": np.linspace(1000, 3300, 30, dtype="f4")[None],
    }
    c = make_condition(
        [(np.zeros((4, 200, 200), dtype="f4"), allowed, None)],
        "C2-exact", NoiseSpec(well_sigma=0, well_bias=0), seed=1729,
    )
    model = B0(Encoder((1.0, 1.0, 1.0, 1.0)))
    # Test the path after the zero-initialized head has moved off zero.
    nn.init.normal_(model.head.weight, std=0.01)
    clean = torch.where(c.exact_mask, c.c_grid, torch.full_like(c.c_grid, 2650))
    loss = model.loss(c, Target(clean, []), torch.Generator().manual_seed(2718))
    loss.backward()
    assert model.encoder.wells.input[0].weight.grad.abs().sum() > 0
    assert model.encoder.stages[0][0].weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        draws = model.sample(model.encode_condition(c), 1, seed=1729, steps=1)
    assert torch.isfinite(draws).all()
    assert torch.equal(draws[0][c.exact_mask], c.c_grid[c.exact_mask])
