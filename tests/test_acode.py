import torch
import pytest
import numpy as np
from gravity_bayes.models.a_code import ACode, pack, transform, untransform, Parameters
from gravity_bayes.data.conditions import Target


def synthetic(n, angle=-3.14):
    return dict(
        scenario=1,
        theta=angle,
        slopes={"Series": 0.025},
        alpha=0.65,
        groups={"Series": np.linspace(8.0, 24.0, n).tolist()},
        density=[1890.0] + [2600.0] * (n - 1) + [3510.0],
        states=["lower_atom"] + ["interior"] * (n - 1) + ["upper_atom"],
    )


def test_atoms_gaps_mask_and_angle():
    p = pack([synthetic(n, a) for n in range(4, 8) for a in [-np.pi + 0.00001, np.pi - 0.00001]], "cpu")
    x, j = transform(p)
    q = untransform(x, p.count, p.atoms)
    assert torch.isfinite(j).all()
    assert torch.allclose(q.values.double(), p.values, atol=5e-5)
    assert (q.values[:, 10] == 1890).all()
    r = synthetic(5)
    r["groups"]["Series"][1] = 6.0
    with pytest.raises(ValueError):
        transform(pack([r], "cpu"))


def test_joint():
    torch.manual_seed(0)
    model = ACode(torch.nn.Identity()).eval()
    ctx = (torch.randn(4, 256), None)
    t = Target(None, [synthetic(i) for i in range(4, 8)])
    nll = -model.log_prob(t, ctx)
    assert nll.shape == (4,) and torch.isfinite(nll).all()
    nll.mean().backward()
    a, b = (model.sample(ctx, 4, 99) for _ in range(2))
    assert torch.equal(a.values, b.values)
    assert torch.isfinite(model.log_prob(a.select(0), ctx)).all()
    p = pack(t.labels, "cpu")
    before = model.log_prob(p, ctx)
    p.values[0, 7:10] = float("nan")
    p.values[0, 15:] = 99.0
    p.atoms[0, 6:] = 2
    assert torch.equal(model.log_prob(p, ctx), before)
