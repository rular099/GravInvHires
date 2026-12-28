import torch
from gravity_bayes.models.flow import MaskedFlow, rqs


def test_inverse():
    torch.manual_seed(101)
    x = torch.linspace(-5, 5, 501)
    p = torch.randn(len(x), 23) * 0.15
    y, l = rqs(x, p)
    xx, ll = rqs(y, p, inverse=True)
    assert (x - xx).abs().max() < 1e-5
    assert (l + ll).abs().max() < 1e-5


def test_mask_and_jacobian():
    torch.manual_seed(100)
    model = MaskedFlow(6, 2, layers=4, hidden=16).double()
    with torch.no_grad():
        for net in model.nets:
            net[-1].weight.normal_(0, 0.04)
    h = torch.randn(1, 2, dtype=torch.double)
    active = torch.tensor([[True, False, True, False, True, True]])
    x = torch.randn(1, 6, dtype=torch.double)
    z, ld = model.transform(x, h, active)
    xx, l2 = model.transform(z, h, active, True)
    assert (xx[active] - x[active]).abs().max() < 1e-9
    assert (ld + l2).abs().max() < 1e-9

    def transform(t):
        return model.transform(x.masked_scatter(active, t), h, active)[0][active]

    jac = torch.autograd.functional.jacobian(transform, x[active])
    assert torch.allclose(torch.linalg.slogdet(jac)[1], ld)
    assert torch.equal(
        model.log_prob(x, h, active), model.log_prob(x.masked_fill(~active, float("nan")), h, active)
    )
