"""Conditional rational-quadratic spline coupling with exact inactive coordinates."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def rqs(x, params, inverse=False, bound=4.0, minimum=1e-3):
    """Linear tails, unit boundary derivatives. Last axis K,K,K-1."""
    bins = (params.shape[-1] + 1) // 3
    if params.shape[:-1] != x.shape or bins * 3 - 1 != params.shape[-1] or minimum * bins >= 1:
        raise ValueError("spline layout")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    params = params.to(x.dtype)
    a, b, d = params.split([bins, bins, bins - 1], dim=-1)

    def knots(t):
        p = minimum + (1 - bins * minimum) * t.softmax(-1)
        return F.pad(p.cumsum(-1)[..., :-1] * (2 * bound) - bound, (1, 0), value=-bound)

    xs, ys = knots(a), knots(b)
    derivatives = F.pad(F.softplus(d + math.log(math.expm1(1 - minimum))) + minimum, (1, 1), value=1.0)
    active = (x > -bound) & (x < bound)
    safe = torch.where(active, x, 0.0)
    idx = (safe[..., None] >= (ys if inverse else xs)[..., 1:]).sum(-1, keepdim=True)

    def take(t, index=idx):
        return t.gather(-1, index).squeeze(-1)

    x0, y0 = take(xs), take(ys)
    w = take(F.pad(xs, (0, 1), value=bound), idx + 1) - x0
    h = take(F.pad(ys, (0, 1), value=bound), idx + 1) - y0
    s = h / w
    l, r = take(derivatives), take(derivatives, idx + 1)
    mix = l + r - 2 * s
    if inverse:
        y = (safe - y0) / h
        aa = s - l + y * mix
        bb = l - y * mix
        cc = -s * y
        t = 2 * cc / (-bb - (bb.square() - 4 * aa * cc).clamp_min(0).sqrt())
    else:
        t = (safe - x0) / w
    t = t.clamp(0, 1)
    prod = t * (1 - t)
    den = s + mix * prod
    out = x0 + w * t if inverse else y0 + h * (s * t.square() + l * prod) / den
    ld = (
        2 * torch.log(s)
        + torch.log(r * t.square() + 2 * s * prod + l * (1 - t).square())
        - 2 * torch.log(den)
    )
    return torch.where(active, out, x), torch.where(active, -ld if inverse else ld, 0.0)


class MaskedFlow(nn.Module):
    def __init__(self, dim, context_dim, layers=12, bins=8, hidden=256):
        super().__init__()
        self.dim = dim
        self.nparams = 3 * bins - 1
        self.nets = nn.ModuleList()
        # Pair complementary coupling masks and permute the coordinate ordering per pair.
        g = torch.Generator().manual_seed(20261228)
        masks = []
        for i in range(layers):
            if i % 2 == 0:
                mask = torch.randperm(dim, generator=g) % 2 == 0
            masks.append(mask if i % 2 == 0 else ~mask)
            net = nn.Sequential(
                nn.Linear(2 * dim + context_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, dim * self.nparams),
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            self.nets.append(net)
        self.register_buffer("masks", torch.stack(masks))

    def transform(self, x, context, active, inverse=False):
        if x.shape != active.shape or x.shape[-1] != self.dim or active.dtype != torch.bool:
            raise ValueError("invalid active layout")
        x = torch.where(active, x, 0.0)
        ld = x.new_zeros(x.shape[:-1])
        for i in reversed(range(len(self.nets))) if inverse else range(len(self.nets)):
            move = active & self.masks[i]
            fixed = torch.where(move, 0.0, x)
            inp = torch.cat((fixed, active.to(x.dtype), context), -1)
            pars = self.nets[i](inp).reshape(*x.shape, self.nparams)
            y, logdet = rqs(x, pars, inverse)
            x = torch.where(move, y, x)
            ld = ld + torch.where(move, logdet, 0.0).sum(-1)
        return x, ld

    def log_prob(self, x, context, active):
        z, ld = self.transform(x, context, active)
        lp = -0.5 * (z.square() + math.log(2 * math.pi))
        return ld + torch.where(active, lp, 0.0).sum(-1)

    def sample(self, context, active, generator=None):
        z = torch.randn(active.shape, device=context.device, dtype=context.dtype, generator=generator)
        return self.transform(z, context, active, inverse=True)[0]
