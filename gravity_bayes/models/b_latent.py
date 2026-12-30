"""B2. FM on 2x2 cell averages with one stochastic conditional Haar-detail decoder."""

from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from .b_grid import GridFlow, batches, _Stage, _CENTER, _SCALE, flow_path, heun, velocity_loss


def analyze(x):
    """Mean-normalized horizontal Haar coefficients, one transform per depth."""
    if x.ndim != 4 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError("need BZYX with even Y and X")
    a, b, c, d = F.pixel_unshuffle(x, 2).unflatten(1, (-1, 4)).unbind(2)
    low = (a + b + c + d) * 0.25
    detail = torch.cat((a - b + c - d, a + b - c - d, a - b - c + d), 1) * 0.25
    return low, detail


def synthesize(low, detail):
    if detail.shape != (len(low), 3 * low.shape[1], *low.shape[2:]):
        raise ValueError("missing Haar coefficients")
    u, v, w = detail.chunk(3, 1)
    cells = torch.stack((low + u + v + w, low - u + v - w, low + u - v - w, low - u - v + w), 2)
    return F.pixel_shuffle(cells.flatten(1, 2), 2)


def laplace_noise(ref, generator):
    # Open interval avoids log(0). Each coefficient gets independent noise.
    u = torch.rand(ref.shape, device=ref.device, generator=generator) - 0.5
    return -u.sign() * torch.log1p(-(2 * u.abs()).clamp_max(1 - torch.finfo(u.dtype).eps))


class B2(GridFlow):
    """Soft C2 only. p(low|C) p(details|low,C), never supplied true details at sampling."""

    draw_batch = 8

    def __init__(self, encoder, sigma_end=0.001):
        super().__init__(encoder, sigma_end)
        self.columns = nn.Conv2d(124 * 4, 64, 1)
        self.stem = nn.Conv2d(30, 64, 3, padding=1)
        self.enc = nn.ModuleList(_Stage(n) for n in (64, 96, 128))
        self.down = nn.ModuleList([nn.Conv2d(64, 96, 3, 2, 1), nn.Conv2d(96, 128, 3, 2, 1)])
        self.up = nn.ModuleList([nn.Conv2d(160, 64, 1), nn.Conv2d(224, 96, 1)])
        self.dec = nn.ModuleList(_Stage(n) for n in (64, 96))
        self.head = nn.Conv2d(64, 30, 1)
        self.detail_in = nn.Conv2d(30 + 64, 64, 3, padding=1)
        self.detail_net = _Stage(64)
        self.detail_out = nn.Conv2d(64, 180, 1)

    def context_maps(self, out):
        return out["maps"][1:]

    def encode_condition(self, condition):
        if condition.profile != "C2" or condition.exact_mask.any():
            raise ValueError("B2 supports soft C2 only")
        ctx = super().encode_condition(condition)
        fine = ctx.maps[0] + self.columns(F.pixel_unshuffle(ctx.auxiliary, 2))
        return replace(ctx, maps=(fine, *ctx.maps[1:]))

    def forward(self, state, t, context):
        emb = self.embedding(t, context)
        x = self.stem(state)
        skips = []
        for i, down in enumerate(self.down):
            x = self.enc[i](x + context.maps[i], emb)
            skips.append(x)
            x = down(x)
        x = self.enc[2](x + context.maps[2], emb)
        for i in (1, 0):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](self.up[i](torch.cat((x, skips[i]), 1)), emb)
        return self.head(x).float()

    def details(self, low, context):
        x = self.detail_in(torch.cat((low, context.maps[0]), 1))
        loc, raw = self.detail_out(self.detail_net(x, context.h)).float().chunk(2, 1)
        # In standardized density units, center near zero, initial scale ~24 kg/m^3.
        return 0.05 * loc, 0.001 + F.softplus(raw - 3.0)

    def loss_components(self, condition, target, generator):
        ctx = self.encode_condition(condition)
        low, detail = analyze((target.rho.float() - _CENTER) / _SCALE)
        eps = torch.randn(low.shape, device=low.device, generator=generator)
        t = torch.rand((len(low), 1, 1, 1), device=low.device, generator=generator)
        exact = torch.zeros_like(low, dtype=torch.bool)
        state, target_v = flow_path(low, eps, t, exact, torch.zeros_like(low), self.sigma_end)
        fm = velocity_loss(self(state, t, ctx), target_v, exact)
        # Teacher forcing in the conditional detail density only. No low target in the encoder.
        loc, scale = self.details(low, ctx)
        nll = ((detail - loc).abs() / scale + (2 * scale).log()).mean()
        return fm, nll

    def loss(self, condition, target, generator=None):
        fm, nll = self.loss_components(condition, target, generator)
        return fm + 0.1 * nll

    @torch.no_grad()
    def iter_samples(self, context, n_samples, seed, steps=8):
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        shape = (len(context.h), 30, 100, 100)
        device = context.h.device
        rng = torch.Generator(device=device).manual_seed(seed)
        residual_rng = torch.Generator(device=device).manual_seed(seed + 2000003)
        for n, ctx in batches(context, n_samples, self.draw_batch):
            eps = torch.cat([torch.randn(shape, device=device, generator=rng) for _ in range(n)])
            low = heun(
                lambda x, t: self(x, t, ctx),
                eps,
                torch.zeros_like(eps, dtype=torch.bool),
                torch.zeros_like(eps),
                steps,
            )
            loc, scale = self.details(low, ctx)
            noise = torch.cat([laplace_noise(part, residual_rng) for part in loc.chunk(n)])
            rho = _CENTER + _SCALE * synthesize(low, loc + scale * noise)
            yield from rho.chunk(n)
