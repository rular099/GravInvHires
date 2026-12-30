"""B0. Conditional flow matching on the 30×200×200 absolute density grid.

Time integration and loss accumulation use float32, including under autocast.
The only channel with a target role in training is target.rho. The velocity
network receives an interpolated state and an observation-only context.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_CENTER = 2500.0
_SCALE = 500.0
_SHAPE = (30, 200, 200)
_WIDTHS = (32, 64, 96, 128, 192)


@dataclass(frozen=True)
class GridContext:
    h: Tensor
    maps: tuple[Tensor, ...]
    well_tokens: Tensor
    well_padding_mask: Tensor
    auxiliary: Tensor
    exact: Tensor
    values: Tensor  # standardized, zero at absent locations
    measured: Tensor  # physical units for bitwise projection at output

    def repeat_one(self, size):
        """Read-only broadcast for sampling several draws of a single case together."""
        if len(self.h) != 1:
            raise ValueError("expected one condition")

        def expand(t):
            return t.expand(size, *t.shape[1:])

        return GridContext(
            expand(self.h),
            tuple(map(expand, self.maps)),
            expand(self.well_tokens),
            expand(self.well_padding_mask),
            expand(self.auxiliary),
            expand(self.exact),
            expand(self.values),
            expand(self.measured),
        )


def batches(context, n_samples, limit):
    width = limit if len(context.h) == 1 else 1
    for i in range(0, n_samples, width):
        n = min(width, n_samples - i)
        yield n, context if n == 1 else context.repeat_one(n)


def flow_path(
    clean: Tensor,
    eps: Tensor,
    t: Tensor,
    exact: Tensor,
    values: Tensor,
    sigma_end: float,
) -> tuple[Tensor, Tensor]:
    """Linear conditional path in standardized units. t has one value per field."""
    if not 0 <= sigma_end < 1:
        raise ValueError("expected 0 <= sigma_end < 1")
    if clean.shape != eps.shape or clean.shape != values.shape or clean.shape != exact.shape:
        raise ValueError("clean, eps, values and exact must have identical shapes")
    if t.shape != (clean.shape[0], 1, 1, 1):
        raise ValueError("expected time shape [B,1,1,1]")
    rate = 1.0 - sigma_end
    state = torch.where(exact, values, t * clean + (1.0 - rate * t) * eps)
    return state, (clean - rate * eps).masked_fill(exact, 0)


def velocity_loss(estimate: Tensor, target: Tensor, exact: Tensor) -> Tensor:
    """Give every nontrivial field equal weight, independently of known count."""
    if estimate.shape != target.shape or target.shape != exact.shape:
        raise ValueError("inconsistent velocity and exact mask shapes")
    free_count = (~exact).sum(dim=(1, 2, 3))
    errors = (estimate.float() - target.float()).masked_fill(exact, 0).square()
    per_field = errors.sum(dim=(1, 2, 3)) / free_count.clamp_min(1)
    # The all-known case produces a differentiable zero with no contribution.
    return per_field.sum() / (free_count > 0).sum().clamp_min(1)


@torch.no_grad()
def heun(
    velocity: Callable[[Tensor, Tensor], Tensor],
    eps: Tensor,
    exact: Tensor,
    values: Tensor,
    steps: int = 8,
) -> Tensor:
    """One simultaneous solve for all depths and spatial positions. NFE = 2*steps."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if exact.shape != eps.shape or eps.shape != values.shape:
        raise ValueError("inconsistent state and exact constraint shapes")
    state = torch.where(exact, values, eps)
    dt = 1.0 / steps
    for i in range(steps):
        t = state.new_full((len(state), 1, 1, 1), i * dt)
        first = velocity(state, t).masked_fill(exact, 0)
        trial = torch.where(exact, values, state + dt * first)
        second = velocity(trial, t + dt).masked_fill(exact, 0)
        state = torch.where(exact, values, state + 0.5 * dt * (first + second))
    return state


class _FiLMBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )
        self.film = nn.Linear(256, 2 * width)
        self.second = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x: Tensor, embedding: Tensor) -> Tensor:
        scale, offset = self.film(embedding).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return x + self.second(self.first(x) * (scale + 1) + offset)


class _Stage(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.a = _FiLMBlock(width)
        self.b = _FiLMBlock(width)

    def forward(self, x: Tensor, embedding: Tensor) -> Tensor:
        return self.b(self.a(x, embedding), embedding)


class GridFlow(nn.Module):
    """Shared C2 conditioning, time features and full-state FM solver. One context is shared across all draws."""

    def __init__(self, encoder: nn.Module, sigma_end: float = 0.001):
        super().__init__()
        if not 0 <= sigma_end < 1:
            raise ValueError("expected 0 <= sigma_end < 1")
        self.encoder = encoder
        self.sigma_end = sigma_end
        self.register_buffer("frequencies", 1000.0 * torch.logspace(0, -4, 64), persistent=False)
        self.time_mlp = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))

    draw_batch = 1

    def embedding(self, t, context):
        angle = t.reshape(-1, 1).float() * self.frequencies
        return self.time_mlp(torch.cat([angle.sin(), angle.cos()], dim=-1)) + context.h

    def context_maps(self, out):
        raise NotImplementedError

    def encode_condition(self, condition) -> GridContext:
        """Construct cached condition features without receiving truth or sample metadata."""
        density = condition.c_grid.float()
        sigma = condition.grid_sigma.float()
        observed = condition.observed_mask.bool()
        exact = condition.exact_mask.bool()
        if density.ndim != 4 or tuple(density.shape[1:]) != _SHAPE:
            raise ValueError("Grid flow requires an unpadded [B,30,200,200] grid")
        if any(x.shape != density.shape for x in (sigma, observed, exact)):
            raise ValueError("all gridded condition channels must share a shape")
        invalid = (exact & ~observed) | (exact & (sigma != 0))
        if condition.observed_mask.dtype != torch.bool:
            invalid |= condition.observed_mask != observed
        if condition.exact_mask.dtype != torch.bool:
            invalid |= condition.exact_mask != exact
        invalid |= observed & ~exact & (sigma <= 0)
        invalid |= observed & ~(torch.isfinite(density) & torch.isfinite(sigma))
        if bool(invalid.any()):
            raise ValueError("invalid observed value, mask, or hard/soft uncertainty")
        measured = density.masked_fill(~observed, 0.0)
        values = ((measured - _CENTER) / _SCALE).masked_fill(~observed, 0.0)
        log_sigma = (sigma / _SCALE).clamp_min(1e-6).log().masked_fill(~observed, 0.0)
        out = self.encoder(condition)
        geo = out["raster"][:, 12:16].float()
        auxiliary = torch.cat([values, observed.float(), exact.float(), log_sigma, geo], dim=1)
        maps = self.context_maps(out)
        padding = out["well_padding_mask"].bool()
        if bool(padding.all(dim=1).any()):
            raise ValueError("encoder must supply an unmasked null token for absent wells")
        return GridContext(
            out["h"], tuple(maps), out["well_tokens"], padding, auxiliary, exact, values, measured
        )

    def loss(self, condition, target, generator: torch.Generator | None = None) -> Tensor:
        """Conditional FM loss. Skip the optimizer update for an all-exact batch."""
        context = self.encode_condition(condition)
        clean = (target.rho.float() - _CENTER) / _SCALE
        if clean.shape != context.values.shape:
            raise ValueError("expected target.rho [B,30,200,200]")
        if bool(context.exact.all()):
            return self.head.weight.sum() * 0.0
        device = clean.device if generator is None else generator.device
        eps = torch.randn(clean.shape, device=device, dtype=torch.float32, generator=generator)
        t = torch.rand((len(clean), 1, 1, 1), device=device, dtype=torch.float32, generator=generator)
        t = t.to(clean.device)
        state, velocity = flow_path(
            clean, eps.to(clean.device), t, context.exact, context.values, self.sigma_end
        )
        return velocity_loss(self(state, t, context), velocity, context.exact)

    @torch.no_grad()
    def iter_samples(
        self, context: GridContext, n_samples: int, seed: int, steps: int = 8
    ) -> Iterator[Tensor]:
        """Stream independent fields in kg/m³. No online fitting, clipping or filtering."""
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if bool(context.exact.all()):
            for _ in range(n_samples):
                yield context.measured.clone()
            return
        rng = torch.Generator(device=context.values.device).manual_seed(seed)
        for n, ctx in batches(context, n_samples, self.draw_batch):
            # Keep the same random stream as serial draws, including on accelerator.
            eps = torch.cat(
                [
                    torch.randn(
                        context.values.shape,
                        device=context.values.device,
                        dtype=torch.float32,
                        generator=rng,
                    )
                    for _ in range(n)
                ]
            )
            result = heun(lambda x, t: self(x, t, ctx), eps, ctx.exact, ctx.values, steps)
            rho = torch.where(ctx.exact, ctx.measured, _SCALE * result + _CENTER)
            yield from rho.chunk(n)

    @torch.no_grad()
    def sample(self, context: GridContext, n_samples: int, seed: int, steps: int = 8) -> Tensor:
        """Materialize [S,B,Z,Y,X]. Use iter_samples for bounded live memory."""
        return torch.stack(list(self.iter_samples(context, n_samples, seed, steps)))

    def render(self, samples: Tensor, grid, query=None, chunk_spec=None) -> Tensor:
        """Grid draws already live on the configured grid."""
        if (
            tuple(grid.shape_zyx) != _SHAPE
            or tuple(samples.shape[-3:]) != _SHAPE
            or tuple(grid.spacing_xyz_m) != (1000, 1000, 1000)
            or tuple(grid.origin_xyz_m) != (0, 0, 0)
            or not grid.z_positive_down
        ):
            raise ValueError("Grid flow cannot render a different grid")
        if chunk_spec is not None or query is not None:
            raise NotImplementedError("Grid flow supports whole-grid rendering only")
        return samples

    def log_prob(self, target, context: GridContext) -> Tensor:
        raise NotImplementedError("a flow matching objective is not a posterior log density")


class B0(GridFlow):
    """2.5D conditional velocity U-Net."""

    def __init__(self, encoder, sigma_end=0.001):
        super().__init__(encoder, sigma_end)
        self.stem = nn.Conv2d(5 * _SHAPE[0] + 4, _WIDTHS[0], 3, padding=1)
        self.obs_project = nn.ModuleList(nn.Conv2d(n, n, 1) for n in _WIDTHS[:-1])
        self.down = nn.ModuleList(
            nn.Conv2d(c, d, 3, stride=2, padding=1) for c, d in zip(_WIDTHS[:-1], _WIDTHS[1:])
        )
        self.enc = nn.ModuleList(_Stage(n) for n in _WIDTHS)
        self.well_query_norm = nn.LayerNorm(128)
        self.well_attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.up = nn.ModuleList(nn.Conv2d(c + d, c, 1) for c, d in zip(_WIDTHS[:-1], _WIDTHS[1:]))
        self.dec = nn.ModuleList(_Stage(n) for n in _WIDTHS[:-1])
        self.head = nn.Conv2d(_WIDTHS[0], _SHAPE[0], 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def context_maps(self, out):
        # The encoder operates on the physical domain. Pad right and bottom at
        # each level *after* projection so that no bias fills the exterior.
        maps = []
        for i, proj in enumerate(self.obs_project):
            size = 200 // (2**i)
            features = out["maps"][i]
            if features.shape[-2:] != (size, size):
                raise ValueError("unexpected observation feature resolution")
            pad = 8 // (2**i)
            maps.append(F.pad(proj(features), (0, pad, 0, pad)))
        return maps

    def forward(self, state: Tensor, t: Tensor, context: GridContext) -> Tensor:
        """Projected velocity in standardized coordinates, with shape [B,30,200,200]."""
        if state.shape != context.values.shape or t.shape != (len(state), 1, 1, 1):
            raise ValueError("state, time and context batch dimensions disagree")
        embedding = self.embedding(t, context)
        x = torch.cat([state, context.auxiliary], dim=1)
        x = self.stem(F.pad(x, (0, 8, 0, 8)))
        skips = []
        for i, down in enumerate(self.down):
            x = self.enc[i](x + context.maps[i], embedding)
            if i == 3:
                q = self.well_query_norm(x.flatten(2).transpose(1, 2))
                # A context produced under autocast can be sampled in float32.
                tokens = context.well_tokens.to(dtype=q.dtype)
                attended, _ = self.well_attention(
                    q,
                    tokens,
                    tokens,
                    key_padding_mask=context.well_padding_mask,
                    need_weights=False,
                )
                x = x + attended.transpose(1, 2).reshape_as(x)
            skips.append(x)
            x = down(x)
        x = self.enc[-1](x, embedding)
        for i in reversed(range(len(skips))):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](self.up[i](torch.cat([x, skips[i]], dim=1)), embedding)
        raw = self.head(x)[:, :, :200, :200].float()
        return raw.masked_fill(context.exact, 0.0)
