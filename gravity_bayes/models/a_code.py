"""Scene 1 joint posterior over count, density atoms and active physical parameters."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .flow import MaskedFlow

# Coordinates: theta, slope, alpha, 7 anchors, 8 reference densities
LOW = (-math.pi, 0.012, 0.54)
HIGH = (math.pi, 0.044, 0.81)
STATES = ("interior", "lower_atom", "upper_atom")


@dataclass
class Parameters:
    count: torch.Tensor
    atoms: torch.Tensor
    values: torch.Tensor

    def select(self, i):
        return Parameters(self.count[i], self.atoms[i], self.values[i])


def pack(labels, device):
    counts, atoms, values = [], [], []
    for lab in labels:
        if lab["scenario"] != 1:
            raise ValueError("wrong scenario")
        anchors = lab["groups"]["Series"]
        k = len(anchors)
        if k not in range(4, 8) or len(lab["density"]) != k + 1:
            raise ValueError("unsupported signature")
        counts.append(k)
        atoms.append([STATES.index(s) for s in lab["states"]] + [0] * (7 - k))
        values.append(
            [lab["theta"], lab["slopes"]["Series"], lab["alpha"]]
            + anchors
            + [0.0] * (7 - k)
            + lab["density"]
            + [0.0] * (7 - k)
        )
    return Parameters(
        torch.tensor(counts, device=device),
        torch.tensor(atoms, device=device),
        torch.tensor(values, dtype=torch.float64, device=device),
    )


def layout(n, atoms):
    idx = torch.arange(8, device=n.device)[None]
    horizons = idx[:, :7] < n[:, None]
    rocks = idx <= n[:, None]
    return torch.cat([torch.ones_like(rocks[:, :3]), horizons, rocks & (atoms == 0)], 1), rocks


def transform(params):
    """log |dx/dphysical| is part of the likelihood in km, radians and kg/m³."""
    n, atoms, v = params.count, params.atoms, params.values
    active, rocks = layout(n, atoms)
    v = v.double()

    def bounded(x, low, high):
        t = (x - low) / (high - low)
        if not ((t > 0) & (t < 1)).all():
            raise ValueError("unexpected endpoint, invalid atom label or parameter")
        return torch.logit(t), -torch.log((high - low) * t * (1 - t))

    x, logj = bounded(v[:, :3], v.new_tensor(LOW), v.new_tensor(HIGH))
    p, pj = bounded(torch.where(active[:, 10:], v[:, 10:], 2700.0), 1890.0, 3510.0)
    gaps = torch.where(active[:, 4:10], v[:, 4:10] - v[:, 3:9], 1.0)
    if not (gaps > 0).all():
        raise ValueError("unordered horizons")
    expected = 17 / (n[:, None] - 1).double()
    scaled = (torch.log(gaps / expected)) / 0.35
    y = torch.cat((x, v[:, 3:4] - 8.2, scaled, p), 1)
    jac = torch.cat((logj, torch.zeros_like(v[:, 3:4]), -torch.log(gaps * 0.35), pj), 1)
    return torch.where(active, y, 0.0).float(), torch.where(active, jac, 0.0).sum(1).float()


def untransform(x, n, atoms):
    _, rock = layout(n, atoms)
    lo, hi = x.new_tensor(LOW), x.new_tensor(HIGH)
    triple = lo + (hi - lo) * x[:, :3].sigmoid()
    gap = (17 / (n[:, None] - 1)) * torch.exp(x[:, 4:10] * 0.35)
    anchors = torch.cat((x[:, 3:4] + 8.2, gap), 1).cumsum(1)
    p = 1890 + 1620 * x[:, 10:].sigmoid()
    p = torch.where(atoms == 2, 3510.0, torch.where(atoms == 1, 1890.0, p))
    values = torch.cat((triple, torch.where(rock[:, 1:], anchors, 0.0), torch.where(rock, p, 0.0)), 1)
    return Parameters(n, atoms, values)


def render(params, c, return_units=False):
    """Compact planar renderer, accepting predicted state and C3 only. No true recipe."""
    if c.profile != "C3-code" or c.background is None:
        raise ValueError("complete generating conditions required")
    v = params.values
    grid = torch.arange(200, device=v.device, dtype=v.dtype) - 99.5
    theta = v[:, 0, None, None]
    a, b = theta.cos(), theta.sin()
    lift = v[:, 1, None, None] * (a * grid + b * grid[:, None]) + 0.006 * (-b * grid + a * grid[:, None])
    z = torch.arange(30, device=v.device, dtype=v.dtype)[None, :, None, None]
    depth = z + 0.5 - lift[:, None]
    ids = torch.zeros_like(depth, dtype=torch.long)
    for j in range(7):
        ids = ids + ((depth >= v[:, 3 + j, None, None, None]) & (params.count[:, None, None, None] > j))
    H = c.seafloor.double() / 1000
    is_water = z + 0.5 < H
    first = (~is_water).int().argmax(1, keepdim=True)
    rock = torch.where(is_water, ids.gather(1, first), ids)
    ref = v[:, 10:].gather(1, rock.flatten(1)).reshape_as(depth)
    water = (H - z).clamp(0, 1)
    frac = v[:, 2, None, None, None] * c.rock_weight_map[:, None]
    rho = water * 1000 + (1 - water) * (c.background * (1 - frac) + frac * ref)
    rho = torch.where(c.exact_mask, c.c_grid, rho.float())
    return (rho, torch.where(is_water, 0, ids + 1)) if return_units else rho


class ACode(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.count = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 4))
        self.condition = nn.Linear(256, 128)
        self.count_emb = nn.Embedding(4, 128)
        self.atom_emb = nn.Embedding(4, 128)
        self.position = nn.Parameter(torch.randn(8, 128) * 0.02)
        self.seq = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.atom_out = nn.Linear(128, 3)
        self.register_buffer("causal", torch.ones(8, 8, dtype=torch.bool).triu(1))
        self.discrete = nn.Linear(4 + 8 * 3, 32)
        self.flow = MaskedFlow(18, 288)

    def encode_condition(self, c):
        if c.profile != "C3-code":
            raise ValueError("requires C3-code")
        return self.encoder(c)["h"].float(), c

    def _atoms(self, h, n, atoms):
        tokens = self.atom_emb(F.pad(atoms[:, :-1], (1, 0), value=3))
        tokens = tokens + self.position + (self.condition(h) + self.count_emb(n - 4))[:, None]
        return self.atom_out(self.seq(tokens, mask=self.causal))

    def _context(self, h, n, atoms):
        active, rocks = layout(n, atoms)
        state = F.one_hot(atoms, 3) * rocks[..., None]
        onehot = torch.cat([F.one_hot(n - 4, 4), state.flatten(1)], 1).float()
        return torch.cat([h, self.discrete(onehot)], 1), active, rocks

    def log_prob(self, target, context):
        h, _ = context
        params = target if isinstance(target, Parameters) else pack(target.labels, h.device)
        n, a = params.count, params.atoms
        x, j = transform(params)
        ctx, active, rocks = self._context(h, n, a)
        count_lp = -F.cross_entropy(self.count(h), n - 4, reduction="none")
        atom_lp = -F.cross_entropy(self._atoms(h, n, a).transpose(1, 2), a, reduction="none")
        return count_lp + (atom_lp * rocks).sum(1) + self.flow.log_prob(x, ctx, active) + j

    def loss(self, condition, target, generator=None):
        return -self.log_prob(target, self.encode_condition(condition)).mean()

    @torch.no_grad()
    def sample(self, context, n_samples, seed):
        return self._sample(context, n_samples, seed, None)

    @torch.no_grad()
    def sample_given_count(self, context, n_samples, seed, count):
        """AC1 control only. AC2 always samples the count from gravity and allowed conditions."""
        return self._sample(context, n_samples, seed, count)

    def _sample(self, context, n_samples, seed, count):
        h, _ = context
        if n_samples < 1:
            raise ValueError("empty posterior")
        b = len(h)
        h = h.repeat(n_samples, 1)
        g = torch.Generator(device=h.device).manual_seed(seed)

        def draw(scores):
            return torch.multinomial(scores.softmax(-1), 1, generator=g)[:, 0]

        if count is None:
            n = draw(self.count(h)) + 4
        else:
            if (
                count.dtype != torch.long
                or count.shape != (b,)
                or not ((count >= 4) & (count <= 7)).all()
            ):
                raise ValueError("invalid conditional count")
            n = count.to(h.device).repeat(n_samples)
        a = torch.zeros(len(h), 8, device=h.device, dtype=torch.long)
        for k in range(8):
            a[:, k] = torch.where(n >= k, draw(self._atoms(h, n, a)[:, k]), 0)
        ctx, mask, _ = self._context(h, n, a)
        p = untransform(self.flow.sample(ctx, mask, g), n, a)
        return Parameters(n.view(n_samples, b), a.view(n_samples, b, 8), p.values.view(n_samples, b, 18))

    def iter_render(self, samples, context):
        for i in range(len(samples.count)):
            yield render(samples.select(i), context[1])

    def render(self, samples, context):
        return torch.stack(list(self.iter_render(samples, context)))
