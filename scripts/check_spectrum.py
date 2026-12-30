"""Isolated CPU smoke. One disposable B0 head update, no saved weights."""

import os, time, resource
from pathlib import Path
import torch
from gravity_bayes.config import Config
from gravity_bayes.data.store import Store
from gravity_bayes.data.audit import write
from gravity_bayes.models.factory import build


def check(name, root, runs):
    cfg = Config.read("configs/" + name + "_gzfft.yaml")
    torch.manual_seed(cfg.seed)
    start = time.monotonic()
    data = Store(root, runs, cfg)
    key = data.splits["train"][0]
    c, t = data.batch([key], 12345, torch.device("cpu"))
    model = build(cfg, data.scales)
    layer = model.encoder.spectral
    assert layer is not None and cfg.spectrum
    obs = c.obs
    with torch.no_grad():
        first = layer.features(obs)
        # Poison all unobserved channels, leaving measured gz unchanged.
        obs.field[:, 1:] = float("nan")
        assert torch.equal(first, layer.features(obs))
        obs.field[:, 1:] = 0.0
        token = layer(obs)
        assert token.shape == (1, 32, 128)
    loss = model.loss(c, t, torch.Generator().manual_seed(576))
    loss.backward()
    initial_norm = torch.nn.utils.clip_grad_norm_(
        layer.parameters(), float("inf"), error_if_nonfinite=True
    )
    head_steps = 0
    backward_id = key
    if cfg.route == "b0":
        # B0's zero-initialized output projection blocks all upstream gradients at step 0.
        assert (
            not model.head.weight.count_nonzero()
            and initial_norm == 0
            and model.head.weight.grad.norm() > 0
        )
        torch.optim.AdamW(model.head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay).step()
        head_steps = 1
        model.zero_grad(set_to_none=True)
        backward_id = data.splits["train"][1]
        c, t = data.batch([backward_id], 12346, torch.device("cpu"))
        loss = model.loss(c, t, torch.Generator().manual_seed(577))
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(layer.parameters(), float("inf"), error_if_nonfinite=True)
    if not torch.isfinite(loss) or norm <= 0:
        raise ValueError("invalid spectral path")
    result = dict(
        route=cfg.route,
        training_id=key,
        backward_id=backward_id,
        initial_spectral_grad_norm=initial_norm.item(),
        disposable_head_updates=head_steps,
        profile=cfg.profile,
        mode=cfg.mode,
        spectrum_shape=list(first.shape),
        token_shape=list(token.shape),
        additional_parameters=sum(p.numel() for p in layer.parameters()),
        ignored_unused_channels=True,
        loss=loss.item(),
        spectral_grad_norm=norm.item(),
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    root = Path(os.environ["CACHE_ROOT"])
    runs = Path(os.environ["RUN_ROOT"])
    report = dict(
        device="cpu",
        persisted_updates=0,
        batch=1,
        scope="real train subset, forward/backward connectivity only",
        checks=[check(name, root, runs) for name in ("acode_s1", "b_grid_200")],
    )
    write(runs / "spectrum" / "input_smoke.json", report)
