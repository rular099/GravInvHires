import os, time, resource, shutil
from pathlib import Path
import torch
from .data.audit import write
from .data.store import Store
from .models.factory import build


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory(device):
    result = {"rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        result.update(
            allocated_peak=torch.cuda.max_memory_allocated(device),
            reserved_peak=torch.cuda.max_memory_reserved(device),
            free_vram=free,
            total_vram=total,
        )
    with open("/proc/meminfo") as f:
        result["available"] = (
            int(next(row for row in f if row.startswith("MemAvailable")).split()[1]) * 1024
        )
    with open("/proc/self/io") as f:
        result["io"] = {
            k: int(v)
            for k, v in (row.split(":") for row in f)
            if k in ("read_bytes", "write_bytes", "rchar", "wchar")
        }
    return result


def guard(cfg, device, path):
    m = memory(device)
    if (
        m["available"] < cfg.min_available_gib * 2**30
        or m.get("free_vram", float("inf")) < cfg.min_free_vram_gib * 2**30
    ):
        raise RuntimeError(f"reserve reached: {m}")
    if shutil.disk_usage(path).free < cfg.min_free_disk_gib * 2**30:
        raise RuntimeError("disk reserve")
    return m


def profile(cfg, root, runs, device):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    start = time.monotonic()
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.set_per_process_memory_fraction(
            0.65, device.index if device.index is not None else torch.cuda.current_device()
        )
    initial = guard(cfg, device, root)
    store = Store(root, runs, cfg, pilot=True)
    train = store.splits["train"]
    model = build(cfg, store.scales).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    stats = []
    for i in range(3):
        guard(cfg, device, root)
        keys = train[cfg.microbatch * i : cfg.microbatch * (i + 1)]
        begin = time.monotonic()
        c, t = store.batch(keys, 100 + i, device)
        sync(device)
        after = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss = model.loss(c, t, torch.Generator(device=device).manual_seed(i))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sync(device)
        stats.append(
            dict(
                keys=keys,
                loss=loss.item(),
                grad_norm=norm.item(),
                io_s=after - begin,
                compute_s=time.monotonic() - after,
            )
        )
        print(stats[-1], flush=True)
    model.eval()
    with torch.no_grad():
        ctx = model.encode_condition(c)
        sync(device)

        def sample(seed):
            if cfg.route == "b0":
                return model.sample(ctx, 1, seed, steps=cfg.heun_steps)
            return model.render(model.sample(ctx, 1, seed), ctx)

        sample(12)
        sync(device)
        start_sample = time.monotonic()
        x = sample(13)
        sync(device)
        sample_s = time.monotonic() - start_sample
        y = sample(13)
        z = sample(14)
        error = float((x - y).abs().max())
        rel = float((x - y).norm() / x.norm().clamp_min(1))
        std = float((x - z).abs().mean())
        if not (error < 1e-3 and rel < 1e-6 and std > 0 and torch.isfinite(x).all()):
            raise RuntimeError((error, std))
    report = dict(
        route=cfg.route,
        profile=cfg.profile,
        target_kind=cfg.target_kind,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        passed=True,
        phase="three_real_microbatches_pilot_not_production",
        initial=initial,
        peak=guard(cfg, device, root),
        elapsed_s=time.monotonic() - start,
        sample_s=sample_s,
        repeated_relative=rel,
        repeated_max=error,
        draw_mae=std,
        params=sum(p.numel() for p in model.parameters()),
        rows=stats,
        config=cfg.resolve(),
        split_hash=store.split_hash,
    )
    write(runs / "profiles" / (cfg.experiment + ".json"), report)
    print(report["peak"], report["params"], sample_s, error, std, flush=True)


if __name__ == "__main__":
    import sys
    from .config import Config

    profile(
        Config.read(sys.argv[1]),
        Path(os.environ["CACHE_ROOT"]),
        Path(os.environ["RUN_ROOT"]),
        torch.device("cuda:0"),
    )
