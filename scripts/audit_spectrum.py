"""Offline only. Compare frequency representations with stored clean observations."""

from pathlib import Path
from collections import Counter
import hashlib, json, os, resource, time
import numpy as np
import torch
from gravity_bayes.data.audit import read_index, write
from gravity_bayes.data.conditions import observed, NoiseSpec
from gravity_bayes.models.spectrum import edge_window, tapered_fft
from gravity_bayes.physics.operator import GravityOperator


def energy(s):
    power = s.abs().square()
    power[..., 1:-1] *= 2
    return power


@torch.no_grad()
def main():
    t = time.monotonic()
    root = Path(os.environ["CACHE_ROOT"])
    runs = Path(os.environ["RUN_ROOT"])
    audit = json.loads((runs / "audit/generator_contract.json").read_text())
    if (
        audit["scope"] != "all"
        or audit["failures"]
        or audit["hashes"]["index.csv"] != hashlib.sha256((root / "index.csv").read_bytes()).hexdigest()
    ):
        raise RuntimeError("expected fully audited data")
    rows = [r for r in read_index(root) if r["split"] == "train"]
    if len(rows) != 8000:
        raise RuntimeError("missing training cases")
    print("training rows", len(rows), flush=True)
    window = edge_window(dtype=torch.float64)
    radial = torch.hypot(torch.fft.rfftfreq(200, d=1.0)[None, :], torch.fft.fftfreq(200, d=1.0)[:, None])
    masks = torch.stack(
        [
            radial <= 1 / 64,
            (radial > 1 / 64) & (radial <= 1 / 16),
            (radial > 1 / 16) & (radial <= 1 / 4),
            radial > 1 / 4,
        ]
    )
    seen = Counter()
    ratios = []
    op = GravityOperator()
    records = []
    totals = torch.zeros(3, 4, dtype=torch.float64)
    rng = torch.Generator().manual_seed(1729)
    for offset in range(0, len(rows), 16):
        batch = rows[offset : offset + 16]
        fields = torch.from_numpy(
            np.stack([np.load(root / r["fields"], allow_pickle=False) for r in batch])
        )
        gz = fields[:, 0].double()
        raw = torch.fft.rfft2(gz, norm="ortho")
        taper = tapered_fft(gz, window)
        # Paired simulation, never supplied as separate signals to the network.
        measured_batch = observed(fields, NoiseSpec(), rng).field[:, 0].double()
        noise = tapered_fft(measured_batch - gz, window)
        for j, z in enumerate([raw, taper, noise]):
            power = energy(z).sum(0)
            totals[j] += (power * masks).sum((1, 2))
        for i, r in enumerate(batch):
            if seen[r["scenario"]] >= 3:
                continue
            seen[r["scenario"]] += 1
            # Density is used only for an offline reproduction check.
            rho = np.load(root / r["density"], allow_pickle=False)
            regenerated = op.forward(torch.from_numpy(rho).double())[0]
            physical = torch.fft.rfft2(regenerated, norm="ortho")
            relative = (energy(physical - raw[i]).sum() / energy(raw[i]).sum()).sqrt()
            ratios.append(float(relative))
            obs = observed(
                fields[i : i + 1], NoiseSpec(), torch.Generator().manual_seed(400000 + int(r["id"][1:]))
            )
            measured = obs.field[0, 0]
            spectrum = torch.fft.rfft2(measured, norm="ortho")
            roundtrip = torch.fft.irfft2(spectrum, s=(200, 200), norm="ortho")
            records.append(
                dict(
                    id=r["id"],
                    scene=int(r["scenario"]),
                    relative_clean_fft_error=float(relative),
                    measured_roundtrip_rel=float((roundtrip - measured).norm() / measured.norm()),
                    measured_vs_recomputed_clean_rms_mgal=float(
                        (measured - regenerated).square().mean().sqrt()
                    ),
                )
            )
        if offset % 1600 == 0:
            print(offset, flush=True)
    if len(seen) != 12 or min(seen.values()) != 3:
        raise RuntimeError("incomplete scenario sampling")
    report = dict(
        n=len(rows),
        split="train",
        fields=["gz", "gxz", "gyz", "gzz"],
        grid_yx=[200, 200],
        dx_dy_m=[1000, 1000],
        index_hash=audit["hashes"]["index.csv"],
        sigma_gz_mgal=NoiseSpec().gz_sigma,
        wavelength_km=[">=64", "16 to <64", "4 to <16", "<4"],
        power="sum of squared clean gz coefficients over all train cases, Hermitian weights",
        power_fraction=dict(
            zip(
                ["raw", "cosine_taper_20_cells"], (totals[:2] / totals[:2].sum(1, keepdim=True)).tolist()
            )
        ),
        noise_simulation="observed(), seed 1729 in index order, 16 train cases per batch",
        tapered_signal_to_noise_power=(totals[1] / totals[2]).tolist(),
        paired=len(records),
        max_clean_fft_rel=max(ratios),
        max_noisy_roundtrip_rel=max(r["measured_roundtrip_rel"] for r in records),
        mean_noise_rms_mgal=float(
            np.mean([r["measured_vs_recomputed_clean_rms_mgal"] for r in records])
        ),
        elapsed_s=time.monotonic() - t,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(report, flush=True)
    write(runs / "spectrum" / "frequency_audit.json", dict(report, rows=records))
    if max(ratios) > 1e-5 or report["max_noisy_roundtrip_rel"] > 1e-5:
        raise RuntimeError("FFT audit failed")


if __name__ == "__main__":
    main()
