"""Read-only CPU checks on an immutable best checkpoint snapshot. No test inference."""

import argparse, hashlib, os, time, resource
from pathlib import Path
from collections import Counter
import numpy as np
import torch

from gravity_bayes.data.audit import write
from gravity_bayes.data.conditions import make_condition, permitted_arrays
from gravity_bayes.models.a_code import pack, transform
from gravity_bayes.training import restore_model, load_checkpoint


@torch.no_grad()
def verify(file, root, runs, out):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    device = torch.device("cpu")
    model, store, code = restore_model(file, device, root, runs)
    if store.cfg.route != "acode":
        raise ValueError("C3-only diagnostic")
    checkpoint = load_checkpoint(file)
    if checkpoint["pilot"]:
        raise ValueError("requires production checkpoint")
    step = checkpoint["step"]
    del checkpoint
    checks = []
    # Preserve one example per distinct count and per atom placement from train.
    signatures = Counter()
    cases = []
    for k in store.splits["train"]:
        label = store.labels[k]
        signature = (len(label["groups"]["Series"]), tuple(label["states"]))
        if signature not in signatures:
            cases.append(k)
        signatures[signature] += 1
    for k in cases + store.splits["val"]:
        row = store.records[k]
        seed = 710000 + int(k[1:])
        c = store.condition([k], seed)
        with np.load(root / row["metadata"], allow_pickle=False) as data:
            changed = dict(data)
        for key in (
            "unit_id",
            "model_recipe",
            "background_kg_m3",
            "fault_block",
            "reference_kg_m3",
            "station_id",
            "seed",
            "scenario",
            "anchor",
            "depth_priors",
        ):
            changed[key] = None
        fields = np.load(root / row["fields"], allow_pickle=False)
        fields[1:] = np.nan  # no unused clean derivative channels may leak into gz-only
        inputs = permitted_arrays(changed, "C3-code")
        masked = make_condition(
            [(fields, inputs, root / "M246" / (k + ".npz"))], "C3-code", store.cfg.noise(), seed
        )
        if c.digest() != masked.digest():
            raise RuntimeError("condition leakage: " + k)
        ctx = model.encode_condition(c)
        h, _ = ctx
        p = pack([store.labels[k]], device)
        cond, active, _ = model._context(h, p.count, p.atoms)
        x, _ = transform(p)
        z, ld = model.flow.transform(x, cond, active)
        xx, inv = model.flow.transform(z, cond, active, True)
        lp = model.log_prob(p, ctx)
        if not torch.isfinite(lp).all():
            raise RuntimeError("nonfinite likelihood")
        checks.append(
            dict(
                id=k,
                split=row["split"],
                inverse_max=float(abs(x - xx).max()),
                logdet_residual=float(abs(ld + inv).max()),
                nll=-lp.item(),
            )
        )
    maximum = max(r["inverse_max"] for r in checks)
    result = dict(
        step=step,
        code_hash=code,
        checkpoint_hash=hashlib.sha256(file.read_bytes()).hexdigest(),
        validation=len(store.splits["val"]),
        training_signatures=len(signatures),
        checked=len(checks),
        all_condition_digests_identical=True,
        inverse_max=maximum,
        max_logdet_residual=max(r["logdet_residual"] for r in checks),
        passed=maximum < 1e-5,
        elapsed_s=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope="C3-code gz_only, one training case per signature and every validation case",
        config=store.cfg.resolve(),
        rows=checks,
    )
    write(out, result)
    print({k: v for k, v in result.items() if k not in ("config", "rows")}, flush=True)
    if maximum >= 1e-5:
        raise RuntimeError("trained RQ round-trip exceeds T06 limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, Path(os.environ["CACHE_ROOT"]), Path(os.environ["RUN_ROOT"]), args.output)
