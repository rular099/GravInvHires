"""Cross-route C2 parity and real data loading, after the complete P0 audit."""

from pathlib import Path
import json, os, time
import torch

from gravity_bayes.data.audit import write
from gravity_bayes.data.store import Store
from gravity_bayes.config import Config
from gravity_bayes.models.factory import build
from gravity_bayes.profile import guard


def main():
    start = time.monotonic()
    root = Path(os.environ["CACHE_ROOT"])
    runs = Path(os.environ["RUN_ROOT"])
    device = torch.device("cpu")
    ac, b, a = (
        Store(root, runs, Config.read(Path("configs") / (s + ".yaml")))
        for s in ["acode_s1", "b_grid_200", "a_general_v1"]
    )
    report = json.loads((runs / "projections.summary.json").read_text())
    if report["scope"] != "all" or report["failures"] or report["index_sha256"] != b.index_hash:
        raise RuntimeError("wrong projection manifest")
    torch.manual_seed(b.cfg.seed)
    initial = guard(b.cfg, device, root)
    results = {}
    for name in ["train", "val", "test"]:
        if not set(ac.splits[name]) <= set(a.splits[name]) <= set(b.splits[name]):
            raise RuntimeError("misaligned identities")
        if len(a.splits[name]) != report["by_split"][name]["ok"]:
            raise RuntimeError("projection split coverage")
        results[name] = [len(s.splits[name]) for s in (ac, b, a)]
    # C2 and C3 are deliberately distinct. A1 and B0 must see identical C2 on a common row.
    keys = [
        next(k for k in a.splits["val"] if a.records[k]["scenario"] == str(s))
        for s in (1, 2, 5, 6, 7, 8, 11)
    ]
    for k in keys:
        seed = 710000 + int(k[1:])
        x = b.condition([k], seed)
        y = a.condition([k], seed)
        if x.digest() != y.digest() or x.background is not None or x.exact_mask.any():
            raise RuntimeError("C2 information mismatch")
        truth = b.target([k]).rho
        if not (
            x.observed_mask.any() and not torch.equal(x.c_grid[x.observed_mask], truth[x.observed_mask])
        ):
            raise RuntimeError("soft observation did not change")
    # CPU shape/gradient smoke uses a genuine training row only, with no optimizer.
    model = build(b.cfg, b.scales)
    c, t = b.batch([b.splits["train"][-1]], 4801, device)
    loss = model.loss(c, t, torch.Generator().manual_seed(5773))
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not (torch.isfinite(loss) and grad > 0):
        raise RuntimeError("B0 numerical failure")
    check = dict(
        passed=True,
        phase="C2 parity + B0 CPU gradient with full training statistics",
        config=b.cfg.resolve(),
        source_scope=b.audit["scope"],
        index_hash=b.index_hash,
        order=["acode", "b0", "projection"],
        sizes=results,
        validation_keys=keys,
        split_hash=b.split_hash,
        real_batch=1,
        optimizer_steps=0,
        device="cpu",
        elapsed_s=time.monotonic() - start,
        initial=initial,
        peak=guard(b.cfg, device, root),
        grad_norm=grad.item(),
        loss=loss.item(),
    )
    write(runs / "audit" / "route_preflight.json", check)
    print(check["sizes"], loss.item(), grad.item(), flush=True)


if __name__ == "__main__":
    main()
