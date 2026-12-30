"""Real training and sampler regression: a stopped run vs an uninterrupted run."""

import os, sys, time, fcntl
from pathlib import Path
import torch
from gravity_bayes.config import Config
from gravity_bayes.training import run_training, restore_model, verification, load_checkpoint
from gravity_bayes.evaluation import score_case, validate
from gravity_bayes.data.audit import write
from gravity_bayes.profile import guard


def test(cfg, root, runs, device):
    start = time.monotonic()
    base = root / "restarts" / f"{cfg.experiment}_{int(time.time())}"

    def train(which, k, resume=False):
        return run_training(cfg, root, runs, device, base / which, resume, k)

    first = train("A", 2)
    train("B", 1)
    second = train("B", 2, True)
    assert first["keys"] == second["keys"]
    left, right = (load_checkpoint(base / t / "last.pt") for t in ["A", "B"])
    delta = abs(first["loss"] - second["loss"])
    maximum = max(
        float((x.double() - right["model"][name].double()).abs().max())
        for name, x in left["model"].items()
    )
    if delta > 1e-4 or maximum > 1e-4:
        raise RuntimeError((delta, maximum))
    model, store, version = restore_model(base / "B" / "last.pt", device, root, runs)
    if cfg.route == "acode":
        verification(store, runs)
    validation = store.splits["val"]
    if cfg.route != "acode" and store.audit["scope"] != "all":
        # No validation metrics on an incomplete B0/BA split.
        validation = []
    metrics = None
    if validation:
        key = validation[0]
        metrics = score_case(model, store, key, 4, device, 710000 + int(key[1:]))
        metrics.update(validation_loss=validate(model, store, validation[: cfg.microbatch], device))
    report = dict(
        passed=True,
        route=cfg.route,
        scope=store.audit["scope"],
        code_hash=version,
        config=cfg.resolve(),
        next_loss_max=delta,
        weights_max=maximum,
        initial_seed=cfg.seed,
        next_keys=first["keys"],
        pilot_metrics=metrics,
        elapsed_s=time.monotonic() - start,
        resources=guard(cfg, device, root),
    )
    write(runs / "profiles" / f"{cfg.experiment}_restart.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    root = Path(os.environ["CACHE_ROOT"])
    with (root / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in sys.argv[1:]:
            test(Config.read(path), root, Path(os.environ["RUN_ROOT"]), torch.device("cuda:0"))
