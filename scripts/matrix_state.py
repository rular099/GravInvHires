"""Verify a paired run and its files before skipping, starting or resuming it."""

from pathlib import Path
import os
import sys
from gravity_bayes.config import Config
from gravity_bayes.data.store import Store
from gravity_bayes.training import load_checkpoint, read


def state(path, cfg, root, runs):
    if cfg.seed != 1729 or cfg.mode != "gz_only" or cfg.spectrum or not cfg.grid:
        raise ValueError("not a paired grid trial")
    if path.name != f"{cfg.experiment}_{cfg.mode}_{cfg.seed}":
        raise ValueError("unexpected matrix directory")
    if not path.exists() or not any(path.iterdir()):
        return "start"
    store = Store(root, runs, cfg)
    heartbeat = read(path / "heartbeat.json") if (path / "heartbeat.json").exists() else {}
    complete = heartbeat.get("status") in ("early_stopped", "finished")
    for filename in ["last.pt", "best.pt"] if complete else ["last.pt"]:
        checkpoint = load_checkpoint(path / filename)
        p = checkpoint["provenance"]
        if (
            checkpoint["pilot"]
            or Config(**checkpoint["config"]) != cfg
            or p["split_hash"] != store.split_hash
            or p["data_hashes"] != store.audit["hashes"]
            or p["normalizer"] != store.scales
            or checkpoint["ema"] is None
        ):
            raise ValueError(f"checkpoint mismatch in {path}/{filename}")
        if filename == "last.pt" and complete and checkpoint["step"] != heartbeat["step"]:
            raise ValueError("inconsistent final step")
        if filename == "best.pt" and not (path / f"posterior_{checkpoint['step']}.json").is_file():
            raise ValueError("missing posterior evaluation")
        del checkpoint
    return "done" if complete else "resume"


if __name__ == "__main__":
    cfg = Config.read(sys.argv[1])
    print(state(Path(sys.argv[2]), cfg, Path(os.environ["CACHE_ROOT"]), Path(os.environ["RUN_ROOT"])))
