"""Export scalar validation records. No checkpoint, geophysical arrays or raw parameters."""

import argparse
import json
from pathlib import Path
import numpy as np
from gravity_bayes.data.audit import read_index, write


def count_baseline(records, labels):
    def counts(split):
        rows = (r for r in records if r["scenario"] == "1" and r["split"] == split)
        return np.bincount([len(labels[r["id"]]["groups"]["Series"]) - 4 for r in rows], minlength=4)

    train, val = counts("train"), counts("val")
    if train.sum() != 666 or val.sum() != 83:
        raise ValueError("wrong scene-1 populations")
    p = train / train.sum()
    return dict(
        choices=[4, 5, 6, 7],
        n_train=train.tolist(),
        n_val=val.tolist(),
        majority_count=int(4 + p.argmax()),
        majority_correct=int(val[p.argmax()]),
        prior_count_brier=float(1 + (p * p).sum() - 2 * p @ val / val.sum()),
        uniform_brier=0.75,
    )


def summary(run, through=None):
    read = lambda name: json.loads((run / name).read_text())
    info = read("provenance.json")
    cfg = read("resolved.json")
    validation = {}
    attempts = []
    with (run / "metrics.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            event = json.loads(line)
            if through and event.get("step", 0) > through:
                break
            if "validation_loss" in event:
                validation[event["step"]] = event
            elif "step" in event:
                attempts.append(event)
    if not attempts:
        raise RuntimeError("no logged steps")
    for step, row in validation.items():
        if "posterior" in row:
            source = read(f"posterior_{step}.json")
            if source["split_hash"] != info["split_hash"] or source["version"] != info["code_hash"]:
                raise RuntimeError("mismatched report provenance")
            row.update(
                ci95_by_parent=source["ci95_by_parent"],
                count=source["count"],
                resources=source["resources"],
            )
    result = dict(
        config=cfg,
        revision=info["commit"],
        source_hash=info["code_hash"],
        split_hash=info["split_hash"],
        last_logged_train_step=attempts[-1]["step"],
        last_logged_training_loss=attempts[-1]["loss"],
        peak_resources=attempts[-1]["resources"],
        validation=list(validation.values()),
    )
    if cfg["route"] == "acode":
        import os

        result["baseline"] = count_baseline(
            read_index(Path(os.environ["CACHE_ROOT"])),
            json.loads((Path(os.environ["RUN_ROOT"]) / "audit_s1" / "labels.json").read_text()),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    result = summary(args.run, args.through)
    write(args.out, result)
    print(result["last_logged_train_step"], len(result["validation"]), result.get("baseline"))
