"""Bounded batch loading; parent-index and joint-noise RNG are independent."""

import hashlib, json
import numpy as np
import torch
from .audit import read_index
from .conditions import make_condition, permitted_arrays, Target


class Store:
    def __init__(self, root, runs, cfg, pilot=False):
        self.root = root
        self.cfg = cfg
        self.out = runs / ("audit_s1" if cfg.route == "acode" else "audit")
        if pilot and not (self.out / "generator_contract.json").exists():
            self.out = runs / "audit_s1"
        audit = json.loads((self.out / "generator_contract.json").read_text())
        self.audit = audit
        self.index_hash = hashlib.sha256((root / "index.csv").read_bytes()).hexdigest()
        if audit["hashes"]["index.csv"] != self.index_hash or audit["failures"]:
            raise RuntimeError("audit mismatch or missing files")
        self.records = {r["id"]: r for r in read_index(root)}
        self.labels = {}
        if cfg.route == "acode":
            self.labels = json.loads((self.out / "labels.json").read_text())
            self.labels = {
                k: {
                    s: r[s]
                    for s in ("scenario", "groups", "theta", "slopes", "density", "alpha", "states")
                }
                for k, r in self.labels.items()
            }
            self.records = {k: r for k, r in self.records.items() if r["scenario"] == "1"}
            if self.labels.keys() != self.records.keys():
                raise RuntimeError("missing labels")
        if cfg.route == "projection":
            manifest = runs / ("pilot_projection.jsonl" if pilot else "projections.jsonl")
            with manifest.open() as f:
                for line in f:
                    r = json.loads(line)
                    if self.records[r["id"]]["split"] != r["split"]:
                        raise RuntimeError("split conflict")
                    if r["status"] == "ok":
                        self.labels[r["id"]] = r["label"]
                    elif r["status"] != "unsupported_topology":
                        raise RuntimeError(r["id"])
            self.records = {k: r for k, r in self.records.items() if k in self.labels}
        self.splits = {
            s: [k for k, r in self.records.items() if r["split"] == s] for s in ("train", "val", "test")
        }
        self.split_hash = hashlib.sha256(json.dumps(self.splits, sort_keys=True).encode()).hexdigest()
        self.scales = audit["training_rms"]
        if not pilot and cfg.route != "acode" and audit["scope"] != "all":
            raise RuntimeError("P0 incomplete")

    def condition(self, keys, seed):
        items = []
        for key in keys:
            row = self.records[key]
            obs = np.load(self.root / row["fields"], allow_pickle=False)
            with np.load(self.root / row["metadata"], allow_pickle=False) as m:
                inputs = permitted_arrays(m, self.cfg.profile)
            cache = self.root / "M246" / (key + ".npz") if self.cfg.profile == "C3-code" else None
            items.append((obs, inputs, cache))
        return make_condition(items, self.cfg.profile, self.cfg.noise(), seed)

    def target(self, keys, with_volume=False):
        rho = None
        if with_volume or self.cfg.route == "b0":
            rho = torch.from_numpy(
                np.stack(
                    [np.load(self.root / self.records[k]["density"], allow_pickle=False) for k in keys]
                )
            )
        return Target(rho, [self.labels[k] for k in keys] if self.labels else [])

    def batch(self, keys, seed, device, with_volume=False):
        return self.condition(keys, seed).to(device), self.target(keys, with_volume).to(device)
