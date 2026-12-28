"""Copy verified index entries once, using bounded I/O. Never write the original tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import resource
import shutil
import time
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(root, dest, output, reserve=30):
    start = time.monotonic()
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("Cache must be separate from DATA_ROOT")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    index = (root / "index.csv").read_bytes()
    rows = list(csv.DictReader(index.decode("utf-8-sig").splitlines()))
    assert len({r["id"] for r in rows}) == len(rows) == 10000
    for name in ["index.csv", "station_split.json", "summary.json"]:
        source = (root / name).read_bytes()
        if (dest/name).exists() and (dest/name).read_bytes() != source:
            raise RuntimeError("Index changed, use a new versioned cache")
        (dest/name).write_bytes(source)
    groups = {"density": "npy", "fields": "npy", "metadata": "npz"}
    for g in groups:
        (dest/g).mkdir(exist_ok=True)
    errors, read, copied, count = [], 0, 0, 0
    # Stage the full scene 1 cohort first so pilot checks can run while the rest copies.
    def copy_row(row):
        read = copied = count = 0
        errors = []
        for group,ext in groups.items():
            rel = row[group]
            if rel != f"{group}/{row['id']}.{ext}" or "/" in row["id"]:
                raise ValueError(rel)
            source, target = root/rel, dest/rel
            try:
                if source.stat().st_size != int(row[group+"_bytes"]):
                    raise ValueError("source file size")
                cached = target.exists()
                buf = (target if cached else source).read_bytes()
                read += len(buf)
                if sha(buf) != row[group+"_sha256"]:
                    raise ValueError("cache hash" if cached else "source hash")
                if not cached:
                    tmp = target.with_suffix(f".{os.getpid()}.part")
                    tmp.write_bytes(buf)
                    tmp.replace(target)
                    copied += len(buf)
                count += 1
            except (OSError, ValueError) as exc:
                errors.append([rel, type(exc).__name__, getattr(exc,"errno",None) or str(exc)])
        return read,copied,count,errors
    rows.sort(key=lambda r:r["scenario"]!="1")
    def parallel():
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(rows),48):
                if shutil.disk_usage(dest).free < reserve * 2**30:
                    raise OSError("Free disk reserve reached")
                yield from pool.map(copy_row, rows[start:start+48])
    for i, (x,y,n,err) in enumerate(parallel(),1):
        read += x
        copied += y
        count += n
        errors.extend(err)
        if i % 100 == 0 or i in (1,833,len(rows)):
            report=dict(rows=i,verified=count,errors=errors,read_bytes=read,copied_bytes=copied,
                        complete=i==len(rows) and not errors, index_sha256=sha(index),
                        elapsed_s=round(time.monotonic()-start,2),
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            (output/"cache.tmp").write_text(json.dumps(report, indent=2))
            (output/"cache.tmp").replace(output/"cache.json")
            print(i, count, len(errors), report["elapsed_s"],flush=True)
    if errors:
        raise RuntimeError("Index verification failed, inspect cache.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reserve-gib",default=30,type=int)
    args=parser.parse_args()
    stage(Path(os.environ["DATA_ROOT"]),Path(os.environ["CACHE_ROOT"]),
          Path(os.environ["RUN_ROOT"])/"audit",args.reserve_gib)
