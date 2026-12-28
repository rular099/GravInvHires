import os, time, resource
from pathlib import Path
import numpy as np
from gravity_bayes.data.audit import read_index, write
from gravity_bayes.data.background import permitted_arrays, prepare_background

if __name__ == "__main__":
    assert np.__version__ == "2.4.6"
    start = time.monotonic()
    root = Path(os.environ["CACHE_ROOT"])
    counter = 0
    for r in read_index(root):
        if int(r["scenario"]) != 1:
            continue
        with np.load(root / r["metadata"], allow_pickle=False) as m:
            a = permitted_arrays(m, "C3-code")
        prepare_background(a, root / "M246" / f"{r['id']}.npz")
        counter += 1
        if counter % 100 == 0:
            print(counter, flush=True)
    assert counter == 833
    write(
        Path(os.environ["RUN_ROOT"]) / "audit_s1" / "M246.json",
        dict(
            count=counter,
            elapsed=time.monotonic() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
