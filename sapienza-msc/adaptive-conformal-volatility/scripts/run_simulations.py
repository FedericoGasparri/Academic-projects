"""Simulation study: coverage and loss when the correct bound is known."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol.simulation import DESIGNS, one_path        # noqa: E402

PATHS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
KEYS = ("coverage", "local_sd", "conditional_rmse", "excess_loss")

if __name__ == "__main__":
    t0, rows = time.time(), {d: {} for d in DESIGNS}
    jobs = [(d, 1000 * i + j, 0.10) for i, d in enumerate(DESIGNS) for j in range(PATHS)]
    with Pool() as pool:
        for d, out in pool.imap_unordered(one_path, jobs, chunksize=5):
            for k, v in out.items():
                rows[d].setdefault(k, []).append(v)
    res = {d: {k: {**dict(zip(KEYS, np.mean(v, 0))),
                   "se": dict(zip(KEYS, np.std(v, 0, ddof=1) / np.sqrt(len(v))))}
               for k, v in x.items()} for d, x in rows.items()}
    res["paths"] = PATHS
    (ROOT / "results" / "simulation.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"{len(jobs)} paths in {time.time() - t0:.0f} seconds")
