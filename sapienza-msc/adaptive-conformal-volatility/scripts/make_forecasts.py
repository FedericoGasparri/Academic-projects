"""Rolling volatility forecasts for every series and model, refitted daily."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol.data import NAMES, load_prices                       # noqa: E402
from acvol.volatility import KINDS, rolling_forecast            # noqa: E402


def job(a):
    return a, rolling_forecast(load_prices()[a[0]].r, a[1])


if __name__ == "__main__":
    t0, out = time.time(), {}
    with Pool() as pool:
        for (ticker, model), (sigma, nu) in pool.imap_unordered(
                job, [(a, m) for a in NAMES for m in ("constant", *KINDS)]):
            out[f"{ticker}|{model}|sigma"], out[f"{ticker}|{model}|nu"] = sigma, nu
    np.savez_compressed(ROOT / "data" / "forecasts.npz", **out)
    print(f"{len(out) // 2} forecasts in {time.time() - t0:.0f} seconds")
