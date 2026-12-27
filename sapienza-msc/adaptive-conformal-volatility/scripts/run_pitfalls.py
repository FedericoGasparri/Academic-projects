"""Effect of four implementation choices, one at a time, on a two-sided variance interval.

The interval is sigma^2 (1 -/+ q) with score |r^2 / sigma^2 - 1|, calibrated on 1250 scores.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol import conformal as cp                    # noqa: E402
from acvol.data import NAMES, load_prices            # noqa: E402

A, CAL, EARLY = 0.10, 1250, 1000
ETAS = np.array([0.0, 0.01, 0.05, 0.1, 0.15, 0.2])


def run(s, halved=False, leak=False):
    """Thresholds by step size. `halved` reads the alpha/2 quantile, `leak` adds today's score."""
    q = np.full((len(s), len(ETAS)), np.nan)
    level = np.full(len(ETAS), A)
    for t in range(CAL, len(s)):
        w = np.sort(s[t - CAL + 1:t + 1] if leak else s[t - CAL:t])
        for k, e in enumerate(ETAS):
            c = level[k] / 2 if halved else level[k]
            i = int(np.ceil((CAL + 1) * (1 - c) - 1e-9))
            q[t, k] = w[min(max(i, 1), CAL) - 1]
            level[k] += e * (A - (s[t] > q[t, k]))
    return q


def stats(v, h, q, taus=(A / 2, 1 - A / 2)):
    lo, hi = h[:, None] * (1 - q), h[:, None] * (1 + q)
    y, lo, hi = v[CAL:], lo[CAL:], hi[CAL:]
    lo_a, hi_a = cp.boa(y, lo[:, 1:], taus[0])[0], cp.boa(y, hi[:, 1:], taus[1])[0]
    out = {}
    for name, a, b in (("fixed", lo[:, 0], hi[:, 0]), ("aci", lo[:, 2], hi[:, 2]), ("agaci", lo_a, hi_a)):
        c = (y >= a) & (y <= b)
        out[name] = [c.mean(), c[:EARLY].mean(), np.sqrt(np.maximum(b, 0)).mean(), (a <= 0).mean()]
    return out


if __name__ == "__main__":
    data, F = load_prices(), np.load(ROOT / "data" / "forecasts.npz")
    rows = {}
    for t in NAMES:
        v, sg = data[t].r ** 2, F[f"{t}|gjr_t|sigma"]
        ok = ~np.isnan(sg)
        v1, h1 = v[ok], sg[ok] ** 2
        s = np.abs(v1 / h1 - 1)
        zero = np.r_[np.zeros(1000), s]                    # empty scores left at zero
        v0, h0 = np.r_[np.zeros(1000), v1], np.r_[np.ones(1000), h1]
        for name, x in {
                "correct": stats(v1, h1, run(s)),
                "zeros": stats(v0, h0, run(zero)),
                "halved": stats(v1, h1, run(s, halved=True)),
                "leak": stats(v1, h1, run(s, leak=True)),
                "levels": stats(v1, h1, run(s), (0.10, 0.90))}.items():
            for m, z in x.items():
                rows.setdefault(f"{name}|{m}", []).append(z)
    res = {k: dict(zip(("coverage", "early", "width", "lower_nonpositive"), np.mean(v, 0)))
           for k, v in rows.items()}
    (ROOT / "results" / "pitfalls.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        print(k, {a: round(b, 4) for a, b in v.items()})
