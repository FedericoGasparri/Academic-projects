"""Bounds for one series, one forecast and all methods, and their evaluation."""
import numpy as np

from . import conformal as cp
from . import evaluation as ev
from .volatility import quantile

WINDOW = 1000                    # estimation window of the volatility models
WARM, CAL = 500, 1250            # calibration window: first use, full length
START = np.datetime64("2006-04-01")  # every series is calibrated by then
HOLDOUT = np.datetime64("2024-01-01")
ETAS = cp.ETAS                   # 0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1
TARGETS = ("abs", "range", "tail")


def outcome(series, target):
    """Absolute return, range volatility, or loss."""
    return {"abs": np.abs(series.r), "range": series.rng, "tail": -series.r}[target]


def bounds(y, sigma, nu, model, alpha, score="ratio", target="abs", warm=WARM, cal=CAL):
    """Upper bounds for y, as {method: array}, NaN until available. Also returns extras."""
    T, out, extra = len(y), {}, {}
    ok = ~np.isnan(sigma)
    first = int(np.argmax(ok))
    assert ok[first:].all()
    y, sg, nu = y[first:], sigma[first:], nu[first:]
    a, b = (0.0 * sg, sg) if score == "ratio" else (sg, np.ones_like(sg))
    s = (y - a) / b
    if target != "range":        # a return model implies no law for the range
        p = 1 - alpha / 2 if target == "abs" else 1 - alpha
        out["parametric"] = sg * quantile(p, model, nu)
    Q, L = cp.aci(s, alpha, ETAS, warm, cal)
    for k, e in enumerate(ETAS):
        out["fixed" if e == 0 else f"aci_{e:g}"] = a + b * Q[:, k]
    out["momentum"] = a + b * cp.momentum(s, alpha, 0.05, warm=warm, window=cal)
    q, _ = cp.dtaci(s, alpha, warm=warm, window=cal)
    out["dtaci"] = a + b * q
    for e in (0.002, 0.005, 0.01, 0.02):
        out[f"pid_{e:g}"] = a + b * cp.pid(s, alpha, e, warm, cal)
    out["agaci"], W = cp.boa(y, (a[:, None] + b[:, None] * Q), 1 - alpha)
    out["agaci_pos"], _ = cp.boa(y, (a[:, None] + b[:, None] * Q[:, 1:]), 1 - alpha)
    if target == "abs":
        out = {m: np.maximum(u, 0) for m, u in out.items()}
    pad = lambda x: np.concatenate([np.full((first,) + x.shape[1:], np.nan), x])
    extra = {"levels": pad(L), "weights": pad(W), "scores": pad(s)}
    return {m: pad(u) for m, u in out.items()}, extra


def lagged_volatility(r, w=22):
    """Realised volatility over the previous w days, known at the start of the day."""
    v = np.full(len(r), np.nan)
    v[w:] = np.sqrt(ev.rolling_mean(r * r, w)[:-1])
    return v


def summary(y, u, r, alpha, keep, w=500):
    """Statistics of one bound over the days in `keep`."""
    lag = lagged_volatility(r)[keep]
    y, u = y[keep], u[keep]
    assert np.isfinite(u).all() and np.isfinite(lag).all(), "bound missing in the evaluation period"
    err = (y > u).astype(float)
    group = np.searchsorted(np.quantile(lag, [0.2, 0.4, 0.6, 0.8]), lag)
    local = 1 - ev.rolling_mean(err, w) if len(err) > w else np.array([np.nan])
    p_ind, dep = ev.christoffersen(err)
    return {"n": len(y), "coverage": 1 - err.mean(), "width": u.mean(),
            "pinball": ev.pinball(y, u, 1 - alpha).mean(), "p_uc": ev.kupiec(err, alpha),
            "p_ind": p_ind, "cluster": dep, "local_sd": local.std(),
            "local_min": local.min(), "local_max": local.max(),
            "quintiles": [1 - err[group == g].mean() for g in range(5)]}
