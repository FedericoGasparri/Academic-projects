"""Simulated returns for which the correct bound is known on every day."""
import numpy as np
from numba import njit
from scipy import stats

from . import conformal as cp
from . import evaluation as ev
from .experiment import CAL, WARM, WINDOW
from .volatility import rolling_forecast

OMEGA, ALPHA, GAMMA, BETA, NU = 0.03, 0.03, 0.10, 0.90, 6.0
EVAL, BLOCK = 3000, 500
DESIGNS = ("stable", "level", "tails")


@njit(cache=True)
def _garch(z):
    n, h = len(z), OMEGA / (1 - ALPHA - GAMMA / 2 - BETA)
    r, s = np.empty(n), np.empty(n)
    for t in range(n):
        s[t] = np.sqrt(h)
        r[t] = s[t] * z[t]
        h = OMEGA + (ALPHA + (GAMMA if r[t] < 0 else 0.0)) * r[t] ** 2 + BETA * h
    return r, s


def draw(design, rng, n):
    """Returns, true volatility, and true degrees of freedom.

    stable: a GJR-GARCH with Student-t errors throughout.
    level:  volatility doubles in every other block of 500 days.
    tails:  errors alternate between 30 and 2.5 degrees of freedom, same variance.
    """
    odd = (np.arange(n) // BLOCK) % 2
    nu = np.where(odd, 2.5, 30.0) if design == "tails" else np.full(n, NU)
    z = rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
    if design == "tails":                       # the variance path is not fed by the shocks
        _, s = _garch(rng.standard_t(NU, n) * np.sqrt((NU - 2) / NU))
        return s * z, s, nu
    r, s = _garch(z)
    c = np.where(odd, 2.0, 1.0) if design == "level" else np.ones(n)
    return c * r, c * s, nu


def one_path(args):
    """Statistics of every forecast and method on one simulated path."""
    design, seed, alpha = args
    n = 500 + WINDOW + CAL + EVAL
    r, true, nu = (x[500:] for x in draw(design, np.random.default_rng(seed), n))
    y, scale = np.abs(r), np.sqrt(nu / (nu - 2))
    best = true * stats.t.ppf(1 - alpha / 2, nu) / scale
    keep = slice(WINDOW + CAL, None)
    base = ev.pinball(y, best, 1 - alpha)[keep].mean()
    out = {}

    def record(name, u):
        cover = 2 * stats.t.cdf(u[keep] / true[keep] * scale[keep], nu[keep]) - 1
        miss = (y[keep] > u[keep]).astype(float)
        out[name] = [1 - miss.mean(), ev.rolling_mean(miss, 500).std(),
                     np.sqrt(np.mean((cover - (1 - alpha)) ** 2)),
                     ev.pinball(y, u, 1 - alpha)[keep].mean() / base - 1]

    record("truth", best)
    forecasts = {"true": np.r_[np.full(WINDOW, np.nan), true[WINDOW:]],
                 "gjr_t": rolling_forecast(r, "gjr_t", WINDOW, 10)[0],
                 "constant": rolling_forecast(r, "constant", WINDOW)[0]}
    for f, sg in forecasts.items():
        sg, yy = sg[WINDOW:], y[WINDOW:]
        s = yy / sg
        Q = cp.aci(s, alpha, cp.ETAS, WARM, CAL)[0]
        pad = lambda q: np.r_[np.full(WINDOW, np.nan), sg * q]
        for k, e in enumerate(cp.ETAS):
            record(f"{f}|" + ("fixed" if e == 0 else f"aci_{e:g}"), pad(Q[:, k]))
        record(f"{f}|dtaci", pad(cp.dtaci(s, alpha, warm=WARM, window=CAL)[0]))
        record(f"{f}|agaci", np.r_[np.full(WINDOW, np.nan), cp.boa(yy, sg[:, None] * Q, 1 - alpha)[0]])
    return design, out
