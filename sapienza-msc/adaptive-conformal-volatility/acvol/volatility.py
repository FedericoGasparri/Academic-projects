"""One-day-ahead volatility forecasts from rolling maximum-likelihood fits.

Zero-mean GARCH(1,1) with normal or Student-t errors, and GJR-GARCH(1,1) with
Student-t errors. The forecast for day t uses returns up to day t-1 only.
"""
import math

import numpy as np
from numba import njit
from scipy import stats

NORMAL, STUDENT, GJR = 0, 1, 2
KINDS = {"garch_n": NORMAL, "garch_t": STUDENT, "gjr_t": GJR}
START = np.array([0.03, 0.05, 0.05, 0.90, 7.0])   # omega/variance, alpha, gamma, beta, nu
FREE = {NORMAL: (0, 1, 3), STUDENT: (0, 1, 3, 4), GJR: (0, 1, 2, 3, 4)}


@njit(cache=True)
def _nll(p, r, kind, v0):
    """Negative log-likelihood; infeasible parameters return a large value."""
    w, a, g, b, nu = p[0] * v0, p[1], p[2], p[3], p[4]
    if w <= 0 or a < 0 or a + g < 0 or b < 0 or a + b + 0.5 * g >= 0.9999:
        return 1e12
    if kind != 0 and (nu <= 2.05 or nu > 200):
        return 1e12
    h, out = v0, 0.0
    if kind == 0:
        for x in r:
            out += math.log(h) + x * x / h
            h = w + (a + (g if x < 0 else 0.0)) * x * x + b * h
        return 0.5 * (out + len(r) * math.log(2 * math.pi))
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    for x in r:
        out += 0.5 * math.log(h) + 0.5 * (nu + 1) * math.log1p(x * x / (h * (nu - 2)))
        h = w + (a + (g if x < 0 else 0.0)) * x * x + b * h
    return out - len(r) * c


@njit(cache=True)
def _simplex(x0, free, r, kind, v0, step, tol, maxit):
    """Nelder-Mead over the free parameters."""
    n = len(free)
    X = np.empty((n + 1, 5))
    F = np.empty(n + 1)
    for i in range(n + 1):
        X[i] = x0
        if i:
            j = free[i - 1]
            X[i, j] += -step * 0.05 if j == 3 else step * max(abs(x0[j]) * 0.3, 0.01)
        F[i] = _nll(X[i], r, kind, v0)
    for _ in range(maxit):
        o = np.argsort(F)
        X, F = X[o], F[o]
        if F[n] - F[0] < tol:
            break
        c = X[0] * 0.0
        for i in range(n):
            c += X[i] / n
        xr = 2 * c - X[n]
        fr = _nll(xr, r, kind, v0)
        if fr < F[0]:
            xe = 3 * c - 2 * X[n]
            fe = _nll(xe, r, kind, v0)
            if fe < fr:
                X[n], F[n] = xe, fe
            else:
                X[n], F[n] = xr, fr
        elif fr < F[n - 1]:
            X[n], F[n] = xr, fr
        else:
            xc = 0.5 * (c + (xr if fr < F[n] else X[n]))
            fc = _nll(xc, r, kind, v0)
            if fc < min(fr, F[n]):
                X[n], F[n] = xc, fc
            else:
                for i in range(1, n + 1):
                    X[i] = 0.5 * (X[0] + X[i])
                    F[i] = _nll(X[i], r, kind, v0)
    i = np.argmin(F)
    return X[i], F[i]


@njit(cache=True)
def _fit(r, kind, free, prev, start, thorough):
    v0 = np.mean(r * r)
    x, f = _simplex(prev, free, r, kind, v0, 0.5, 1e-5, 600)
    if thorough:                                   # fresh start against local optima
        y, fy = _simplex(start, free, r, kind, v0, 1.0, 1e-5, 800)
        if fy < f:
            x, f = y, fy
        x, f = _simplex(x, free, r, kind, v0, 0.3, 1e-7, 600)
    return x, f, v0


@njit(cache=True)
def _next_variance(x, r, v0):
    h = v0
    for y in r:
        h = x[0] * v0 + (x[1] + (x[2] if y < 0 else 0.0)) * y * y + x[3] * h
    return h


@njit(cache=True)
def _roll(r, kind, free, start, window, every):
    n = len(r)
    sigma, nu = np.full(n, np.nan), np.full(n, np.nan)
    x, v0 = start.copy(), 1.0
    for t in range(window, n):
        w = r[t - window:t]
        k = t - window
        if k % every == 0:
            x, _, v0 = _fit(w, kind, free, x, start, (k // every) % 20 == 0)
        sigma[t] = math.sqrt(_next_variance(x, w, v0))
        nu[t] = x[4]
    return sigma, nu


def fit(r, model):
    """Fit one window. Returns omega, alpha, gamma, beta, nu, nll."""
    kind, free, s = _setup(model)
    x, f, v0 = _fit(np.asarray(r, float), kind, free, s, s, True)
    return np.r_[x[0] * v0, x[1:], f]


def _setup(model):
    kind = KINDS[model]
    s = START.copy()
    if kind != GJR:
        s[1], s[2] = 0.08, 0.0
    return kind, np.array(FREE[kind]), s


def rolling_forecast(r, model, window=1000, every=1):
    """Volatility forecast and degrees of freedom for each day (NaN before `window`)."""
    r = np.asarray(r, float)
    if model == "constant":
        c = np.r_[0.0, np.cumsum(r * r)]
        sigma = np.full(len(r), np.nan)
        sigma[window:] = np.sqrt((c[window:-1] - c[:-window - 1]) / window)
        return sigma, np.full(len(r), np.nan)
    kind, free, s = _setup(model)
    return _roll(r, kind, free, s, window, every)


def quantile(p, model, nu):
    """Quantile of the standardised error distribution."""
    if model in ("constant", "garch_n"):
        return np.full(np.shape(nu), stats.norm.ppf(p))
    return stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)
