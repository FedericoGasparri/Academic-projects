"""Online conformal calibration of an upper bound.

Every method receives conformity scores s_t and returns q_t, the score threshold
for day t, computed from scores up to day t-1. The bound is a_t + b_t * q_t.

The calibration set is the last `window` scores, or all of them until `window`
are available. The first threshold is issued after `warm` scores.
"""
import math

import numpy as np
from numba import njit

ETAS = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
ACI, MOMENTUM = 0, 1


@njit(cache=True)
def _insert(a, n, x):
    i = np.searchsorted(a[:n], x)
    for j in range(n, i, -1):
        a[j] = a[j - 1]
    a[i] = x
    return n + 1


@njit(cache=True)
def _remove(a, n, x):
    i = np.searchsorted(a[:n], x)
    for j in range(i, n - 1):
        a[j] = a[j + 1]
    return n - 1


@njit(cache=True)
def _threshold(a, n, level):
    """Order statistic ceil((n+1)(1-level)), capped at the largest score."""
    k = math.ceil((n + 1) * (1 - level) - 1e-9)
    if k > n:
        return a[n - 1]
    return a[max(k, 1) - 1]


@njit(cache=True)
def _adaptive(s, alpha, etas, warm, window, rule, lam):
    """ACI (Gibbs and Candes, 2021) for each step size, on common scores."""
    T, K = len(s), len(etas)
    q, lev = np.full((T, K), np.nan), np.full((T, K), np.nan)
    a = np.empty(window + 1)
    n = 0
    level = np.full(K, alpha)
    num, den = np.zeros(K), 0.0
    for t in range(T):
        if n >= warm:
            den = 1 + lam * den
            for k in range(K):
                lev[t, k] = level[k]
                q[t, k] = _threshold(a, n, level[k])
                err = 1.0 if s[t] > q[t, k] else 0.0
                num[k] = err + lam * num[k]
                level[k] += etas[k] * (alpha - (err if rule == 0 else num[k] / den))
        n = _insert(a, n, s[t])
        if n > window:
            n = _remove(a, n, s[t - window])
    return q, lev


@njit(cache=True)
def _dtaci(s, alpha, etas, warm, window, horizon):
    """DtACI (Gibbs and Candes, 2024): levels averaged with weights that can be re-learned."""
    T, K = len(s), len(etas)
    q, lev = np.full(T, np.nan), np.full(T, np.nan)
    a = np.empty(window + 1)
    n = 0
    level, w = np.full(K, alpha), np.full(K, 1.0 / K)
    mix = 1 / (2 * horizon)
    rate = math.sqrt(3 / horizon) * math.sqrt(
        (math.log(K * horizon) + 2) / ((1 - alpha) ** 2 * alpha ** 3 + alpha ** 2 * (1 - alpha) ** 3))
    for t in range(T):
        if n >= warm:
            lev[t] = np.sum(w * level)
            q[t] = _threshold(a, n, lev[t])
            beta = 1 - np.searchsorted(a[:n], s[t]) / (n + 1)
            if s[t] > a[n - 1]:
                beta = 0.0
            for k in range(K):
                loss = alpha * (beta - level[k]) - min(0.0, beta - level[k])
                w[k] *= math.exp(-rate * loss)
                err = 1.0 if s[t] > _threshold(a, n, level[k]) else 0.0
                level[k] += etas[k] * (alpha - err)
            w /= np.sum(w)
            w = (1 - mix) * w + mix / K
        n = _insert(a, n, s[t])
        if n > window:
            n = _remove(a, n, s[t - window])
    return q, lev


@njit(cache=True)
def _pid(s, alpha, rate, warm, window):
    """Quantile tracking with an integral term (Angelopoulos, Candes and Tibshirani, 2023)."""
    T = len(s)
    q = np.full(T, np.nan)
    a = np.empty(window + 1)
    n = 0
    track, total, gain, m = 0.0, 0.0, 0.0, 0
    for t in range(T):
        if n >= warm:
            if m == 0:
                track = _threshold(a, n, alpha)
                gain = abs(track)
            m += 1
            arg = total * math.log(m + 1) / (m + 1)
            q[t] = track + gain * math.tan(min(max(arg, -1.5), 1.5))
            err = 1.0 if s[t] > q[t] else 0.0
            track += rate * (a[n - 1] - a[0]) * (err - alpha)
            total += err - alpha
        n = _insert(a, n, s[t])
        if n > window:
            n = _remove(a, n, s[t - window])
    return q


@njit(cache=True)
def boa(y, experts, tau):
    """Bernstein online aggregation of upper bounds under the linearised pinball loss.

    Weights for day t use losses up to day t-1.
    """
    T, K = experts.shape
    out, W = np.full(T, np.nan), np.full((T, K), np.nan)
    reg, V, B = np.zeros(K), np.zeros(K), np.zeros(K)
    w = np.full(K, 1.0 / K)
    for t in range(T):
        if np.isnan(experts[t, 0]):
            continue
        W[t] = w
        out[t] = np.sum(w * experts[t])
        slope = (1.0 if y[t] <= out[t] else 0.0) - tau
        for k in range(K):
            z = slope * (out[t] - experts[t, k])
            B[k] = max(B[k], abs(z))
            V[k] += z * z
            if V[k] > 0:
                e = min(1 / B[k], math.sqrt(math.log(K) / V[k]))
                reg[k] += 0.5 * (z - e * z * z + (B[k] if e * z > 0.5 else 0.0))
        lw = np.zeros(K)
        for k in range(K):
            e = min(1 / B[k], math.sqrt(math.log(K) / V[k])) if V[k] > 0 else 1.0
            lw[k] = math.log(e) + e * reg[k]
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
    return out, W


def fixed(s, alpha, warm=500, window=1250):
    return _adaptive(s, alpha, np.zeros(1), warm, window, ACI, 0.0)[0][:, 0]


def aci(s, alpha, etas, warm=500, window=1250):
    """Thresholds and levels, one column per step size."""
    return _adaptive(s, alpha, np.atleast_1d(np.asarray(etas, float)), warm, window, ACI, 0.0)


def momentum(s, alpha, eta, lam=0.95, warm=500, window=1250):
    return _adaptive(s, alpha, np.array([float(eta)]), warm, window, MOMENTUM, lam)[0][:, 0]


def dtaci(s, alpha, etas=ETAS[1:], warm=500, window=1250, horizon=500):
    return _dtaci(s, alpha, np.asarray(etas, float), warm, window, horizon)


def pid(s, alpha, rate=0.01, warm=500, window=1250):
    return _pid(s, alpha, rate, warm, window)
