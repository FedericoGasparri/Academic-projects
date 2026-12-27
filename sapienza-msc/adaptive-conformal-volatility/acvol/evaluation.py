"""Coverage, sharpness and forecast-comparison statistics."""
import numpy as np
from scipy import stats
from scipy.special import xlogy


def pinball(y, u, tau):
    """Quantile score of the bound u at level tau. Lower is better."""
    return (y - u) * (tau - (y < u))


def kupiec(err, alpha):
    """p-value of the unconditional coverage test (Kupiec, 1995)."""
    n, x = len(err), err.sum()
    p = x / n
    lr = 2 * (xlogy(x, p) + xlogy(n - x, 1 - p) - xlogy(x, alpha) - xlogy(n - x, 1 - alpha))
    return stats.chi2.sf(lr, 1)


def christoffersen(err):
    """First-order independence test: p-value and P(miss | miss) - P(miss | hit)."""
    a, b = err[:-1].astype(int), err[1:].astype(int)
    n = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)], float)
    p = n[:, 1] / n.sum(1)
    pi = n[:, 1].sum() / n.sum()
    ll = lambda p0, p1: (xlogy(n[0, 0], 1 - p0) + xlogy(n[0, 1], p0)
                         + xlogy(n[1, 0], 1 - p1) + xlogy(n[1, 1], p1))
    return stats.chi2.sf(2 * (ll(*p) - ll(pi, pi)), 1), p[1] - p[0]


def rolling_mean(x, w):
    c = np.r_[0.0, np.cumsum(x)]
    return (c[w:] - c[:-w]) / w


def hac(d, lags=20):
    """Mean of d, its Newey-West standard error, and the Diebold-Mariano p-value."""
    d = np.asarray(d, float)
    n, m = len(d), d.mean()
    e = d - m
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    se = np.sqrt(v / n)
    return m, se, 2 * stats.norm.sf(abs(m / se)) if se > 0 else np.nan
