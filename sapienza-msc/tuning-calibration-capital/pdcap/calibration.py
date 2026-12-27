"""Probability calibration and validation statistics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import beta, norm, rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def shift_prior(p, prior_from: float, prior_to: float):
    """Bayes correction when class proportions change and class-conditional laws do not."""
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    a = prior_to / prior_from
    b = (1 - prior_to) / (1 - prior_from)
    return a * p / (a * p + b * (1 - p))


def match_mean(p, target: float):
    """Shift the log-odds by a constant so that the average PD equals the target."""
    z = logit(np.clip(p, EPS, 1 - EPS))
    c = brentq(lambda s: expit(z + s).mean() - target, -15, 15)
    return expit(z + c)


def isotonic(p_oof, y, p_new):
    m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p_oof, y)
    return m.predict(p_new)


def calibration_line(p, y) -> tuple[float, float]:
    """Intercept and slope of a logistic regression of outcomes on predicted log-odds."""
    z = logit(np.clip(p, EPS, 1 - EPS)).reshape(-1, 1)
    m = LogisticRegression(C=np.inf).fit(z, y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def grades(p, k: int) -> np.ndarray:
    """Rating grades with equal numbers of clients, from the lowest PD to the highest."""
    return np.minimum((rankdata(p, method="ordinal") - 1) * k // len(p), k - 1).astype(int)


def ece(p, y, k: int = 20) -> float:
    g = grades(p, k)
    return float(sum((g == j).mean() * abs(p[g == j].mean() - y[g == j].mean()) for j in range(k)))


def jeffreys(p, y, k: int = 8) -> list[dict]:
    """Jeffreys test by grade; H0: the PD is not underestimated (supervisory convention)."""
    g, out = grades(p, k), []
    for j in range(k):
        m = g == j
        n, d, q = int(m.sum()), int(y[m].sum()), float(p[m].mean())
        out.append({"n": n, "pd": q, "dr": d / n,
                    "p_under": float(beta.cdf(q, d + 0.5, n - d + 0.5))})
    return out


def auc(y, s) -> float:
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def delong(y, s1, s2) -> dict:
    """DeLong test for the difference between two correlated AUCs."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    v10, v01, a = [], [], []
    for s in (s1, s2):
        r, rp, rn = rankdata(s), rankdata(s[pos]), rankdata(s[neg])
        v10.append((r[pos] - rp) / n)
        v01.append(1 - (r[neg] - rn) / m)
        a.append(v10[-1].mean())
    var = np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n
    se = float(np.sqrt(var[0, 0] + var[1, 1] - 2 * var[0, 1]))
    d = a[1] - a[0]
    return {"auc1": a[0], "auc2": a[1], "diff": d, "se": se, "p": float(2 * norm.sf(abs(d) / se))}


def corrected_ttest(diff, n_train: int, n_test: int) -> dict:
    """Nadeau-Bengio standard error for repeated random splits."""
    from scipy.stats import t
    d = np.asarray(diff, float)
    j = len(d)
    se = float(np.sqrt(d.var(ddof=1) * (1 / j + n_test / n_train)))
    q = float(t.ppf(0.975, j - 1))
    p = float(2 * t.sf(abs(d.mean()) / se, j - 1)) if se > 0 else 1.0
    return {"mean": float(d.mean()), "se": se, "lo": d.mean() - q * se, "hi": d.mean() + q * se, "p": p}
