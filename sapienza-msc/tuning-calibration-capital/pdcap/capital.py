"""Internal-ratings-based risk weights for retail exposures (Basel CRE31, CRR Article 154)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

CONFIDENCE = 0.999
R_QRRE = 0.04          # qualifying revolving retail exposures
PD_FLOOR = 0.001       # revolvers
LGD = 0.50             # input floor for qualifying revolving exposures


def other_retail_correlation(pd_):
    w = (1 - np.exp(-35 * np.asarray(pd_, float))) / (1 - np.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)


def conditional_pd(pd_, r=R_QRRE, q=CONFIDENCE):
    """Default probability conditional on the q-quantile of the systematic factor."""
    p = np.clip(np.asarray(pd_, float), PD_FLOOR, 1 - 1e-12)
    return norm.cdf((norm.ppf(p) + np.sqrt(r) * norm.ppf(q)) / np.sqrt(1 - r))


def unexpected_loss(pd_, r=R_QRRE, lgd=LGD):
    """Capital requirement K per unit of exposure."""
    p = np.clip(np.asarray(pd_, float), PD_FLOOR, 1 - 1e-12)
    return lgd * (conditional_pd(p, r) - p)


def peak_pd(r=R_QRRE):
    """PD at which K is largest, for constant correlation."""
    # Stationarity: phi(a + b g) b = phi(g), with g the normal quantile of PD.
    b = 1 / np.sqrt(1 - r)
    a = np.sqrt(r / (1 - r)) * norm.ppf(CONFIDENCE)
    # (b^2 - 1) g^2 + 2ab g + a^2 - 2 ln b = 0
    A, B, C = b * b - 1, 2 * a * b, a * a - 2 * np.log(b)
    g = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)
    return float(norm.cdf(g))


def portfolio(pd_, ead, weight=None, r=R_QRRE, lgd=LGD) -> dict:
    """Expected loss, unexpected loss and their sum, as a share of total exposure."""
    p = np.clip(np.asarray(pd_, float), PD_FLOOR, 1 - 1e-12)
    w = ead if weight is None else ead * weight
    w = w / w.sum()
    corr = r(p) if callable(r) else r
    el, ul = float(lgd * (w @ p)), float(w @ unexpected_loss(p, corr, lgd))
    return {"EL": el, "UL": ul, "total": el + ul, "RW": 12.5 * ul}
