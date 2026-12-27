"""Closed forms for ACI when scores are i.i.d. and their quantiles are known.

The level then follows a_{t+1} = a_t + eta (alpha - err_t) with P(err_t = 1 | a_t) = a_t,
as long as a_t stays in [0, 1]. Its mean is alpha and its lag-k correlation is (1-eta)^k.
"""
import numpy as np


def level_sd(eta, alpha):
    """Stationary standard deviation of a_t, equal to that of conditional coverage."""
    return np.sqrt(eta * alpha * (1 - alpha) / 2)


def local_coverage_sd(eta, alpha, window):
    """Standard deviation of coverage over `window` days. eta = 0 gives the binomial value."""
    eta = np.asarray(eta, float)
    iid = np.sqrt(alpha * (1 - alpha) / window)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = level_sd(eta, alpha) * np.sqrt(2 * (1 - (1 - eta) ** window)) / (eta * window)
    return np.where(eta > 0, x, iid)
