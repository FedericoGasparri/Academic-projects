"""Checks against independent implementations, closed forms and the no-look-ahead rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acvol import conformal as cp, evaluation as ev, theory, volatility as vol   # noqa: E402
from acvol.experiment import bounds                                             # noqa: E402
from acvol.simulation import draw                                               # noqa: E402

RNG = np.random.default_rng(7)
R = draw("stable", np.random.default_rng(3), 3000)[0]


def naive(s, alpha, eta, warm, window):
    """Direct translation of ACI, one step size."""
    q, a = np.full(len(s), np.nan), alpha
    for t in range(warm, len(s)):
        w = np.sort(s[max(0, t - window):t])
        k = int(np.ceil((len(w) + 1) * (1 - a) - 1e-9))
        q[t] = w[min(max(k, 1), len(w)) - 1]
        a += eta * (alpha - (s[t] > q[t]))
    return q


@pytest.mark.parametrize("model,kw", [("garch_n", dict(dist="normal")), ("garch_t", dict(dist="t")),
                                      ("gjr_t", dict(o=1, dist="t"))])
def test_likelihood_matches_arch(model, kw):
    arch = pytest.importorskip("arch")
    for i in (1000, 1700, 2600):
        w = R[i - 1000:i]
        res = arch.arch_model(w, mean="Zero", rescale=False, **kw).fit(
            disp="off", backcast=np.mean(w * w))
        assert vol.fit(w, model)[5] <= -res.loglikelihood + 0.1


def test_forecast_uses_only_the_past():
    a = vol.rolling_forecast(R[:1100], "gjr_t")[0]
    changed = R[:1100].copy()
    changed[1050:] *= 5
    b = vol.rolling_forecast(changed, "gjr_t")[0]
    assert np.allclose(a[1000:1051], b[1000:1051]) and not np.isclose(a[1051], b[1051])


@pytest.mark.parametrize("eta", [0.0, 0.01, 0.1])
def test_aci_matches_direct_version(eta):
    s = RNG.standard_t(4, 2000)
    assert np.allclose(cp.aci(s, 0.1, eta, 200, 500)[0][:, 0], naive(s, 0.1, eta, 200, 500),
                       equal_nan=True)


def test_bounds_use_only_the_past():
    y = np.abs(R)
    sg, nu = vol.rolling_forecast(R, "constant")
    a = bounds(y, sg, nu, "constant", 0.1)[0]
    z = y.copy()
    z[2500:] = 50.0
    b = bounds(z, sg, nu, "constant", 0.1)[0]
    for m in a:
        assert np.allclose(a[m][:2501], b[m][:2501], equal_nan=True), m


def test_telescoping_identity():
    """Average error minus alpha equals the change in the level over (eta * window)."""
    s, eta, w = RNG.standard_cauchy(3000), 0.05, 500
    q, lev = cp.aci(s, 0.1, eta, 200, 500)
    err = (s > q[:, 0]).astype(float)
    for t in (200, 900, 2000):
        assert err[t:t + w].mean() - 0.1 == pytest.approx((lev[t, 0] - lev[t + w, 0]) / (eta * w))


@pytest.mark.parametrize("eta", [0.005, 0.02, 0.05])
def test_closed_forms(eta):
    """Level and local coverage of ACI with known uniform scores."""
    n = 400_000
    u, a, lev, err = RNG.random(n), 0.1, np.empty(n), np.empty(n)
    for t in range(n):
        lev[t], err[t] = a, u[t] > 1 - a
        a += eta * (0.1 - err[t])
    assert lev.std() == pytest.approx(theory.level_sd(eta, 0.1), rel=0.06)
    assert ev.rolling_mean(err, 500).std() == pytest.approx(
        theory.local_coverage_sd(eta, 0.1, 500), rel=0.06)


def test_aggregation():
    y = np.abs(RNG.standard_normal(4000))
    good, bad = np.full(4000, 1.645), np.full(4000, 4.0)
    out, w = cp.boa(y, np.c_[good, bad], 0.9)
    assert w[-1, 0] > 0.95 and np.allclose(w.sum(1), 1)
    assert out[0] == pytest.approx((1.645 + 4) / 2)


def test_statistics():
    err = np.zeros(1000)
    err[::10] = 1
    assert ev.kupiec(err, 0.1) == pytest.approx(1)
    assert ev.christoffersen(err)[1] < 0
    y = RNG.standard_normal(200_000)
    grid = [ev.pinball(y, np.full(len(y), q), 0.9).mean() for q in (1.1, 1.2816, 1.5)]
    assert np.argmin(grid) == 1
    x = RNG.standard_normal(5000)
    assert ev.hac(x, 20)[1] == pytest.approx(1 / np.sqrt(5000), rel=0.2)


def test_student_quantile():
    assert vol.quantile(0.95, "gjr_t", np.array([1e6]))[0] == pytest.approx(1.6449, abs=1e-3)
    z = RNG.standard_t(5, 400_000) * np.sqrt(3 / 5)
    assert np.quantile(z, 0.95) == pytest.approx(vol.quantile(0.95, "gjr_t", np.array([5.0]))[0], rel=0.01)
