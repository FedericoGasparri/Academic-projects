"""Validation tests.  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdcap import capital as cap                                                   # noqa: E402
from pdcap.calibration import (auc, corrected_ttest, delong, isotonic, jeffreys,    # noqa: E402
                               match_mean, shift_prior)
from pdcap.data import balance                                                     # noqa: E402
from pdcap.tuning import TREES, random_search_curve, staged_predictions, structures  # noqa: E402

rng = np.random.default_rng(1)


@pytest.fixture(scope="module")
def toy():
    x = rng.normal(size=(1500, 6)).astype(np.float32)
    p = norm.cdf(x[:, 0] - 0.7)
    return x, (rng.random(1500) < p).astype(int), p


def test_irb_formula_against_simulation():
    """K equals LGD times the 99.9% quantile of the default rate less its mean (one-factor model)."""
    z = rng.standard_normal(4_000_000)
    rate = norm.cdf((norm.ppf(0.05) - np.sqrt(0.04) * z) / np.sqrt(0.96))
    assert cap.unexpected_loss(0.05, lgd=1.0) == pytest.approx(np.quantile(rate, 0.999) - 0.05, abs=3e-4)


def test_other_retail_correlation_limits():
    assert cap.other_retail_correlation(np.array(0.0)) == pytest.approx(0.16)
    assert cap.other_retail_correlation(np.array(1.0)) == pytest.approx(0.03)


def test_capital_is_concave_and_peaks_where_stated():
    p = np.linspace(0.001, 0.999, 4000)
    k = cap.unexpected_loss(p)
    assert np.all(np.diff(k, 2) < 0)
    assert p[k.argmax()] == pytest.approx(cap.peak_pd(), abs=3e-4)


def test_information_lowers_capital():
    p = rng.beta(1, 4, 5000)
    e = np.ones_like(p)
    pooled = np.repeat(p.reshape(-1, 50).mean(1), 50)
    assert cap.portfolio(p, e)["UL"] < cap.portfolio(pooled, e)["UL"] < cap.portfolio(np.full(5000, p.mean()), e)["UL"]


def test_prior_shift_is_bayes_rule_and_reversible():
    p = rng.random(1000)
    q = shift_prior(p, 0.5, 0.2)
    f1, f0 = p / 0.5, (1 - p) / 0.5                      # likelihoods up to a common factor
    assert np.allclose(q, 0.2 * f1 / (0.2 * f1 + 0.8 * f0))
    assert np.allclose(shift_prior(q, 0.2, 0.5), p)


def test_match_mean_and_isotonic(toy):
    _, y, p = toy
    assert match_mean(p, 0.1).mean() == pytest.approx(0.1, abs=1e-8)
    assert isotonic(p, y, p).mean() == pytest.approx(y.mean(), abs=1e-3)


def test_auc_and_delong(toy):
    x, y, _ = toy
    s1, s2 = x[:, 0], x[:, 0] + 0.5 * x[:, 1]
    d = delong(y, s1, s2)
    assert auc(y, s1) == pytest.approx(roc_auc_score(y, s1))
    assert d["diff"] == pytest.approx(roc_auc_score(y, s2) - roc_auc_score(y, s1))
    boot = []
    for _ in range(600):
        i = rng.integers(0, len(y), len(y))
        boot.append(auc(y[i], s2[i]) - auc(y[i], s1[i]))
    assert d["se"] == pytest.approx(np.std(boot), rel=0.15)


def test_jeffreys_flags_underestimation(toy):
    _, y, p = toy
    assert min(g["p_under"] for g in jeffreys(p * 0.4, y)) < 0.001


def test_corrected_ttest_is_wider_than_naive():
    d = rng.normal(0.01, 0.01, 10)
    assert corrected_ttest(d, 700, 300)["se"] > d.std(ddof=1) / np.sqrt(10)


def test_balanced_sample():
    y = (rng.random(2000) < 0.2).astype(int)
    i = balance(y, 0)
    assert y[i].mean() == 0.5 and len(set(i)) == len(i) == 2 * y.sum()


def test_staged_forest_equals_separate_fits(toy):
    x, y, _ = toy
    p = dict(max_depth=6, max_features="sqrt", min_samples_split=5, min_samples_leaf=2, bootstrap=True)
    q = staged_predictions(p, x, y, x[:100])
    for n, v in zip(TREES[:2], q):
        f = RandomForestClassifier(n_estimators=n, random_state=42, **p).fit(x, y)
        assert np.allclose(f.predict_proba(x[:100])[:, 1], v)


def test_redundant_grid_points(toy):
    """With min_samples_leaf = 5, split thresholds of 2, 5 and 10 give the same forest."""
    x, y, _ = toy
    q = [RandomForestClassifier(20, min_samples_leaf=5, min_samples_split=s, random_state=0)
         .fit(x, y).predict_proba(x) for s in (2, 5, 10)]
    assert np.array_equal(q[0], q[1]) and np.array_equal(q[1], q[2])
    assert len(structures()) == 192


def test_random_search_hit_rate():
    """Chance that n draws reach the top 5% matches 1 - 0.95^n (slightly higher without replacement)."""
    s = np.arange(1000.0)
    b, _ = random_search_curve(s, s, 50, 4000)
    assert (b[:, 49] >= 950).mean() == pytest.approx(1 - 0.95 ** 50, abs=0.02)
