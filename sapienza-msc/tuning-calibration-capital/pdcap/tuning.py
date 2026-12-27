"""Exhaustive table of cross-validated scores and simulation of search strategies on it."""
from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.ensemble import RandomForestClassifier

SPACE = {
    "n_estimators": [100, 300, 500],
    "max_depth": [10, 15, 20, None],
    "max_features": ["sqrt", "log2"],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5],
    "bootstrap": [True, False],
}
NAMES = list(SPACE)
TREES = SPACE["n_estimators"]


def structures() -> list[dict]:
    """The 192 combinations of every hyperparameter except the number of trees."""
    keys = NAMES[1:]
    return [dict(zip(keys, v)) for v in product(*(SPACE[k] for k in keys))]


def staged_predictions(params: dict, x, y, x_new, seed: int = 42, jobs: int = 2) -> np.ndarray:
    """Predictions of the nested forests with 100, 300 and 500 trees.

    scikit-learn draws tree seeds in sequence, so a smaller forest is exactly the first
    part of a larger one. One fit therefore scores three grid points.
    """
    f = RandomForestClassifier(n_estimators=TREES[-1], random_state=seed, n_jobs=jobs, **params)
    f.fit(x, y)
    out, total = [], np.zeros(len(x_new))
    for i, tree in enumerate(f.estimators_, 1):
        total += tree.predict_proba(x_new, check_input=False)[:, 1]
        if i in TREES:
            out.append(total / i)
    return np.array(out)


def random_search_curve(cv, test, budget: int, reps: int, seed: int = 0):
    """Best cross-validated score so far, and test score of that configuration."""
    rng = np.random.default_rng(seed)
    n = len(cv)
    best_cv, best_test = np.empty((reps, budget)), np.empty((reps, budget))
    for r in range(reps):
        idx = rng.choice(n, budget, replace=False)
        lead = np.maximum.accumulate(cv[idx])
        arg = np.maximum.accumulate(np.where(cv[idx] >= lead, np.arange(budget), 0))
        best_cv[r], best_test[r] = lead, test[idx[arg]]
    return best_cv, best_test


def tpe_curve(cv, test, budget: int, reps: int, seed: int = 0):
    """Same quantities for the Tree-structured Parzen Estimator (Optuna)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    shape = [len(SPACE[k]) for k in NAMES]
    best_cv, best_test = np.empty((reps, budget)), np.empty((reps, budget))
    for r in range(reps):
        seen = []

        def objective(t):
            i = np.ravel_multi_index([t.suggest_int(k, 0, m - 1) for k, m in zip(NAMES, shape)], shape)
            seen.append(i)
            return cv[i]

        s = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + r))
        s.optimize(objective, n_trials=budget)
        idx = np.array(seen)
        lead = np.maximum.accumulate(cv[idx])
        arg = np.maximum.accumulate(np.where(cv[idx] >= lead, np.arange(budget), 0))
        best_cv[r], best_test[r] = lead, test[idx[arg]]
    return best_cv, best_test
