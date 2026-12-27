"""Experiment 2. Ten random 70/30 splits, with tuning repeated inside each one (about 45 minutes).

Every model is trained on the development sample only. Output: test predictions for each split in
results/arrays/split_XX.npz.
"""
import argparse

import numpy as np
from common import ARR
from scipy.stats import randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdcap.calibration import isotonic, shift_prior
from pdcap.data import balance, clean, encode, load_raw

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--splits", type=int, default=10)
a = ap.parse_args()

df, _ = clean(load_raw())
x, y = encode(df).to_numpy(), df.default.to_numpy()
DIST = {"max_depth": [10, 15, 20, None], "max_features": ["sqrt", "log2"],
        "min_samples_split": randint(2, 21), "min_samples_leaf": randint(1, 11),
        "bootstrap": [True, False]}


def forest(seed, **kw):
    return RandomForestClassifier(random_state=seed, n_jobs=a.jobs, **kw)


for s in range(a.splits):
    f = ARR / f"split_{s:02d}.npz"
    if f.exists():
        continue
    dev, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=100 + s)
    bal, pi = dev[balance(y[dev], s)], y[dev].mean()
    search = RandomizedSearchCV(forest(s, n_estimators=200), DIST, n_iter=15, scoring="roc_auc",
                                cv=StratifiedKFold(3, shuffle=True, random_state=s), random_state=s,
                                refit=False).fit(x[bal], y[bal])
    tuned = dict(search.best_params_, n_estimators=500)
    models = {"rf_default": forest(s), "rf_tuned": forest(s, **tuned),
              "logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "gbm": HistGradientBoostingClassifier(learning_rate=0.04, max_iter=400, max_leaf_nodes=15,
                                                    min_samples_leaf=40, l2_regularization=1.0,
                                                    early_stopping=True, random_state=s)}
    out = {"test": test, "pi": pi}
    for name, m in models.items():
        q = m.fit(x[bal], y[bal]).predict_proba(x[test])[:, 1]
        out[name + "|raw"] = q
        out[name + "|prior"] = shift_prior(q, 0.5, pi)
        q = m.fit(x[dev], y[dev]).predict_proba(x[test])[:, 1]
        out[name + "|full"] = q
        inner = StratifiedKFold(5, shuffle=True, random_state=s)
        oof = cross_val_predict(m, x[dev], y[dev], cv=inner, method="predict_proba")[:, 1]
        out[name + "|iso"] = isotonic(oof, y[dev], q)
    np.savez_compressed(f, params=str(tuned), **out)
    print(s, tuned, round(search.best_score_, 4), flush=True)
