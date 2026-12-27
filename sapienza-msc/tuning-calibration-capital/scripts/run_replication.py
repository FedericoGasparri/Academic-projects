"""Experiment 0. Reproduces the coursework notebook, then evaluates it at the true default rate."""
import numpy as np
import pandas as pd
from common import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from pdcap.calibration import delong
from pdcap.data import PAY, load_raw

df = load_raw()
df = df.loc[(df.education != 0) & (df.marriage != 0)]
good, bad = df[df.default == 0], df[df.default == 1]
down = resample(good, replace=False, n_samples=len(bad), random_state=42)
both = pd.concat([bad, down], ignore_index=True)
x = pd.get_dummies(both.drop(columns="default"), columns=PAY)
xtr, xte, ytr, yte = train_test_split(x, both.default, test_size=0.3, random_state=42)

# Good clients never used by the coursework: they restore the population default rate.
rest = good.drop(index=down.index)
xrest = pd.get_dummies(rest.drop(columns="default"), columns=PAY).reindex(columns=x.columns, fill_value=0)

MODELS = {
    "Default": {},
    "Grid search": dict(n_estimators=500, min_samples_leaf=5, min_samples_split=20),
    "Randomized search": dict(n_estimators=270, max_depth=20, min_samples_leaf=5, min_samples_split=16),
    "Bayesian optimization": dict(n_estimators=460, max_depth=15, min_samples_leaf=4, min_samples_split=20),
}
out, prob = {"rate": float(df.default.mean()), "n": len(df)}, {}
yv = yte.to_numpy()
for name, p in MODELS.items():
    m = RandomForestClassifier(random_state=42, n_jobs=2, **p).fit(xtr, ytr)
    q = prob[name] = m.predict_proba(xte)[:, 1]
    c = (q > 0.5).astype(int)
    fpr_all = float(np.mean(np.concatenate([c[yv == 0], m.predict(xrest)])))
    tpr, pi = recall_score(yv, c), out["rate"]
    out[name] = {"accuracy": accuracy_score(yv, m.predict(xte)), "auc": roc_auc_score(yv, q),
                 "precision": precision_score(yv, c), "recall": tpr, "mean_pd": float(q.mean()),
                 "precision_pop": tpr * pi / (tpr * pi + fpr_all * (1 - pi)),
                 "mean_pd_pop": pi * q[yv == 1].mean() + (1 - pi) * m.predict_proba(xrest)[:, 1].mean()}
    print(name, out[name])
out["tests"] = {f"{a} - {b}": delong(yv, prob[b], prob[a]) for a, b in
                [("Grid search", "Default"), ("Randomized search", "Default"), ("Bayesian optimization", "Default"),
                 ("Randomized search", "Grid search"), ("Bayesian optimization", "Grid search")]}
print(out["tests"])
dump("replication", out)
