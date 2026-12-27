"""Experiment 1. Scores every point of the coursework grid (about 45 minutes on two cores).

Output: results/arrays/grid.npz with fold AUCs and test predictions of the 576 configurations.
Finished structures are kept in results/arrays/grid_parts, so the run can be resumed.
"""
import argparse

import numpy as np
from common import ARR
from sklearn.model_selection import StratifiedKFold, train_test_split

from pdcap.calibration import auc
from pdcap.data import balance, clean, encode, load_raw
from pdcap.tuning import staged_predictions, structures

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=2)
jobs = ap.parse_args().jobs

df, _ = clean(load_raw())
x, y = encode(df).to_numpy(), df.default.to_numpy()
dev, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=0)
bal = dev[balance(y[dev], 0)]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(bal, y[bal]))
parts = ARR / "grid_parts"
parts.mkdir(exist_ok=True)


def key(p):
    # A node is split only if it holds max(min_samples_split, 2 * min_samples_leaf) rows,
    # so some grid points describe the same forest.
    return (str(p["max_depth"]), p["max_features"], p["min_samples_leaf"],
            max(p["min_samples_split"], 2 * p["min_samples_leaf"]), p["bootstrap"])


cv, pred, seen = np.empty((192, 3, 5)), np.empty((192, 3, len(test)), np.float32), {}
for i, p in enumerate(structures()):
    k = key(p)
    if k not in seen:
        f = parts / ("_".join(map(str, k)) + ".npz")
        if not f.exists():
            s = np.array([[auc(y[bal[va]], q) for q in staged_predictions(p, x[bal[tr]], y[bal[tr]],
                                                                         x[bal[va]], jobs=jobs)]
                          for tr, va in folds]).T
            q = staged_predictions(p, x[bal], y[bal], x[test], jobs=jobs).astype(np.float32)
            np.savez(f, cv=s, pred=q)
        seen[k] = f
    z = np.load(seen[k])
    cv[i], pred[i] = z["cv"], z["pred"]
    print(i + 1, "of 192", flush=True)

# Reorder so that the number of trees varies slowest, as in SPACE.
np.savez_compressed(ARR / "grid.npz", cv=cv.transpose(1, 0, 2).reshape(576, 5),
                    pred=pred.transpose(1, 0, 2).reshape(576, -1), test=test, distinct=3 * len(seen))
