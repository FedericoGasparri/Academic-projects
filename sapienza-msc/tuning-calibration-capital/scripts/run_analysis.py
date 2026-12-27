"""Experiments 3-6: capital, calibration, robustness. Uses the arrays of experiments 1 and 2."""
import numpy as np
from common import ARR, dump
from scipy.special import expit, logit
from scipy.stats import spearmanr

from pdcap import capital as cap
from pdcap.calibration import (auc, calibration_line, corrected_ttest, delong, ece, grades,
                               jeffreys, match_mean, shift_prior)
from pdcap.data import balance, clean, encode, exposure, load_raw
from pdcap.tuning import SPACE, random_search_curve, tpe_curve

df, log = clean(load_raw())
y, ead = df.default.to_numpy(), exposure(df)
pi = float(y.mean())
dump("sample", {"log": log, "rate": pi, "n_features": encode(df).shape[1], "ead_mean": ead.mean(),
                "limit_mean": df.limit_bal.mean(), "peak": cap.peak_pd(),
                "k_at_rate": cap.unexpected_loss(pi), "k_at_half": cap.unexpected_loss(0.5),
                "k_other_rate": cap.unexpected_loss(pi, cap.other_retail_correlation(np.array(pi)))})

# ---------------------------------------------------------------- 3. tuning strategies
if (ARR / "grid.npz").exists():
    z = np.load(ARR / "grid.npz")
    cv, pred, test = z["cv"], z["pred"].astype(float), z["test"]
    m, yt, et = cv.mean(1), y[test], ead[test]
    ta = np.array([auc(yt, p) for p in pred])
    names = list(SPACE)
    shape = [len(SPACE[k]) for k in names]
    default = np.ravel_multi_index([0, 3, 0, 0, 0, 0], shape)
    best = int(m.argmax())
    paired = cv - cv[best]
    se = paired.std(1, ddof=1) * np.sqrt(1 / 5 + 1 / 4)
    main = {}
    cube = m.reshape(shape)
    tot = cube.var()
    for j, k in enumerate(names):
        ax = tuple(i for i in range(6) if i != j)
        eff = cube.mean(ax)
        main[k] = {"levels": [str(v) for v in SPACE[k]], "auc": eff, "share": eff.var() / tot}
    B = 100
    rs = random_search_curve(m, ta, B, 10000)
    tp = tpe_curve(m, ta, B, 300)
    q = [0.1, 0.5, 0.9]
    s10 = np.sort(m)[::-1]
    caps = []
    pib = 0.5
    for p in pred:
        p1 = match_mean(shift_prior(p, pib, pi), pi)
        r = cap.portfolio(p1, et)
        caps.append([r["EL"], r["UL"], calibration_line(p1, yt)[1]])
    dump("tuning", {
        "cv": m, "test": ta, "distinct": int(z["distinct"]), "best": best, "default": int(default),
        "best_params": {k: str(SPACE[k][i]) for k, i in zip(names, np.unravel_index(best, shape))},
        "cv_best": m[best], "cv_default": m[default], "test_best": ta[best], "test_default": ta[default],
        "test_max": ta.max(), "cv_worst": m.min(), "test_of_worst": ta[m.argmin()],
        "fold_sd": cv.std(1, ddof=1).mean(), "within_se": int((paired.mean(1) >= -se).sum()),
        "within_001": int((m >= m.max() - 0.001).sum()), "spearman": spearmanr(m, ta).statistic,
        "spearman_top": spearmanr(m[m >= np.quantile(m, .75)], ta[m >= np.quantile(m, .75)]).statistic,
        "delong": delong(yt, pred[default], pred[best]), "effects": main,
        "rs_cv": np.quantile(rs[0], q, axis=0), "tpe_cv": np.quantile(tp[0], q, axis=0),
        "rs_test": np.quantile(rs[1], q, axis=0), "tpe_test": np.quantile(tp[1], q, axis=0),
        "rs_cv_mean": rs[0].mean(0), "tpe_cv_mean": tp[0].mean(0),
        "rs_test_mean": rs[1].mean(0), "tpe_test_mean": tp[1].mean(0),
        "top5_hit": {str(n): float((rs[0][:, n - 1] >= s10[28]).mean()) for n in (10, 15, 30, 50)},
        "capital": np.array(caps)})

# ---------------------------------------------------------------- 4. models and calibration
MODELS = ("logit", "rf_default", "rf_tuned", "gbm")
KINDS = ("raw", "prior", "full", "iso")
files = sorted(ARR.glob("split_*.npz"))
rows = {f"{a}|{b}": [] for a in MODELS for b in KINDS}
rows["perfect_mean"] = []
params, back = [], None
for f in files:
    z = np.load(f)
    t = z["test"]
    yt, et = y[t], ead[t]
    params.append(str(z["params"]))
    for k in rows:
        p = np.full(len(t), float(z["pi"])) if k == "perfect_mean" else z[k].astype(float)
        c, s = calibration_line(p, yt) if k != "perfect_mean" else (0, 1)
        q = np.clip(p, 1e-4, 1 - 1e-4)
        rows[k].append({"auc": auc(yt, p), "brier": np.mean((p - yt) ** 2),
                        "logloss": -np.mean(yt * np.log(q) + (1 - yt) * np.log(1 - q)),
                        "mean_pd": p.mean(), "slope": s, "ece": ece(p, yt),
                        **cap.portfolio(p, et),
                        "realised": cap.LGD * float(et @ yt / et.sum())})
    if back is None:
        back = {k: jeffreys(z[k].astype(float), yt) for k in ("rf_tuned|raw", "rf_tuned|prior", "rf_tuned|full",
                                                             "rf_default|full", "rf_tuned|iso", "logit|full")}
summary = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v], ddof=1))]
               for m in v[0]} for k, v in rows.items()}
n_test = len(np.load(files[0])["test"])
n_train = len(y) - n_test


def col(k, m):
    return np.array([r[m] for r in rows[k]])


REF = "rf_tuned|full"
steps = {"tuning_bal": ("rf_default|raw", "rf_tuned|raw"), "tuning_prior": ("rf_default|prior", "rf_tuned|prior"),
         "tuning_full": ("rf_default|full", "rf_tuned|full"), "tuning_iso": ("rf_default|iso", "rf_tuned|iso"),
         "balance": (REF, "rf_tuned|raw"),
         "prior": (REF, "rf_tuned|prior"), "iso": (REF, "rf_tuned|iso"), "logit": (REF, "logit|full"),
         "gbm": (REF, "gbm|full"), "untuned": (REF, "rf_default|full"), "nomodel": (REF, "perfect_mean"),
         "gbm_iso": ("rf_tuned|iso", "gbm|iso"), "logit_iso": ("rf_tuned|iso", "logit|iso")}
effects = {n: {m: corrected_ttest(col(b, m) - col(a, m), n_train, n_test) for m in ("auc", "EL", "UL", "total", "brier")}
           for n, (a, b) in steps.items()}
for n, (a, b) in steps.items():
    for m in ("EL", "UL", "total"):
        effects[n][m + "_rel"] = corrected_ttest(col(b, m) / col(a, m) - 1, n_train, n_test)
dump("models", {"summary": summary, "effects": effects, "params": params, "backtest": back,
                "splits": len(files), "n_train": n_train, "n_test": n_test})

# Reliability by twentieths of predicted PD, averaged over splits.
rel = {}
for k in ("rf_default|full", "rf_tuned|full", "rf_tuned|raw", "rf_tuned|iso", "rf_default|iso", "rf_tuned|prior"):
    v = []
    for f in files:
        z = np.load(f)
        p, yt = z[k].astype(float), y[z["test"]]
        g = grades(p, 15)
        v.append([[p[g == j].mean(), yt[g == j].mean()] for j in range(15)])
    rel[k] = np.mean(v, 0)
dump("reliability", rel)

# Capital when a calibrated model is made artificially over- or under-confident.
slopes, path = np.linspace(0.6, 1.6, 21), []
for f in files:
    z = np.load(f)
    p, et = np.clip(z["rf_tuned|iso"].astype(float), 1e-3, 1 - 1e-3), ead[z["test"]]
    lo = logit(p)
    path.append([[cap.portfolio(match_mean(expit(lo / s), p.mean()), et)["UL"]] for s in slopes])
path = np.array(path)[:, :, 0]
one = int(np.argmin(abs(slopes - 1)))
dump("confidence", {"slope": slopes, "relative": (path / path[:, [one]]).mean(0)})

# ---------------------------------------------------------------- 5. lower default rates
levels = [0.01, 0.02, 0.05, 0.10, pi, 0.30]
shift = []
for target in levels:
    rec = {}
    for name in ("rf_tuned|full", "rf_default|full", "rf_tuned|iso", "rf_default|iso", "logit|iso", "gbm|iso",
                 "rf_tuned|raw", "perfect_mean"):
        v = []
        for f in files:
            z = np.load(f)
            t = z["test"]
            yt = y[t]
            p0 = float(yt.mean())
            w = np.where(yt == 1, target / p0, (1 - target) / (1 - p0))
            if name == "perfect_mean":
                p = np.full(len(t), target)
            elif name.endswith("raw"):
                p = z[name].astype(float)             # a 50/50 sample hides the population rate
            else:
                p = shift_prior(z[name].astype(float), float(z["pi"]), target)
            r = cap.portfolio(p, ead[t], w)
            v.append([r["EL"], r["UL"]])
        rec[name] = np.mean(v, 0)
    shift.append({"rate": target, **rec})
dump("prior_shift", shift)

# ---------------------------------------------------------------- 6. regulatory assumptions
def scenario(name, ccf=0.10, **kw):
    e = exposure(df, ccf)
    return np.array([[*(lambda r: (r["EL"], r["UL"]))(cap.portfolio(np.load(f)[name].astype(float), e[np.load(f)["test"]], **kw))]
                     for f in files])


reg = {}
for label, kw in {"base": {}, "ccf50": {"ccf": 0.5}, "lgd75": {"lgd": 0.75},
                  "other_retail": {"r": cap.other_retail_correlation}}.items():
    reg[label] = {n: scenario(n, **kw).mean(0) for n in ("rf_tuned|full", "rf_default|full", "rf_tuned|raw", "rf_tuned|iso", "logit|iso", "rf_default|iso")}
dump("regulation", reg)
print({k: [round(v[m][0], 4) for m in ("auc", "brier", "mean_pd", "slope", "ece", "EL", "UL")] for k, v in summary.items()})
