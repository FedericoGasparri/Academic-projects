"""Writes the LaTeX tables and the numbers quoted in the text from the stored results."""
import numpy as np
from common import ROOT, load

GEN = ROOT / "paper" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
S, R, M, T = load("sample"), load("replication"), load("models"), load("tuning")
P, C, G = load("prior_shift"), load("confidence"), load("regulation")
E, U = M["effects"], M["summary"]


def sg(v, d=1):
    return f"${v:+.{d}f}$"


def ci(e, d=1, k=100):
    return f"[{sg(k * e['lo'], d)}, {sg(k * e['hi'], d)}]"


def write(name, rows):
    (GEN / f"{name}.tex").write_text("\n".join(rows) + "\n")


write("replication", [
    f"{n} & {100 * R[n]['accuracy']:.2f} & {R[n]['auc']:.3f} & {100 * R[n]['precision']:.1f} & "
    f"{100 * R[n]['recall']:.1f} & {100 * R[n]['precision_pop']:.1f} & {100 * R[n]['mean_pd_pop']:.1f} \\\\"
    for n in ("Default", "Grid search", "Randomized search", "Bayesian optimization")])

lab = {"logit": "Logistic regression", "rf_default": "Random forest, default",
       "rf_tuned": "Random forest, tuned", "gbm": "Gradient boosting"}
kind = {"raw": "Balanced, no correction", "prior": "Balanced, prior corrected", "full": "Full sample", "iso": "Full sample, isotonic"}
rows = []
for m in lab:
    rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{lab[m]}}}}}\\\\")
    for k in kind:
        u = {a: b[0] for a, b in U[f"{m}|{k}"].items()}
        rows.append(f"\\quad {kind[k]} & {u['auc']:.3f} & {u['brier']:.3f} & {100 * u['mean_pd']:.1f} & {u['slope']:.2f} & "
                    f"{100 * u['ece']:.1f} & {100 * u['EL']:.2f} & {100 * u['UL']:.2f} & {100 * u['RW']:.0f} \\\\")
    rows.append("\\addlinespace[2pt]")
u = {a: b[0] for a, b in U["perfect_mean"].items()}
rows.append(f"Average PD for every client & 0.500 & {u['brier']:.3f} & {100 * u['mean_pd']:.1f} & -- & -- & {100 * u['EL']:.2f} & {100 * u['UL']:.2f} & {100 * u['RW']:.0f} \\\\")
write("models", rows)

write("flip", [f"{n} & {sg(E[k]['auc']['mean'], 3)} & {sg(100 * E[k]['EL_rel']['mean'])} & {ci(E[k]['EL_rel'])} & "
               f"{sg(100 * E[k]['UL_rel']['mean'])} & {ci(E[k]['UL_rel'])} \\\\"
               for k, n in (("tuning_bal", "Balanced, no correction"), ("tuning_prior", "Balanced, prior corrected"),
                            ("tuning_full", "Full sample"), ("tuning_iso", "Full sample, isotonic"))])

b = M["backtest"]


def cell(g):
    f = f"{100 * g['pd']:.1f}"
    return f"\\textbf{{{f}}}" if g["p_under"] < 0.05 else f


cols = ("rf_tuned|raw", "rf_tuned|prior", "rf_default|full", "rf_tuned|full", "rf_tuned|iso")
write("backtest", [f"{j + 1} & " + " & ".join(f"{cell(b[c][j])} & {100 * b[c][j]['dr']:.1f}" for c in cols) + " \\\\"
                   for j in range(8)])


def rel(a, c, j, r):
    return 100 * (r[a][j] / r[c][j] - 1)


write("rates", [f"{100 * r['rate']:.0f} & {100 * r['rf_tuned|iso'][0]:.2f} & {100 * r['rf_tuned|iso'][1]:.2f} & "
                f"{sg(rel('rf_tuned|full', 'rf_default|full', 1, r))} & {sg(rel('rf_tuned|iso', 'rf_default|iso', 1, r))} & "
                f"{r['rf_tuned|raw'][0] / r['rf_tuned|iso'][0]:.1f} & {r['rf_tuned|raw'][1] / r['rf_tuned|iso'][1]:.1f} \\\\" for r in P])
write("regulation", [f"{n} & {100 * G[k]['rf_tuned|iso'][0]:.2f} & {100 * G[k]['rf_tuned|iso'][1]:.2f} & "
                     f"{sg(rel('rf_tuned|full', 'rf_default|full', 1, G[k]))} & {sg(rel('rf_tuned|iso', 'rf_default|iso', 1, G[k]))} & "
                     f"{sg(rel('rf_tuned|raw', 'rf_tuned|iso', 0, G[k]))} & {sg(rel('rf_tuned|raw', 'rf_tuned|iso', 1, G[k]))} \\\\"
                     for k, n in (("base", "Baseline"), ("ccf50", "Conversion factor of 50\\%"), ("lgd75", "LGD of 75\\%"),
                                  ("other_retail", "Other retail correlation"))])

names = {"n_estimators": "Number of trees", "max_depth": "Maximum depth", "max_features": "Features per split",
         "min_samples_split": "Minimum split size", "min_samples_leaf": "Minimum leaf size", "bootstrap": "Bootstrap"}
fx = T["effects"]
tex = {"None": "none", "True": "yes", "False": "no", "sqrt": "$\\sqrt{d}$", "log2": "$\\log_2 d$"}
write("tuning", [f"{names[k]} & {', '.join(tex.get(v, v) for v in fx[k]['levels'])} & "
                 f"{tex.get(T['best_params'][k], T['best_params'][k])} & "
                 f"{1000 * (max(fx[k]['auc']) - min(fx[k]['auc'])):.1f} & {100 * fx[k]['share']:.0f} \\\\"
                 for k in sorted(fx, key=lambda k: -fx[k]["share"])])

n = {}
n["nPerf"] = f"{S['log']['performing']:,}"
n["nInvalid"] = S["log"]["raw"] - S["log"]["valid_codes"]
n["nDup"] = S["log"]["valid_codes"] - S["log"]["unique"]
n["nArrears"] = S["log"]["unique"] - S["log"]["performing"]
n["nFeat"] = S["n_features"]
n["rate"] = f"{100 * S['rate']:.1f}"
n["peak"] = f"{100 * S['peak']:.0f}"
n["kHalf"], n["kRate"] = f"{100 * S['k_at_half']:.1f}", f"{100 * S['k_at_rate']:.1f}"
n["repGain"] = f"{R['Grid search']['auc'] - R['Default']['auc']:.3f}"
n["repP"] = f"{R['tests']['Grid search - Default']['p']:.4f}"
n["repRG"] = f"{R['tests']['Randomized search - Grid search']['p']:.2f}"
n["repBG"] = f"{R['tests']['Bayesian optimization - Grid search']['p']:.2f}"
n["repPrec"], n["repPrecPop"] = f"{100 * R['Grid search']['precision']:.0f}", f"{100 * R['Grid search']['precision_pop']:.0f}"
n["repPD"], n["repRate"] = f"{100 * R['Grid search']['mean_pd_pop']:.0f}", f"{100 * R['rate']:.0f}"
n["cvBest"], n["cvDef"], n["cvWorst"] = (f"{T[k]:.3f}" for k in ("cv_best", "cv_default", "cv_worst"))
n["testBest"], n["testDef"], n["testMax"] = (f"{T[k]:.3f}" for k in ("test_best", "test_default", "test_max"))
n["gridGain"] = f"{T['test_best'] - T['test_default']:.3f}"
n["gridP"] = f"{T['delong']['p']:.4f}" if T["delong"]["p"] >= 1e-4 else "0.0001"
n["distinct"], n["withinSe"], n["withinK"] = T["distinct"], T["within_se"], T["within_001"]
n["foldSd"] = f"{T['fold_sd']:.3f}"
n["rankAll"], n["rankTop"] = f"{T['spearman']:.2f}", f"{T['spearman_top']:.2f}"
gain = T["cv_best"] - T["cv_default"]
for tag, key in (("rs", "rs"), ("tpe", "tpe")):
    for w, i in (("Ten", 10), ("Thirty", 30), ("Fifty", 50)):
        n[tag + w] = f"{100 * (T[key + '_cv_mean'][i - 1] - T['cv_default']) / gain:.0f}"
        n[tag + w + "Gap"] = f"{T['cv_best'] - T[key + '_cv_mean'][i - 1]:.4f}"
        n[tag + w + "Test"] = f"{T[key + '_test_mean'][i - 1]:.4f}"
n["testBestFour"] = f"{T['test_best']:.4f}"
n["hitFifty"] = f"{100 * T['top5_hit']['50']:.0f}"
n["hitTheory"] = f"{100 * (1 - 0.95 ** 50):.0f}"
for k, v in (("Bal", "tuning_bal"), ("Prior", "tuning_prior"), ("Full", "tuning_full"), ("Iso", "tuning_iso")):
    n["tUL" + k], n["tEL" + k] = sg(100 * E[v]["UL_rel"]["mean"]), sg(100 * E[v]["EL_rel"]["mean"])
    n["tULci" + k] = f"{100 * E[v]['UL_rel']['lo']:.1f}".replace("-", "$-$") + "\\% to " + f"{100 * E[v]['UL_rel']['hi']:.1f}".replace("-", "$-$") + "\\%"
n["tULIsoAbs"] = f"{-100 * E['tuning_iso']['UL_rel']['mean']:.1f}"
n["tULFullAbs"] = f"{100 * E['tuning_full']['UL_rel']['mean']:.1f}"
n["tAUCFull"], n["tAUCBal"], n["tAUCIso"] = (f"{E[k]['auc']['mean']:.3f}" for k in ("tuning_full", "tuning_bal", "tuning_iso"))
for k in ("balance", "iso", "logit", "gbm", "nomodel", "prior"):
    n["e" + k.capitalize() + "EL"], n["e" + k.capitalize() + "UL"] = (sg(100 * E[k][m]["mean"], 0 if k in ("balance", "nomodel") else 1) for m in ("EL_rel", "UL_rel"))
n["balEL"], n["balUL"], n["balTot"] = (f"{100 * E['balance'][m]['mean']:.0f}" for m in ("EL_rel", "UL_rel", "total_rel"))
n["balAUCp"] = f"{E['balance']['auc']['p']:.2f}"
n["balAUC"] = sg(E["balance"]["auc"]["mean"], 4)
n["noModelUL"] = f"{100 * E['nomodel']['UL_rel']['mean']:.0f}"
n["logitIsoUL"], n["logitIsoAUC"] = sg(100 * E["logit_iso"]["UL_rel"]["mean"]), f"{-E['logit_iso']['auc']['mean']:.3f}"
n["gbmIsoUL"] = sg(100 * E["gbm_iso"]["UL_rel"]["mean"])
n["gbmIsoCi"] = ci(E["gbm_iso"]["UL_rel"])
n["logitIsoCi"] = ci(E["logit_iso"]["UL_rel"])
f = {k: {a: v[0] for a, v in U[k].items()} for k in U}
n["slopeDef"], n["slopeTun"] = f"{f['rf_default|full']['slope']:.2f}", f"{f['rf_tuned|full']['slope']:.2f}"
n["ulDef"], n["ulTun"], n["ulDefIso"], n["ulTunIso"] = (f"{100 * f[k]['UL']:.2f}" for k in ("rf_default|full", "rf_tuned|full", "rf_default|iso", "rf_tuned|iso"))
n["defUnder"] = f"{100 * (1 - f['rf_default|full']['UL'] / f['rf_default|iso']['UL']):.1f}"
n["tunOver"] = f"{100 * (f['rf_tuned|full']['UL'] / f['rf_tuned|iso']['UL'] - 1):.1f}"
n["elReal"], n["elIso"], n["elRaw"] = (f"{100 * v:.1f}" for v in (f["rf_tuned|iso"]["realised"], f["rf_tuned|iso"]["EL"], f["rf_tuned|raw"]["EL"]))
n["pdRaw"] = f"{100 * f['rf_tuned|raw']['mean_pd']:.0f}"
n["rwIso"] = f"{100 * f['rf_tuned|iso']['RW']:.0f}"
sl, rl = np.array(C["slope"]), np.array(C["relative"])
n["confLow"], n["confHigh"] = f"{100 * (1 - np.interp(0.8, sl, rl)):.0f}", f"{100 * (np.interp(1.2, sl, rl) - 1):.0f}"
lo = P[1]
n["lowFull"], n["lowIso"] = (sg(rel(f"rf_tuned|{k}", f"rf_default|{k}", 1, lo)) for k in ("full", "iso"))
n["lowEL"], n["lowUL"] = f"{lo['rf_tuned|raw'][0] / lo['rf_tuned|iso'][0]:.0f}", f"{lo['rf_tuned|raw'][1] / lo['rf_tuned|iso'][1]:.1f}"
iso = [rel("rf_tuned|iso", "rf_default|iso", 1, r) for r in P]
n["isoMin"], n["isoMax"] = f"{-max(iso):.1f}", f"{-min(iso):.1f}"
write("numbers", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in n.items()])
if __name__ == "__main__":
    print(n)
