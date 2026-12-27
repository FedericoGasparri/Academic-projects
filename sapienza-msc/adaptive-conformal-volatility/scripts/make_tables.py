"""Writes every number quoted in the paper as LaTeX macros and table bodies."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol import theory                                  # noqa: E402
from acvol.data import NAMES                              # noqa: E402

RES, OUT = ROOT / "results", ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
L = {p.stem: json.loads(p.read_text()) for p in RES.glob("*.json")}
M = {}


def f(x, d=2, sign=False):
    x = round(float(x), d) + 0.0
    return f"${x:{'+' if sign else ''}.{d}f}$" if (x < 0 or sign) else f"{x:.{d}f}"


def put(name, x, d=2, sign=False):
    assert name not in M, name
    M[name] = f(x, d, sign)


def table(name, rows):
    (OUT / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" for r in rows) + "\n")


def esc(s):
    return s.replace("&", r"\&")


g, c, con = L["main"]["gjr_t|ratio"], L["compare"]["gjr_t|ratio"], L["main"]["constant|ratio"]
cc, s, lad, cr, t = L["compare"]["constant|ratio"], L["simulation"], L["ladder"], L["crises"], L["targets"]
LABEL = {"parametric": "Model quantile", "fixed": "Fixed level", "aci_0.005": r"ACI, $\eta=0.005$",
         "aci_0.02": r"ACI, $\eta=0.02$", "aci_0.05": r"ACI, $\eta=0.05$", "aci_0.1": r"ACI, $\eta=0.1$",
         "momentum": r"Weighted ACI, $\eta=0.05$", "dtaci": "DtACI", "agaci": "AgACI",
         "pid_0.002": "Quantile tracking (PI)"}

# ------------------------------------------------------------------ data
table("data", [[esc(NAMES[k]), str(x["n"]), f(x["sd"]), f(x["kurt"], 1), f(x["min"], 1), f(x["max"], 1),
                f(x["range"]), f(100 * x["stats"]["parametric"]["coverage"], 1),
                f(100 * x["stats"]["fixed"]["coverage"], 1)] for k, x in L["series"].items()])

# ------------------------------------------------------------------ methods
def diff(x, k):
    return ["--", ""] if k == "fixed" else [f(x[k]["diff"], 1, True), f"({f(x[k]['se'], 1)})"]


def method_rows(m, comp):
    return [[LABEL[k], f(100 * m["full"][k]["coverage"], 1), f(m["full"][k]["width"]), *diff(comp["full"], k),
             *diff(comp["holdout"], k), f(100 * m["full"][k]["local_sd"]), f(100 * m["full"][k]["quintile_gap"], 1),
             str(m["full"][k]["rej_uc"]), str(m["full"][k]["rej_ind"])] for k in LABEL]


table("methods", method_rows(g, c))
table("methods_constant", method_rows(con, cc))

# ------------------------------------------------------------------ simulation
rows = []
for d, name in (("stable", "Stable"), ("level", "Volatility level shifts"), ("tails", "Tail shape shifts")):
    for i, (fc, lab) in enumerate((("true", "True"), ("gjr_t", "GJR-$t$"), ("constant", "Constant"))):
        r = [(r"\addlinespace " * (d != "stable") + name) if i == 0 else "", lab]
        for k in ("conditional_rmse", "excess_loss"):
            r += [f(100 * s[d][f"{fc}|{m}"][k], 1) for m in ("fixed", "aci_0.005", "aci_0.05", "dtaci", "agaci")]
        rows.append(r)
table("simulation", rows)

# ------------------------------------------------------------------ crises
rows = []
for m, lab in (("gjr_t", "GJR-$t$"), ("constant", "Constant")):
    for i, k in enumerate(("fixed", "aci_0.005", "aci_0.05", "dtaci")):
        r = [lab if i == 0 else "", LABEL[k]]
        for y in ("2008", "2020", "2025"):
            x = cr[f"{y}|{m}|{k}"]
            r += [f(100 * x["coverage"], 1), f(x["rel_width"]), f(x["pinball"])]
        rows.append(r)
table("crises", rows)

# ------------------------------------------------------------------ other targets
rows = []
for key, lab in (("tail5", r"Loss, 95\%"), ("tail1", r"Loss, 99\%"), ("range", r"Range, 90\%")):
    for i, (m, ml) in enumerate((("garch_n", "GARCH-N"), ("gjr_t", "GJR-$t$"))):
        x = t[f"{key}|{m}"]["full"]
        st, cp = x["stats"], x["compare"]
        par = [f(100 * st["parametric"]["coverage"]), str(st["parametric"]["rej_uc"])] if key != "range" else ["--", "--"]
        rows.append([lab if i == 0 else "", ml, *par, f(100 * st["fixed"]["coverage"]), str(st["fixed"]["rej_uc"]),
                     f(cp["parametric"]["diff"], 1, True) if key != "range" else "--",
                     *(f"{f(cp[k]['diff'], 1, True)} ({f(cp[k]['se'], 1)})" for k in ("aci_0.005", "aci_0.05", "dtaci", "agaci"))])
table("targets", rows)

# ------------------------------------------------------------------ aggregation
ag, rows = L["agaci"], []
cell = lambda x: f"{f(x['diff'], 1, True)} ({f(x['se'], 1)})"
for k, lab in (("gjr", r"90\% bound, GJR-$t$"), ("tail5", r"95\% loss, GJR-$t$"), ("tail1", r"99\% loss, GJR-$t$"),
               ("range", r"90\% range, GJR-$t$"), ("constant", r"90\% bound, constant"),
               ("range_constant", r"90\% range, constant")):
    x, h = ag[f"{k}|full"], ag[f"{k}|holdout"]
    a = x["against"]
    rows.append([lab, x["best"][4:], *(cell(a[m]) for m in (x["best"], "aci_0.005", "aci_0.05", "fixed", "agaci_pos")),
                 cell(h["against"][h["best"]])])
table("agaci", rows)
full = [ag[f"{k}|full"]["against"] for k in ("gjr", "tail5", "tail1", "range", "constant", "range_constant")]
hold = [ag[f"{k}|holdout"]["against"] for k in ("gjr", "tail5", "tail1", "range", "constant", "range_constant")]
for z in full + hold:       # the text says that no step size is significantly better than AgACI
    assert all(v["diff"] < 0 or v["p"] > 0.05 for m, v in z.items() if m.startswith("aci_"))
assert sum(x["against"][x["best"]]["diff"] < 0 and x["against"][x["best"]]["p"] < 0.05
           for x in (ag[f"{k}|full"] for k in ("gjr", "tail5", "tail1", "range", "constant", "range_constant"))) == 4
put("agTail", ag["tail1|full"]["against"]["fixed"]["diff"], 1)
put("agTailSe", ag["tail1|full"]["against"]["fixed"]["se"], 1)
put("agTailHold", ag["tail1|holdout"]["against"]["fixed"]["diff"], 1)
put("agTailHoldSe", ag["tail1|holdout"]["against"]["fixed"]["se"], 1)
put("agTailDt", abs(ag["tail1|full"]["against"]["dtaci"]["diff"]), 0)
put("piTail", abs(t["tail1|gjr_t"]["full"]["compare"]["pid_0.002"]["diff"]), 1)
put("piCon", abs(cc["full"]["pid_0.002"]["diff"]), 0)
put("agZero", abs(ag["tail1|full"]["against"]["agaci_pos"]["diff"]), 1)
put("agTailWeight", 100 * ag["tail1|weights"][0], 0)
put("agCovCon", 100 * ag["constant|full"]["coverage"], 1)
put("agCovRange", 100 * ag["range_constant|full"]["coverage"], 1)

# ------------------------------------------------------------------ implementation choices
pf = L["pitfalls"]
table("pitfalls", [[lab] + [f(100 * pf[f"{k}|{m}"][c_], 1) for m in ("fixed", "aci", "agaci") for c_ in ("early", "coverage")]
                   for k, lab in (("correct", "Reference"), ("zeros", "Empty scores left at zero"),
                                  ("halved", r"Level $\alpha/2$ on a two-sided score"), ("leak", "Current score in the calibration set"),
                                  ("levels", r"Aggregation at levels 0.10 and 0.90"))])

# ------------------------------------------------------------------ numbers in the text
for e, n in ((0.005, "Low"), (0.02, "Mid"), (0.05, "High"), (0.1, "Top")):
    k = f"aci_{e:g}"
    put(f"loss{n}", c["full"][k]["diff"], 1)
    put(f"lossSe{n}", c["full"][k]["se"], 1)
    put(f"lossHold{n}", c["holdout"][k]["diff"], 1)
    put(f"lossHoldSe{n}", c["holdout"][k]["se"], 1)
    put(f"theory{n}", 100 * theory.local_coverage_sd(e, 0.1, 500))
    put(f"local{n}", 100 * g["full"][k]["local_sd"])
    put(f"placebo{n}", 100 * L["placebo"][k]["local_sd"])
    put(f"level{n}", 100 * theory.level_sd(e, 0.1), 1)
    put(f"simRmse{n}", 100 * s["stable"][f"true|{k}"]["conditional_rmse"], 1)
    put(f"simLoss{n}", 100 * s["stable"][f"true|{k}"]["excess_loss"], 1)
put("iidSd", 100 * theory.local_coverage_sd(0, 0.1, 500))
put("iidBand", 196 * theory.local_coverage_sd(0, 0.1, 500), 1)
put("truthSd", 100 * s["stable"]["truth"]["local_sd"])
put("simRmseFixed", 100 * s["stable"]["true|fixed"]["conditional_rmse"], 1)
put("simLossFixed", 100 * s["stable"]["true|fixed"]["excess_loss"], 1)
put("simLossGjrFixed", 100 * s["stable"]["gjr_t|fixed"]["excess_loss"], 1)
put("simPaths", s["paths"], 0)
put("fixedSd", 100 * g["full"]["fixed"]["local_sd"])
put("fixedGap", 100 * g["full"]["fixed"]["quintile_gap"], 1)
put("highGap", 100 * g["full"]["aci_0.05"]["quintile_gap"], 1)
for a, n in ((0, "Calm"), (4, "Wild")):
    put(f"high{n}", 100 * g["full"]["aci_0.05"]["quintiles"][a], 1)
    put(f"fixed{n}", 100 * g["full"]["fixed"]["quintiles"][a], 1)
    put(f"conFixed{n}", 100 * con["full"]["fixed"]["quintiles"][a], 1)
    put(f"conHigh{n}", 100 * con["full"]["aci_0.05"]["quintiles"][a], 1)
put("clusterHigh", 100 * abs(g["full"]["aci_0.05"]["cluster"]), 1)
put("clusterFixed", 100 * abs(g["full"]["fixed"]["cluster"]), 1)
put("widthHigh", 100 * (g["full"]["aci_0.05"]["width"] / g["full"]["fixed"]["width"] - 1), 0)
base = L["main"]["constant|ratio"]["full"]["parametric"]["pinball"]
put("giveBack", 100 * (g["full"]["aci_0.05"]["pinball"] - g["full"]["fixed"]["pinball"]) / (base - g["full"]["fixed"]["pinball"]), 0)
put("placeboWidth", 100 * (L["placebo"]["aci_0.05"]["width"] / g["full"]["fixed"]["width"] - 1), 0)
put("placeboLoss", L["placebo"]["vs_fixed"]["diff"], 0)
put("placeboCov", 100 * L["placebo"]["aci_0.05"]["coverage"], 1)
for k in ("dynamics", "asymmetry", "tails", "conformal", "score", "total"):
    x = lad["full"][k]
    put(k + "Gain", abs(x["diff"]), 1)
    put(k + "Se", x["se"], 1)
    put(k + "Hold", abs(lad["holdout"][k]["diff"]), 1)
put("scoreGjr", 100 * L["main"]["gjr_t|difference"]["full"]["fixed"]["local_sd"], 1)
for k, n in (("aci_0.02", "Mid"), ("dtaci", "Dt"), ("agaci", "Ag"), ("aci_0.005", "Low")):
    put(f"con{n}", abs(cc["full"][k]["diff"]), 0)
    put(f"conHold{n}", abs(cc["holdout"][k]["diff"]), 0)
put("conAgGap", lad["full"]["constant_agaci_vs_gjr"]["diff"], 1)
put("conAgGapSe", lad["full"]["constant_agaci_vs_gjr"]["se"], 1)
put("conAgGapHold", lad["holdout"]["constant_agaci_vs_gjr"]["diff"], 1)
put("conAgGapHoldSe", lad["holdout"]["constant_agaci_vs_gjr"]["se"], 1)
for k, n in (("dtaci", "Dt"), ("agaci", "Ag"), ("pid_0.002", "Pi")):
    put(f"loss{n}", c["full"][k]["diff"], 1, True)
    put(f"lossSe{n}", c["full"][k]["se"], 1)
w = L["aggregation"]
put("weightSmall", 100 * sum(w["weights"][:4]), 0)
put("weightBig", 100 * sum(w["weights"][5:]), 0)
put("weightConSmall", 100 * sum(w["weights_constant"][:4]), 0)
put("capHigh", 100 * w["capped"][5], 1)
put("capTop", 100 * w["capped"][6], 1)
put("floorLoss", L["floors"]["0.01"]["diff"], 1)
put("floorSe", L["floors"]["0.01"]["se"], 1)
for y in ("2008", "2020"):
    n = {"2008": "Lehman", "2020": "Covid"}[y]
    put(f"cov{n}Fixed", 100 * cr[f"{y}|gjr_t|fixed"]["coverage"], 1)
    put(f"cov{n}High", 100 * cr[f"{y}|gjr_t|aci_0.05"]["coverage"], 1)
    put(f"cov{n}Con", 100 * cr[f"{y}|constant|fixed"]["coverage"], 1)
    put(f"width{n}High", 100 * (cr[f"{y}|gjr_t|aci_0.05"]["rel_width"] - 1), 0)
    put(f"loss{n}High", 100 * (cr[f"{y}|gjr_t|aci_0.05"]["pinball"] / cr[f"{y}|gjr_t|fixed"]["pinball"] - 1), 0)
put("tailParN", 100 * t["tail1|garch_n"]["full"]["stats"]["parametric"]["coverage"], 1)
put("tailFixN", 100 * t["tail1|garch_n"]["full"]["stats"]["fixed"]["coverage"], 1)
put("tailParG", 100 * t["tail1|gjr_t"]["full"]["stats"]["parametric"]["coverage"], 1)
put("tailFixG", 100 * t["tail1|gjr_t"]["full"]["stats"]["fixed"]["coverage"], 1)
put("tailRejN", t["tail1|garch_n"]["full"]["stats"]["parametric"]["rej_uc"], 0)
put("tailRejG", t["tail1|gjr_t"]["full"]["stats"]["parametric"]["rej_uc"], 0)
put("tailLow", t["tail1|gjr_t"]["full"]["compare"]["aci_0.005"]["diff"], 0)
put("tailHigh", t["tail1|gjr_t"]["full"]["compare"]["aci_0.05"]["diff"], 0)
put("tailNoise", 100 * theory.level_sd(0.005, 0.01), 1)
put("rangeDt", abs(t["range|gjr_t"]["full"]["compare"]["dtaci"]["diff"]), 1)
put("rangeDtSe", t["range|gjr_t"]["full"]["compare"]["dtaci"]["se"], 1)
put("rangeInd", t["range|gjr_t"]["full"]["stats"]["fixed"]["rej_ind"], 0)
wn = L["windows"]
put("winShort", wn["125"]["fixed_vs_base"]["diff"], 1)
put("winShortSe", wn["125"]["fixed_vs_base"]["se"], 1)
put("winQuarter", wn["250"]["fixed_vs_base"]["diff"], 1)
put("winQuarterSe", wn["250"]["fixed_vs_base"]["se"], 1)
put("winLong", abs(wn["5000"]["fixed_vs_base"]["diff"]), 1)
put("winLongSe", wn["5000"]["fixed_vs_base"]["se"], 1)
put("winShortSd", 100 * wn["125"]["fixed"]["local_sd"], 1)
put("zeroEarly", 100 * pf["zeros|fixed"]["early"], 1)
put("zeroEarlyAci", 100 * pf["zeros|aci"]["early"], 1)
put("halvedFixed", 100 * pf["halved|fixed"]["coverage"], 1)
put("halvedAci", 100 * pf["halved|aci"]["coverage"], 1)
put("negFixed", 100 * pf["correct|fixed"]["lower_nonpositive"], 0)
put("negAci", 100 * pf["correct|aci"]["lower_nonpositive"], 0)
put("tailsFixed", 100 * s["tails"]["true|fixed"]["excess_loss"], 1)
put("tailsDt", 100 * s["tails"]["true|dtaci"]["excess_loss"], 1)
put("simConFixed", 100 * s["stable"]["constant|fixed"]["excess_loss"], 0)
put("simConAg", 100 * s["stable"]["constant|agaci"]["excess_loss"], 0)
put("simConDt", 100 * s["stable"]["constant|dtaci"]["excess_loss"], 0)
(OUT / "numbers.tex").write_text("\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
print(len(M), "numbers")
