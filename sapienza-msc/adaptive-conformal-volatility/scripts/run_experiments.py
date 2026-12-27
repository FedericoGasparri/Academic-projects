"""Runs every empirical experiment and stores the results in results/*.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol import evaluation as ev                                           # noqa: E402
from acvol.data import NAMES, load_prices                                    # noqa: E402
from acvol.experiment import HOLDOUT, START, bounds, outcome, summary        # noqa: E402

RES = ROOT / "results"
MODELS = ("constant", "garch_n", "garch_t", "gjr_t")
CRISES = {"2008": ("2008-09-01", "2009-03-31"), "2020": ("2020-02-20", "2020-04-30"),
          "2025": ("2025-04-01", "2025-04-30")}
DATA = load_prices()
F = dict(np.load(ROOT / "data" / "forecasts.npz"))


def dump(name, x):
    (RES / f"{name}.json").write_text(json.dumps(x, indent=1, default=float))


def periods(dates):
    return {"full": dates >= START, "dev": (dates >= START) & (dates < HOLDOUT),
            "holdout": dates >= HOLDOUT}


def average(rows):
    """Average the statistics of the series; count test rejections at 5%."""
    out = {k: float(np.mean([x[k] for x in rows])) for k in
           ("n", "coverage", "width", "pinball", "cluster", "local_sd", "local_min", "local_max")}
    out["quintiles"] = np.mean([x["quintiles"] for x in rows], 0).tolist()
    out["quintile_gap"] = float(np.mean([np.abs(np.array(x["quintiles"]) - x["target"]).mean()
                                         for x in rows]))
    out["cov_min"], out["cov_max"] = (float(f(x["coverage"] for x in rows)) for f in (min, max))
    for p in ("p_uc", "p_ind"):
        out["rej" + p[1:]] = int(sum(x[p] < 0.05 for x in rows))
    return out


class Run:
    """All methods on all series for one forecast, score, target and level."""

    def __init__(self, model, score="ratio", target="abs", alpha=0.10, sigma=None, **kw):
        self.alpha, self.stats, self.loss, self.extra, self.u, self.y = alpha, {}, {}, {}, {}, {}
        for t in NAMES:
            z = DATA[t]
            y = outcome(z, target)
            sg = F[f"{t}|{model}|sigma"] if sigma is None else sigma[t]
            u, self.extra[t] = bounds(y, sg, F[f"{t}|{model}|nu"], model, alpha, score, target, **kw)
            self.u[t], self.y[t] = u, y
            for p, keep in periods(z.dates).items():
                for m, x in u.items():
                    row = summary(y, x, z.r, alpha, keep)
                    row["target"] = 1 - alpha
                    self.stats.setdefault((p, m), []).append(row)
            for m, x in u.items():
                self.loss[t, m] = ev.pinball(y, x, 1 - alpha)
        self.methods = list(u)

    def table(self, period="full"):
        return {m: average(self.stats[period, m]) for m in self.methods}

    def daily(self, method, period="full"):
        """Loss averaged over the series trading on each date."""
        days = {}
        for t in NAMES:
            keep = periods(DATA[t].dates)[period]
            for d, v in zip(DATA[t].dates[keep], self.loss[t, method][keep]):
                days.setdefault(d, []).append(v)
        return {d: np.mean(v) for d, v in sorted(days.items())}


def compare(a, ma, b, mb, period="full"):
    """Loss of (a, ma) minus loss of (b, mb), in percent of the average loss of (b, mb)."""
    x, y = a.daily(ma, period), b.daily(mb, period)
    d = np.array([x[k] - y[k] for k in y])
    base = np.mean(list(y.values()))
    m, se, p = ev.hac(d)
    return {"diff": 100 * m / base, "se": 100 * se / base, "p": p}


if __name__ == "__main__":
    runs = {(m, s): Run(m, s) for m in MODELS for s in ("ratio", "difference")}
    main = runs["gjr_t", "ratio"]
    dump("main", {f"{m}|{s}": {p: r.table(p) for p in ("full", "dev", "holdout")}
                  for (m, s), r in runs.items()})

    # Step sizes are chosen on the development sample, once, for the main forecast.
    dev = main.table("dev")
    best = {f: min((m for m in dev if m.startswith(f)), key=lambda m: dev[m]["pinball"])
            for f in ("aci_", "pid_")}
    dump("selection", best)

    dump("compare", {f"{m}|{s}": {p: {k: compare(r, k, r, "fixed", p) for k in r.methods
                                      if k != "fixed"} for p in ("full", "dev", "holdout")}
                     for (m, s), r in runs.items()})
    con, gn, gt, gj = (runs[m, "ratio"] for m in MODELS)
    dump("ladder", {p: {
        "dynamics": compare(gn, "parametric", con, "parametric", p),
        "tails": compare(gt, "parametric", gn, "parametric", p),
        "asymmetry": compare(gj, "parametric", gt, "parametric", p),
        "conformal": compare(gj, "fixed", gj, "parametric", p),
        "adaptive": compare(gj, "aci_0.05", gj, "fixed", p),
        "conformal_n": compare(gn, "fixed", gn, "parametric", p),
        "score": compare(gj, "fixed", runs["gjr_t", "difference"], "fixed", p),
        "adaptive_constant": compare(con, "aci_0.05", con, "fixed", p),
        "constant_aci_vs_gjr": compare(con, "aci_0.05", gj, "fixed", p),
        "constant_agaci_vs_gjr": compare(con, "agaci", gj, "fixed", p),
        "total": compare(gj, "fixed", con, "fixed", p)} for p in ("full", "dev", "holdout")})

    # Placebo: the forecasts of each series in random order.
    rg, fake = np.random.default_rng(1), {}
    for t in NAMES:
        s = F[f"{t}|gjr_t|sigma"].copy()
        i = np.flatnonzero(~np.isnan(s))
        s[i] = s[rg.permutation(i)]
        fake[t] = s
    placebo = Run("gjr_t", sigma=fake)
    dump("placebo", {**placebo.table(), "vs_fixed": compare(placebo, "aci_0.05", main, "fixed")})

    # Coverage in crises, pooled over the series.
    crises = {}
    for c, (a, b) in CRISES.items():
        for name, r in (("gjr_t", main), ("constant", con)):
            for m in ("parametric", "fixed", "aci_0.005", "aci_0.05", "dtaci", "agaci"):
                e, w, l = [], [], []
                for t in NAMES:
                    k = (DATA[t].dates >= np.datetime64(a)) & (DATA[t].dates <= np.datetime64(b))
                    e += list(r.y[t][k] > r.u[t][m][k])
                    w += list(r.u[t][m][k] / r.u[t]["fixed"][k])
                    l += list(r.loss[t, m][k])
                crises[f"{c}|{name}|{m}"] = {"coverage": 1 - np.mean(e), "n": len(e),
                                             "rel_width": np.mean(w), "pinball": np.mean(l)}
    dump("crises", crises)

    # Length of the calibration window.
    dump("windows", {str(w): {**{m: x for m, x in r.table().items() if m in ("fixed", "aci_0.05")},
                              "fixed_vs_base": compare(r, "fixed", main, "fixed")}
                     for w in (125, 250, 500, 1250, 5000)
                     for r in [Run("gjr_t", cal=w, warm=min(w, 500))]})

    # Other targets.
    other = {}
    for key, kw in {"range": dict(target="range"), "tail5": dict(target="tail", alpha=0.05),
                    "tail1": dict(target="tail", alpha=0.01)}.items():
        for m in ("garch_n", "gjr_t", "constant"):
            r = Run(m, **kw)
            other[f"{key}|{m}"] = {p: {"stats": r.table(p), "compare": {
                k: compare(r, k, r, "fixed", p) for k in r.methods if k != "fixed"}}
                for p in ("full", "holdout")}
            if key != "range":
                other[f"{key}|{m}"]["full"]["fixed_vs_parametric"] = compare(r, "fixed", r, "parametric")
    dump("targets", other)

    # Direct tests of the aggregation against each step size, the best one included.
    cases = {"gjr": main, "garch_n": gn, "constant": con,
             "tail5": Run("gjr_t", target="tail", alpha=0.05),
             "tail1": Run("gjr_t", target="tail", alpha=0.01),
             "range": Run("gjr_t", target="range"),
             "range_constant": Run("constant", target="range")}
    duel = {}
    for c, r in cases.items():
        steps = [m for m in r.methods if m.startswith("aci_")]
        for p in ("full", "holdout"):
            tab = r.table(p)
            best = min(steps, key=lambda m: tab[m]["pinball"])
            duel[f"{c}|{p}"] = {
                "best": best, "coverage": tab["agaci"]["coverage"],
                "against": {m: compare(r, "agaci", r, m, p)
                            for m in (*steps, "fixed", "dtaci", "agaci_pos")},
                "wins": {m: int(sum(a["pinball"] < b["pinball"] for a, b in
                                    zip(r.stats[p, "agaci"], r.stats[p, m]))) for m in steps}}
        duel[f"{c}|weights"] = np.mean([r.extra[t]["weights"][DATA[t].dates >= START].mean(0)
                                        for t in NAMES], 0).tolist()
    dump("agaci", duel)

    # Weights of the aggregation, and how often a level leaves (1/(n+1), 1).
    W = {t: main.extra[t]["weights"][DATA[t].dates >= START] for t in NAMES}
    Wc = {t: con.extra[t]["weights"][DATA[t].dates >= START] for t in NAMES}
    L = {t: main.extra[t]["levels"][DATA[t].dates >= START] for t in NAMES}
    dump("aggregation", {
        "weights": np.mean([w.mean(0) for w in W.values()], 0).tolist(),
        "weights_constant": np.mean([w.mean(0) for w in Wc.values()], 0).tolist(),
        "capped": np.mean([(x < 1 / 1251).mean(0) for x in L.values()], 0).tolist(),
        "level_sd": np.mean([x.std(0) for x in L.values()], 0).tolist(),
        "level_max": np.max([x.max(0) for x in L.values()], 0).tolist()})

    # How much of the cost of ACI comes from days when the level asks for more than the largest score.
    floors = {}
    for f in (0.0, 0.005, 0.01, 0.02):
        d, hit = {}, []
        for t in NAMES:
            z = DATA[t]
            lv, sg, q = main.extra[t]["levels"][:, 5], F[f"{t}|gjr_t|sigma"], main.extra[t]["scores"]
            y, keep = main.y[t], z.dates >= START
            for k in np.flatnonzero(keep):
                w = q[max(k - 1250, 1000):k]
                j = int(np.ceil((len(w) + 1) * (1 - max(lv[k], f)) - 1e-9))
                b = sg[k] * np.partition(w, min(j, len(w)) - 1)[min(j, len(w)) - 1] if j >= 1 else 0.0
                d.setdefault(z.dates[k], []).append(ev.pinball(y[k], b, 0.9) - main.loss[t, "fixed"][k])
                hit.append(y[k] <= b)
        x = np.array([np.mean(v) for _, v in sorted(d.items())])
        base = np.mean(list(main.daily("fixed").values()))
        m, se, p = ev.hac(x)
        floors[str(f)] = {"diff": 100 * m / base, "se": 100 * se / base, "coverage": np.mean(hit)}
    dump("floors", floors)

    # Series kept for the figures.
    a, k = "^GSPC", DATA["^GSPC"].dates >= START
    np.savez_compressed(RES / "paths.npz", dates=DATA[a].dates[k], y=main.y[a][k],
                        **{f"gjr|{m}": main.u[a][m][k] for m in main.methods},
                        **{f"con|{m}": con.u[a][m][k] for m in con.methods},
                        **{f"placebo|{m}": placebo.u[a][m][k] for m in placebo.methods},
                        levels=main.extra[a]["levels"][k])
    dump("series", {t: {"stats": {m: main.stats["full", m][i] for m in main.methods},
                        "mean": DATA[t].r.mean(), "sd": DATA[t].r.std(),
                        "kurt": float(((DATA[t].r - DATA[t].r.mean()) ** 4).mean() / DATA[t].r.var() ** 2),
                        "min": DATA[t].r.min(), "max": DATA[t].r.max(), "n": int(k_.sum()),
                        "range": float(DATA[t].rng.mean())}
                    for i, t in enumerate(NAMES) for k_ in [DATA[t].dates >= START]})
