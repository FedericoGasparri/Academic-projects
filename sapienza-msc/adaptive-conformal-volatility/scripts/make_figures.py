"""Draws the figures of the paper from the stored results."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates                          # noqa: E402
import matplotlib.pyplot as plt                            # noqa: E402
import numpy as np                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acvol import theory                                   # noqa: E402
from acvol.evaluation import rolling_mean                  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ETAS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#9c9c9c",
    "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.titlelocation": "left"})


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def eta_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(ETAS, [f"{e:g}" for e in ETAS])
    ax.minorticks_off()
    ax.set_xlabel(r"Step size $\eta$")


P = np.load(RES / "paths.npz")
MAIN, COMP = load("main"), load("compare")


def local():
    """Rolling coverage of four bounds on the S&P 500."""
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.7), sharex=True, sharey=True)
    d = P["dates"][499:]
    band = 1.96 * theory.local_coverage_sd(0, 0.1, 500) * 100
    for ax, (k, c, t) in zip(axs.flat, (
            ("gjr|fixed", BLUE, "(a) GJR-$t$ forecast, fixed level"),
            ("gjr|aci_0.05", ORANGE, "(b) GJR-$t$ forecast, ACI"),
            ("con|aci_0.05", ORANGE, "(c) Constant forecast, ACI"),
            ("placebo|aci_0.05", ORANGE, "(d) Forecasts in random order, ACI"))):
        x = 100 * (1 - rolling_mean((P["y"] > P[k]).astype(float), 500))
        ax.axhspan(90 - band, 90 + band, color="#d9d9d9", alpha=0.6, lw=0)
        ax.axhline(90, color=INK, lw=0.8, ls=(0, (4, 3)))
        ax.plot(d, x, color=c, lw=1.2)
        ax.set_title(t)
        ax.set_ylim(84, 95)
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axs[:, 0]:
        ax.set_ylabel("Coverage, 500 days (%)")
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    save(fig, "local")


def closed_form():
    s, pl = load("simulation")["stable"], load("placebo")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    g = np.geomspace(0.0017, 0.12, 100)
    a.plot(g, 100 * theory.local_coverage_sd(g, 0.1, 500), color=INK, lw=1.2, label="Closed form")
    a.axhline(100 * theory.local_coverage_sd(0, 0.1, 500), color=MUTED, lw=0.9, ls=(0, (4, 3)))
    a.text(0.033, 1.42, "Independent errors", fontsize=8, color=MUTED)
    for v, c, m, lab in (
            ([s[f"true|aci_{e:g}"]["local_sd"] for e in ETAS], AQUA, "^", "Simulated, true volatility"),
            ([MAIN["gjr_t|ratio"]["full"][f"aci_{e:g}"]["local_sd"] for e in ETAS], BLUE, "o", "Data, GJR-$t$"),
            ([pl[f"aci_{e:g}"]["local_sd"] for e in ETAS], ORANGE, "s", "Data, random order")):
        a.plot(ETAS, 100 * np.array(v), ls="none", marker=m, ms=5, color=c, mec="white", mew=0.6, label=lab)
    a.set(title="(a) Local coverage", ylabel="Standard deviation (points)", ylim=(0, 4.3))
    a.legend(loc="upper right")
    b.plot(g, 100 * theory.level_sd(g, 0.1), color=INK, lw=1.2, label="Closed form")
    b.plot(ETAS, [100 * s[f"true|aci_{e:g}"]["conditional_rmse"] for e in ETAS], ls="none",
           marker="^", ms=5, color=AQUA, mec="white", mew=0.6, label="Simulated, true volatility")
    b.axhline(100 * s["true|fixed"]["conditional_rmse"], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    b.text(0.0018, 100 * s["true|fixed"]["conditional_rmse"] - 0.12, "Fixed level, simulated",
           fontsize=8, color=MUTED, va="top")
    b.set(title="(b) Conditional coverage", ylabel="Root mean square error (points)", ylim=(0, 7.5))
    b.legend(loc="upper left")
    for ax in (a, b):
        eta_axis(ax)
    fig.tight_layout(w_pad=1.5)
    save(fig, "closed_form")


def ladder():
    L = load("ladder")
    rows = (("dynamics", "Volatility dynamics\n(constant to GARCH)"), ("asymmetry", "Asymmetry\n(GARCH-$t$ to GJR-$t$)"),
            ("tails", "Heavy tails\n(normal to Student-$t$)"), ("conformal", "Conformal calibration\n(GJR-$t$)"),
            ("adaptive_dtaci", "Adaptive level, DtACI"), ("adaptive_005", r"Adaptive level, ACI $\eta=0.005$"),
            ("adaptive", r"Adaptive level, ACI $\eta=0.05$"))
    g = COMP["gjr_t|ratio"]
    for p in ("full", "holdout"):
        L[p]["adaptive_dtaci"], L[p]["adaptive_005"] = g[p]["dtaci"], g[p]["aci_0.005"]
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for i, (k, _) in enumerate(rows):
        for p, dy, face in (("full", -0.14, BLUE), ("holdout", 0.18, "white")):
            x = L[p][k]
            ax.errorbar(x["diff"], i + dy, xerr=1.96 * x["se"], fmt="o", ms=4.5, color=BLUE, mfc=face,
                        mec=BLUE, lw=1.1, label={"full": "2006\u20132026", "holdout": "2024\u20132026"}[p] if i == 0 else None)
        x = L["full"][k]
        ax.text(27.5, i, f"{x['diff']:+.1f}".replace("-", "\u2212"), va="center", ha="right", fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(-28, 28), xlabel="Change in quantile score (%). Negative values are improvements")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left")
    save(fig, "ladder")


def steps():
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for ax, (m, t, lim) in zip(axs, (("gjr_t|ratio", "(a) GJR-$t$ forecast", (-8, 42)),
                                     ("constant|ratio", "(b) Constant forecast", (-28, 38)))):
        for p, c, mk, lab, sh in (("full", BLUE, "o", "2006\u20132026", 0.96), ("holdout", ORANGE, "s", "2024\u20132026", 1.04)):
            x = [COMP[m][p][f"aci_{e:g}"] for e in ETAS]
            ax.errorbar(np.array(ETAS) * sh, [v["diff"] for v in x], yerr=[1.96 * v["se"] for v in x],
                        color=c, marker=mk, ms=4, lw=1.3, elinewidth=0.9, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set(title=t, ylim=lim)
        eta_axis(ax)
    axs[0].set_ylabel("Quantile score against\nfixed level (%)")
    axs[0].legend(loc="upper left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "steps")


def quintiles():
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
    for ax, (m, t) in zip(axs, (("gjr_t|ratio", "(a) GJR-$t$ forecast"), ("constant|ratio", "(b) Constant forecast"))):
        for k, c, mk, lab in (("fixed", BLUE, "o", "Fixed level"), ("aci_0.005", AQUA, "^", r"ACI, $\eta=0.005$"),
                              ("aci_0.05", ORANGE, "s", r"ACI, $\eta=0.05$")):
            ax.plot(range(1, 6), 100 * np.array(MAIN[m]["full"][k]["quintiles"]), color=c, marker=mk, ms=4.5, lw=1.4, label=lab)
        ax.axhline(90, color=INK, lw=0.8, ls=(0, (4, 3)))
        ax.set(title=t, xlabel="Volatility over the previous 22 days (quintile)", ylim=(76, 96))
        ax.set_xticks(range(1, 6), ["1 (calm)", "2", "3", "4", "5"])
    axs[0].set_ylabel("Coverage (%)")
    axs[0].legend(loc="lower right")
    fig.tight_layout(w_pad=1.2)
    save(fig, "quintiles")


def crisis():
    d = P["dates"]
    k = (d >= np.datetime64("2020-02-03")) & (d <= np.datetime64("2020-07-31"))
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.bar(d[k], P["y"][k], width=0.9, color="#bdbdbd", label="Absolute return")
    ax.plot(d[k], P["gjr|fixed"][k], color=BLUE, lw=1.4, label="GJR-$t$, fixed level")
    ax.plot(d[k], P["gjr|aci_0.05"][k], color=ORANGE, lw=1.4, label=r"GJR-$t$, ACI, $\eta=0.05$")
    ax.set(ylabel="S&P 500 (% per day)", ylim=(0, None))
    ax.grid(axis="x", visible=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper right")
    save(fig, "crisis")


def weights():
    """Average weight that AgACI gives to each step size."""
    d = load("agaci")
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
    for ax, (k, t) in zip(axs, (("gjr", "(a) GJR-$t$, 90% bound"), ("tail1", "(b) GJR-$t$, 99% loss"),
                                ("constant", "(c) Constant, 90% bound"))):
        w = 100 * np.array(d[f"{k}|weights"])
        ax.bar(range(7), w, width=0.72, color=BLUE)
        for i, v in enumerate(w):
            ax.text(i, v + 1.2, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_xticks(range(7), ["0", ".002", ".005", ".01", ".02", ".05", ".1"], fontsize=7.5)
        ax.set(title=t, xlabel=r"Step size $\eta$", ylim=(0, 68))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Average weight (%)")
    fig.tight_layout(w_pad=0.8)
    save(fig, "weights")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (local, closed_form, ladder, steps, quintiles, crisis, weights):
        f()
