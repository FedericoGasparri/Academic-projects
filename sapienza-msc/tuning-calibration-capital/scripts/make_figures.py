"""Draws the figures of the paper from the stored results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from common import ROOT, load                                          # noqa: E402

from pdcap import capital as cap                                       # noqa: E402

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#9c9c9c",
    "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def formula():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"wspace": 0.28})
    p = np.linspace(0.001, 0.999, 800)
    k, el = 100 * cap.unexpected_loss(p), 100 * cap.LGD * p
    a.plot(100 * p, k, color=BLUE)
    a.plot(100 * p, el, color=ORANGE)
    a.text(99, 13.2, "Unexpected loss $K$", ha="right", va="bottom", fontsize=8)
    a.text(66, 37, "Expected loss", ha="right", fontsize=8)
    pk = cap.peak_pd()
    a.plot(100 * pk, 100 * cap.unexpected_loss(pk), "o", ms=5, color=BLUE, mec="white")
    a.annotate(f"peak at {100 * pk:.0f}%", (100 * pk, 100 * cap.unexpected_loss(pk)), xytext=(100 * pk, 4),
               ha="center", fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    a.set(xlabel="PD (%)", ylabel="% of exposure", xlim=(0, 100), ylim=(0, 50))
    a.set_title("(a) The two components", loc="left")
    c = load("confidence")
    s, r = np.array(c["slope"]), 100 * (np.array(c["relative"]) - 1)
    b.axhline(0, color="#9c9c9c", lw=0.7)
    b.axvline(1, color="#9c9c9c", lw=0.7, ls=(0, (4, 3)))
    b.plot(s, r, color=BLUE)
    b.text(0.97, 13, "PDs too\nspread out", fontsize=8, color=MUTED, ha="right", va="center")
    b.text(1.03, -22, "PDs too\ncompressed", fontsize=8, color=MUTED, ha="left", va="center")
    b.set(xlabel="Calibration slope", ylabel="Change in $K$ (%)")
    b.set_title("(b) Miscalibration at a fixed average PD", loc="left")
    save(fig, "formula")


def tuning():
    t = load("tuning")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"wspace": 0.38})
    cv, te = np.array(t["cv"]), np.array(t["test"])
    a.scatter(cv, te, s=7, color=BLUE, alpha=0.35, lw=0)
    for i, c, lab, d in ((t["default"], ORANGE, "Default", (8, -2)), (t["best"], INK, "Grid winner", (-14, 7))):
        a.plot(cv[i], te[i], "o", ms=6, color=c, mec="white")
        a.annotate(lab, (cv[i], te[i]), xytext=d, textcoords="offset points", fontsize=8,
                   ha="left" if d[0] > 0 else "right")
    a.set(xlabel="Cross-validated AUC", ylabel="Test AUC", ylim=(None, 0.775))
    a.set_title("(a) The 576 grid points", loc="left")
    n = np.arange(1, 101)
    for k, c, lab in (("rs", BLUE, "Random search"), ("tpe", ORANGE, "Bayesian (TPE)")):
        q = np.array(t[f"{k}_cv"])
        b.fill_between(n, q[0], q[2], color=c, alpha=0.15, lw=0)
        b.plot(n, t[f"{k}_cv_mean"], color=c, label=lab)
    b.axhline(t["cv_best"], color=INK, lw=0.8, ls=(0, (4, 3)))
    b.text(100, t["cv_best"] + 0.0001, "Full grid", ha="right", va="bottom", fontsize=8)
    b.set(xlabel="Configurations evaluated", ylabel="Best cross-validated AUC", xscale="log",
          ylim=(t["cv_best"] - 0.011, t["cv_best"] + 0.0012))
    b.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    b.minorticks_off()
    b.legend(loc="lower right")
    b.set_title("(b) Value of each extra trial", loc="left")
    save(fig, "tuning")


def reliability():
    r = load("reliability")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, series, title in (
            (a, (("rf_tuned|raw", ORANGE, "Balanced sample"), ("rf_tuned|prior", AQUA, "Balanced, prior corrected"),
                 ("rf_tuned|iso", BLUE, "Full sample, isotonic")), "(a) Tuned forest"),
            (b, (("rf_default|full", ORANGE, "Default forest"), ("rf_tuned|full", AQUA, "Tuned forest"),
                 ("rf_tuned|iso", BLUE, "Tuned, isotonic")), "(b) Full training sample")):
        ax.plot([0, 100], [0, 100], color="#9c9c9c", lw=0.8, ls=(0, (4, 3)))
        for k, c, lab in series:
            v = 100 * np.array(r[k])
            ax.plot(v[:, 0], v[:, 1], "o-", color=c, ms=3.5, lw=1.2, mec="white", mew=0.4, label=lab)
        ax.set(xlabel="Predicted PD (%)", xlim=(0, 90), ylim=(0, 90))
        ax.legend(loc="upper left")
        ax.set_title(title, loc="left")
    a.set_ylabel("Observed default rate (%)")
    save(fig, "reliability")


def flip():
    e = load("models")["effects"]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 1.95), sharey=True, gridspec_kw={"wspace": 0.1})
    labs = [("tuning_bal", "Balanced, no correction"), ("tuning_prior", "Balanced, prior corrected"),
            ("tuning_full", "Full sample"), ("tuning_iso", "Full sample, isotonic")]
    for ax, m, title in ((axs[0], "UL_rel", "(a) Capital requirement $K$"), (axs[1], "EL_rel", "(b) Expected loss")):
        ax.axvline(0, color="#9c9c9c", lw=0.8)
        for i, (k, _) in enumerate(labs):
            v = e[k][m]
            c = BLUE if k == "tuning_iso" else ORANGE
            ax.plot([100 * v["lo"], 100 * v["hi"]], [i, i], color=c, lw=1.6, solid_capstyle="round")
            ax.plot(100 * v["mean"], i, "o", ms=6, color=c, mec="white")
            ax.annotate(f"{100 * v['mean']:+.1f}".replace("-", "\u2212"), (100 * v["mean"], i), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Tuned against default forest (%)")
        ax.set_ylim(3.6, -0.7)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(4), [x for _, x in labs])
    axs[0].tick_params(axis="y", colors=INK, length=0)
    axs[1].tick_params(axis="y", length=0)
    save(fig, "flip")


def ranking():
    e = load("models")["effects"]
    labs = [("balance", "Balanced sample, no correction"), ("nomodel", "One average PD for all"),
            ("untuned", "Default hyperparameters"), ("iso", "Isotonic calibration"), ("gbm", "Gradient boosting"),
            ("logit", "Logistic regression"), ("prior", "Balanced sample, prior corrected")]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, m, title, xl in ((axs[0], "EL_rel", "(a) Expected loss", (-22, 145)), (axs[1], "UL_rel", "(b) Capital requirement $K$", (-22, 40))):
        ax.axvline(0, color="#9c9c9c", lw=0.8)
        for i, (k, _) in enumerate(labs):
            v = 100 * e[k][m]["mean"]
            ax.barh(i, v, height=0.55, color=BLUE)
            ax.annotate(f"{v:+.1f}".replace("-", "\u2212"), (v, i), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=8)
        ax.set(xlim=xl, ylim=(len(labs) - 0.5, -0.5), xlabel="Change from the reference (%)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(labs)), [x for _, x in labs])
    axs[0].tick_params(axis="y", colors=INK, length=0)
    axs[1].tick_params(axis="y", length=0)
    save(fig, "ranking")


def rates():
    s = load("prior_shift")
    x = np.array([100 * r["rate"] for r in s])

    def rel(a, b, j):
        return np.array([100 * (r[a][j] / r[b][j] - 1) for r in s])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"wspace": 0.28})
    a.axhline(0, color="#9c9c9c", lw=0.8)
    for k, c, lab in (("full", ORANGE, "Full sample, no calibration"), ("iso", BLUE, "Isotonic calibration")):
        a.plot(x, rel(f"rf_tuned|{k}", f"rf_default|{k}", 1), "o-", ms=4, color=c, mec="white", label=lab)
    a.set(xscale="log", xlabel="Portfolio default rate (%)", ylabel="Effect of tuning on $K$ (%)")
    a.legend(loc="best")
    a.set_title("(a) Tuning", loc="left")
    for j, c, lab in ((0, ORANGE, "Expected loss"), (1, BLUE, "Capital requirement $K$")):
        b.plot(x, [r["rf_tuned|raw"][j] / r["rf_tuned|iso"][j] for r in s], "o-", ms=4, color=c, mec="white", label=lab)
    b.set(xscale="log", yscale="log", xlabel="Portfolio default rate (%)", ylabel="Ratio to calibrated model")
    b.set_yticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    b.legend(loc="upper right")
    b.set_title("(b) Balanced sample without correction", loc="left")
    for ax in (a, b):
        ax.set_xticks([1, 2, 5, 10, 20, 30], ["1", "2", "5", "10", "20", "30"])
        ax.minorticks_off()
    save(fig, "rates")


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["formula", "tuning", "reliability", "flip", "ranking", "rates"]
    for n in names:
        globals()[n]()
