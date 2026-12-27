"""
Commerzbank Efficiency Growth Index Certificate - ISIN DE000CZ37TL7
MAFINRISK - Derivatives, A.Y. 2026/27 - Group assignment

Group: Federico Gasparri, Thomas Chastaing, Roberto Russo, Andrei Sadchikov

This script reproduces, from the raw data supplied with the assignment,
every number shown in the Excel workbook and in the report, and draws the
figures used in the report. The Excel workbook remains the reference model:
the script is a second, independent implementation of the same rules and
is the source of the Monte Carlo results and of the figures.

    python certificate_analysis.py [Groupwork_data_students.xlsx] [--paths 20000]

Outputs (created next to the script):
    figures/figure1_*.pdf / .png ... figure6_*.pdf / .png
    results.json                  key results, used to cross-check the workbook
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
from scipy import integrate, optimize, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

# ----------------------------------------------------------------------------
# Contract terms (Final Terms dated 14 April 2014) and model assumptions
# ----------------------------------------------------------------------------
INDEX_START = pd.Timestamp("2014-04-14")       # Index Commencement Date
STRIKE_DATES = [pd.Timestamp(d) for d in ("2014-04-22", "2014-04-23", "2014-04-25")]
ISSUE_DATE = pd.Timestamp("2014-04-25")
FINAL_FIXING = pd.Timestamp("2018-04-20")      # Valuation Date / Final Calculation Date
PAYMENT_DATE = pd.Timestamp("2018-04-25")      # Maturity Date

CA = 1000.0                 # Calculation Amount (EUR)
ISSUE_PRICE = 90.0          # EUR per certificate
N_CERTIFICATES = 30_000
FEE = 0.011                 # (1 - 1.1%)^4 factor in the settlement formula
FEE_YEARS = 4
A_FACTOR = (1 - FEE) ** FEE_YEARS

TARGET_VOL = 0.06
MAX_W = 1.50
VOL_WINDOW = 20             # n
ANNUAL_DAYS = 252           # d
SCALING = 20                # m
LAG = 2
CASH_DAYCOUNT = 360         # conv
PROTECTION_FEE = 0.0

BASE_VOL = 0.06             # pricing volatility, base case (see report, section 4.2)
DAYCOUNT_OPTION = 365.0
ISSUER_SPREAD = 0.01        # assumed Commerzbank senior spread for the credit adjustment
ROLLING_WINDOW = 126        # realised-volatility mark: 6 months of index returns
ROLLING_MIN_OBS = 40

DAILY_NAV_START = pd.Timestamp("2013-12-12")   # first NAV of the daily series
SEED = 20140425

# ----------------------------------------------------------------------------
# Visual identity shared with the report and the workbook charts:
# black and greys, one dark-red accent for the key points
# ----------------------------------------------------------------------------
INK = "#1A1A1A"
DARK = "#4D4D4D"
MID = "#8C8C8C"
LIGHT = "#D0D0D0"
ACCENT = "#8B1E1E"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "TeX Gyre Pagella",
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre Pagella",
        "mathtext.it": "TeX Gyre Pagella:italic",
        "mathtext.cal": "TeX Gyre Pagella",
        "mathtext.sf": "TeX Gyre Pagella",
        "mathtext.bf": "TeX Gyre Pagella:bold",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.2,
        "pdf.fonttype": 3,
        "axes.axisbelow": True,
    })


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
SHEETS = {
    "fund": "LU0622616760",
    "eur1m": "Eur_1M", "eur3m": "Eur_3M", "eur6m": "Eur_6M", "eur12m": "Eur_12M",
    "sw2": "Swap(vs6M)_2Y", "sw3": "Swap(vs6M)_3Y", "sw5": "Swap(vs6M)_5Y",
}


def read_series(wb, sheet: str) -> pd.Series:
    ws = wb[sheet]
    start = next(r for r in range(1, 20) if ws.cell(r, 1).value == "Date") + 1
    rows = [(ws.cell(r, 1).value, ws.cell(r, 2).value) for r in range(start, ws.max_row + 1)]
    # Days without a published NAV ("#N/A N/A", Luxembourg holidays) are not
    # Fund Business Days and therefore not Index Calculation Dates.
    rows = [(pd.Timestamp(d), float(v)) for d, v in rows if d is not None and isinstance(v, (int, float))]
    return pd.Series(dict(rows)).sort_index()


def load_data(path: Path) -> dict[str, pd.Series]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=False)
    data = {k: read_series(wb, s) for k, s in SHEETS.items()}
    for k in data:
        if k != "fund":
            data[k] = data[k] / 100.0          # quotes are in percent
    return data


# ----------------------------------------------------------------------------
# 1. Index reconstruction
# ----------------------------------------------------------------------------
def build_index(fund: pd.Series, eur1m: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"nav": fund})
    df["days"] = df.index.to_series().diff().dt.days
    df["ret"] = df["nav"].pct_change()
    df["logret"] = np.log(df["nav"]).diff()

    n = len(df)
    lr = df["logret"].to_numpy()
    rv = np.full(n, np.nan)
    w = np.full(n, np.nan)
    i0 = df.index.get_loc(INDEX_START)
    for i in range(i0, n):
        win = lr[i - LAG - VOL_WINDOW + 1: i - LAG + 1]          # returns t-21 ... t-2
        rv[i] = math.sqrt(ANNUAL_DAYS / SCALING) * math.sqrt(
            np.sum(win ** 2) - np.sum(win) ** 2 / VOL_WINDOW)
        w[i] = min(MAX_W, TARGET_VOL / rv[i])
    df["rv"] = rv
    df["w"] = w

    # Reference rate: 1M Euribor fixed one business day before the calculation date
    fix_dates = eur1m.index.to_numpy()
    pos = np.searchsorted(fix_dates, df.index.to_numpy(), side="left") - 1
    df["euribor"] = np.where(pos >= 0, eur1m.to_numpy()[np.clip(pos, 0, None)], np.nan)
    df.loc[df.index < eur1m.index[0] + pd.Timedelta(days=1), "euribor"] = np.nan

    idx = np.full(n, np.nan)
    idx[i0] = 100.0
    ret = df["ret"].to_numpy()
    days = df["days"].to_numpy()
    eur = df["euribor"].to_numpy()
    for i in range(i0 + 1, n):
        idx[i] = idx[i - 1] * (1 + w[i - 1] * ret[i]
                               + (1 - w[i - 1]) * eur[i - 1] * days[i] / CASH_DAYCOUNT
                               - PROTECTION_FEE * days[i] / CASH_DAYCOUNT)
    df["index"] = idx
    df["idx_logret"] = np.log(df["index"]).diff()
    df["idx_rv20"] = df["idx_logret"].rolling(20).std(ddof=0) * math.sqrt(ANNUAL_DAYS)
    return df


# ----------------------------------------------------------------------------
# 2. Term structure: bootstrapped zero curve (continuous, ACT/365)
# ----------------------------------------------------------------------------
PILLARS = np.array([1 / 12, 3 / 12, 6 / 12, 1.0, 2.0, 3.0, 4.0, 5.0])


@dataclass
class Curve:
    date: pd.Timestamp
    quotes: dict
    zeros: np.ndarray

    def zero(self, t: float) -> float:
        if t <= PILLARS[0]:
            return float(self.zeros[0])
        if t >= PILLARS[-1]:
            return float(self.zeros[-1])
        return float(np.interp(t, PILLARS, self.zeros))

    def df(self, t: float) -> float:
        return math.exp(-self.zero(t) * t)

    def quoted_rate(self, t: float) -> float:
        """Linear interpolation of the raw quotes (used only as a comparison)."""
        q = self.quotes
        pts = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5])
        val = np.array([q["eur1m"], q["eur3m"], q["eur6m"], q["eur12m"], q["sw2"], q["sw3"], q["sw5"]])
        return float(np.interp(t, pts, val))


def build_curve(data: dict, date: pd.Timestamp) -> Curve:
    q = {k: float(data[k].loc[date]) for k in ("eur1m", "eur3m", "eur6m", "eur12m", "sw2", "sw3", "sw5")}
    z = []
    for key, t in zip(("eur1m", "eur3m", "eur6m", "eur12m"), PILLARS[:4]):
        z.append(math.log(1 + q[key] * t * 365 / 360) / t)       # simple ACT/360 -> continuous
    dfs = {1: 1 / (1 + q["eur12m"] * 365 / 360)}
    par = {2: q["sw2"], 3: q["sw3"], 4: 0.5 * (q["sw3"] + q["sw5"]), 5: q["sw5"]}
    for n in (2, 3, 4, 5):                                       # annual fixed leg, 30/360
        dfs[n] = (1 - par[n] * sum(dfs[i] for i in range(1, n))) / (1 + par[n])
        z.append(-math.log(dfs[n]) / n)
    return Curve(date, q, np.array(z))


# ----------------------------------------------------------------------------
# 3. Certificate pricing (Black-Scholes on the index)
# ----------------------------------------------------------------------------
@dataclass
class Price:
    value: float
    call: float
    d1: float
    d2: float
    delta: float
    vega: float


def certificate_bs(S, K, t_fix, t_pay, r_fix, r_pay, sigma, a=A_FACTOR) -> Price:
    k_eff = K / a
    part = CA * a / K
    lag_df = math.exp(-r_pay * t_pay + r_fix * t_fix)           # fixing -> payment
    if t_fix <= 0:
        payoff = CA * max(0.0, S / K * a - 1)
        return Price(payoff * lag_df, max(0.0, S - k_eff), np.nan, np.nan,
                     part * lag_df * (S > k_eff), 0.0)
    sq = sigma * math.sqrt(t_fix)
    d1 = (math.log(S / k_eff) + (r_fix + 0.5 * sigma ** 2) * t_fix) / sq
    d2 = d1 - sq
    call = S * stats.norm.cdf(d1) - k_eff * math.exp(-r_fix * t_fix) * stats.norm.cdf(d2)
    value = part * call * lag_df
    delta = part * stats.norm.cdf(d1) * lag_df
    vega = part * S * stats.norm.pdf(d1) * math.sqrt(t_fix) * 0.01 * lag_df
    return Price(value, call, d1, d2, delta, vega)


def valuation_dates(index: pd.DataFrame) -> list[tuple[pd.Timestamp, str]]:
    life = index.loc[ISSUE_DATE:FINAL_FIXING]
    month_ends = life.groupby(life.index.to_period("M")).tail(1).index
    month_ends = [d for d in month_ends if ISSUE_DATE < d < pd.Timestamp("2018-04-01")]
    return ([(ISSUE_DATE, "Issue")] + [(d, "Month end") for d in month_ends]
            + [(FINAL_FIXING, "Final fixing"), (PAYMENT_DATE, "Payment")])


def run_valuation(index, data, strike, vol_exante) -> pd.DataFrame:
    rows = []
    lr = index["idx_logret"]
    for d, kind in valuation_dates(index):
        curve = build_curve(data, d)
        S = index.loc[min(d, FINAL_FIXING), "index"]
        t_fix = max(0.0, (FINAL_FIXING - d).days / DAYCOUNT_OPTION)
        t_pay = max(0.0, (PAYMENT_DATE - d).days / DAYCOUNT_OPTION)
        r_fix = curve.zero(t_fix) if t_fix > 0 else 0.0
        r_pay = curve.zero(t_pay) if t_pay > 0 else 0.0
        base = certificate_bs(S, strike, t_fix, t_pay, r_fix, r_pay, BASE_VOL)
        hist = lr.loc[INDEX_START + pd.Timedelta(days=1):min(d, FINAL_FIXING)].dropna()
        hist = hist.iloc[-ROLLING_WINDOW:]
        sig_mark = hist.std(ddof=1) * math.sqrt(ANNUAL_DAYS) if len(hist) >= ROLLING_MIN_OBS else vol_exante
        mark = certificate_bs(S, strike, t_fix, t_pay, r_fix, r_pay, sig_mark)
        fwd = S * math.exp(r_fix * t_fix)                         # risk-neutral forward of the index
        intrinsic = CA * max(0.0, fwd / strike * A_FACTOR - 1) * math.exp(-r_pay * t_pay)
        if kind == "Payment":                                     # Final Terms §3: rounded to EUR 0.01
            settle = round(CA * max(0.0, S / strike * A_FACTOR - 1) + 1e-9, 2)
            base.value = mark.value = intrinsic = settle
        rows.append(dict(date=d, type=kind, index=S, t_fix=t_fix, t_pay=t_pay,
                         r_fix=r_fix, r_pay=r_pay, r_quoted=curve.quoted_rate(t_fix) if t_fix > 0 else 0.0,
                         value=base.value, d1=base.d1, d2=base.d2, call=base.call,
                         delta=base.delta, vega=base.vega, intrinsic=intrinsic,
                         vol_mark=sig_mark, value_mark=mark.value))
    return pd.DataFrame(rows).set_index("date")


# ----------------------------------------------------------------------------
# 4. Volatility evidence and return diagnostics
# ----------------------------------------------------------------------------
def volatility_evidence(index: pd.DataFrame) -> dict:
    f = index
    weekly = f.loc[(f.index <= DAILY_NAV_START - pd.Timedelta(days=1)) & (f["days"] >= 5), "logret"].dropna()
    daily = f.loc[DAILY_NAV_START:ISSUE_DATE, "logret"].dropna()
    life_idx = f.loc[INDEX_START + pd.Timedelta(days=1):FINAL_FIXING, "idx_logret"]
    life_fund = f.loc[INDEX_START + pd.Timedelta(days=1):FINAL_FIXING, "logret"]
    w_life = f.loc[INDEX_START:FINAL_FIXING, "w"]
    out = {
        "fund_vol_weekly": weekly.std(ddof=1) * math.sqrt(52), "n_weekly": len(weekly),
        "fund_vol_daily_preissue": daily.std(ddof=1) * math.sqrt(252), "n_daily": len(daily),
        "index_vol_life": life_idx.std(ddof=1) * math.sqrt(252),
        "fund_vol_life": life_fund.std(ddof=1) * math.sqrt(252),
        "share_at_cap": float((w_life >= MAX_W - 1e-12).mean()),
        "days_below_100": int((w_life < 1).sum()),
        "avg_w": float(w_life.mean()), "min_w": float(w_life.min()),
        "max_idx_rv20": float(f.loc[INDEX_START:FINAL_FIXING, "idx_rv20"].max()),
        "by_year": {},
    }
    out["vol_exante_weekly"] = min(TARGET_VOL, MAX_W * out["fund_vol_weekly"])
    out["vol_exante_daily"] = min(TARGET_VOL, MAX_W * out["fund_vol_daily_preissue"])
    for y in range(2014, 2019):
        sl = slice(max(INDEX_START + pd.Timedelta(days=1), pd.Timestamp(f"{y}-01-01")),
                   min(FINAL_FIXING, pd.Timestamp(f"{y}-12-31")))
        out["by_year"][y] = dict(
            index_vol=f.loc[sl, "idx_logret"].std(ddof=1) * math.sqrt(252),
            fund_vol=f.loc[sl, "logret"].std(ddof=1) * math.sqrt(252),
            avg_w=float(f.loc[sl, "w"].mean()))
    return out


def return_diagnostics(x: pd.Series) -> dict:
    x = x.dropna().to_numpy()
    n = len(x)
    sk = stats.skew(x, bias=False)
    ku = stats.kurtosis(x, bias=False)
    jb = n / 6 * (sk ** 2 + ku ** 2 / 4)
    return dict(n=n, mean_ann=x.mean() * 252, vol_ann=x.std(ddof=1) * math.sqrt(252),
                skew=sk, exkurt=ku, jb=jb, jb_p=stats.chi2.sf(jb, 2),
                ac1=np.corrcoef(x[1:], x[:-1])[0, 1], min=x.min(), max=x.max())


# ----------------------------------------------------------------------------
# 5. Monte Carlo of the volatility-control rule
# ----------------------------------------------------------------------------
def monte_carlo(index, strike, r, r_pay, t_pay, sigma_fund, n_paths, rng, dist="normal", nu=4):
    life = index.loc[ISSUE_DATE:FINAL_FIXING]
    gaps = life["days"].to_numpy()[1:]
    n_steps = len(gaps)
    hist = index.loc[:ISSUE_DATE, "logret"].to_numpy()[-(VOL_WINDOW + LAG):]
    w0 = float(index.loc[ISSUE_DATE, "w"])
    s0 = float(index.loc[ISSUE_DATE, "index"])
    h = sigma_fund / math.sqrt(ANNUAL_DAYS)
    if dist == "normal":
        conv = 0.5 * h ** 2
    else:  # log E[exp(h*eps)] for a unit-variance Student-t
        scale = math.sqrt((nu - 2) / nu)
        f = lambda e: math.exp(h * e * scale) * stats.t.pdf(e, nu)
        conv = math.log(integrate.quad(f, -60, 60, limit=200)[0])

    m = VOL_WINDOW + LAG
    ring = np.tile(hist, (n_paths, 1))         # fund log returns t-21 ... t, oldest first
    p = 0                                      # position of the oldest return in the ring
    s1 = ring[:, :VOL_WINDOW].sum(1)           # running sums over returns t-21 ... t-2
    s2 = (ring[:, :VOL_WINDOW] ** 2).sum(1)
    level = np.full(n_paths, s0)
    w = np.full(n_paths, w0)
    sum_l = np.zeros(n_paths)
    sum_l2 = np.zeros(n_paths)
    for j in range(n_steps):
        if dist == "normal":
            eps = rng.standard_normal(n_paths)
        else:
            eps = rng.standard_t(nu, n_paths) * math.sqrt((nu - 2) / nu)
        lr = r * gaps[j] / 365 - conv + h * eps
        new = level * (1 + w * np.expm1(lr) + (1 - w) * math.expm1(r * gaps[j] / 365))
        step = np.log(new / level)
        sum_l += step
        sum_l2 += step ** 2
        level = new
        leaving = ring[:, p]
        entering = ring[:, (p + VOL_WINDOW) % m]
        s1 += entering - leaving
        s2 += entering ** 2 - leaving ** 2
        ring[:, p] = lr
        p = (p + 1) % m
        rv = np.sqrt(ANNUAL_DAYS / SCALING * np.maximum(s2 - s1 ** 2 / VOL_WINDOW, 1e-16))
        w = np.minimum(MAX_W, TARGET_VOL / rv)
    payoff = CA * np.maximum(0.0, level / strike * A_FACTOR - 1)
    disc = math.exp(-r_pay * t_pay)
    pv = payoff * disc
    path_vol = np.sqrt((sum_l2 - sum_l ** 2 / n_steps) / (n_steps - 1) * ANNUAL_DAYS)
    return dict(sigma_fund=sigma_fund, dist=dist, value=pv.mean(), se=pv.std(ddof=1) / math.sqrt(n_paths),
                vol_mean=path_vol.mean(), vol_p05=np.percentile(path_vol, 5), vol_p95=np.percentile(path_vol, 95),
                p_positive=float((payoff > 0).mean()), p_profit=float((payoff > ISSUE_PRICE).mean()),
                path_vol=path_vol)


# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------
def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_xlim(pd.Timestamp("2014-04-01"), pd.Timestamp("2018-05-15"))


def _legend_below(ax, ncol=2, y=-0.17):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=2.4,
              columnspacing=2.0)


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def make_figures(out, index, val, strike, vol_ev, sens, decomposition):
    """The six figures of the report, numbered as in the report and in the workbook (sheet Charts)."""
    out.mkdir(exist_ok=True)
    life = index.loc[INDEX_START:FINAL_FIXING]
    k_eff = strike / A_FACTOR
    breakeven = k_eff * (1 + ISSUE_PRICE / CA)
    iv = sens["implied_vol"]

    # Figure 1 - payoff at maturity
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    x = np.linspace(90, 135, 400)
    pay = CA * np.maximum(0, x / strike * A_FACTOR - 1)
    final = life["index"].iloc[-1]
    settle = CA * (final / strike * A_FACTOR - 1)
    ax.plot(x, pay, color=INK, lw=1.4, label="Settlement amount at maturity")
    ax.axhline(ISSUE_PRICE, color=MID, ls="--", lw=0.9, label="Issue price (EUR 90)")
    for lvl in (k_eff, breakeven):
        ax.axvline(lvl, color=MID, ls=":", lw=0.9)
    ax.scatter([final], [settle], color=ACCENT, zorder=5, s=18,
               label=f"Realised: index {final:.2f}, EUR {settle:.2f}")
    ax.text(k_eff + 0.4, 12, f"$K^*$ = {k_eff:.2f}", ha="left", fontsize=8.5, color=INK)
    ax.text(breakeven + 0.4, 12, f"break-even {breakeven:.2f}", ha="left", fontsize=8.5, color=INK)
    ax.set_xlabel("Final index level")
    ax.set_ylabel("EUR per certificate")
    ax.set_xlim(90, 135)
    ax.set_ylim(-5, 300)
    ax.legend(loc="upper left")
    _save(fig, out, "figure1_payoff")

    # Figure 2 - index against fund
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    fund_rebased = life["nav"] / life["nav"].iloc[0] * 100
    ax.plot(life.index, life["index"], color=INK, lw=1.2, label="Efficiency Growth Index (reconstructed)")
    ax.plot(life.index, fund_rebased, color=MID, lw=1.0, label="Euro Global Bond fund NAV (rebased)")
    ax.axhline(breakeven, color=INK, lw=0.8, ls=":", label=f"Break-even level {breakeven:.2f}")
    ax.axhline(k_eff, color=DARK, lw=0.8, ls="--", label=f"Effective strike {k_eff:.2f}")
    ax.set_ylabel("Index points (14 Apr 2014 = 100)")
    _date_axis(ax)
    _legend_below(ax, 2, -0.12)
    ax.set_ylim(95, 135)
    _save(fig, out, "figure2_index_vs_fund")

    # Figure 3 - volatility control
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 3.7), sharex=True, gridspec_kw=dict(hspace=0.18))
    a1.plot(life.index, life["rv"], color=INK, lw=0.9, label="Fund realised volatility (20 days, lag 2)")
    a1.axhline(TARGET_VOL, color=DARK, ls="--", lw=0.8, label="6% target")
    a1.axhline(TARGET_VOL / MAX_W, color=MID, ls=":", lw=0.9, label="4% threshold (6% / 150%)")
    a1.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a1.set_ylim(0, 0.08)
    a1.set_ylabel("Volatility")
    a1.legend(loc="lower left", ncol=3, bbox_to_anchor=(-0.01, 0.98), borderaxespad=0.1, handlelength=2.2)
    a2.fill_between(life.index, life["w"], 0, color="#EDEDED", lw=0)
    a2.plot(life.index, life["w"], color=INK, lw=0.9)
    a2.axhline(1.0, color=MID, lw=0.7, ls="--")
    a2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a2.set_ylim(0.6, 1.6)
    a2.set_ylabel("Exposure $W_t$")
    _date_axis(a2)
    _save(fig, out, "figure3_volatility_control")

    # Figure 4 - issue-date value against volatility
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    vv = np.linspace(0.02, 0.15, 200)
    ax.axvspan(vol_ev["vol_exante_daily"], TARGET_VOL, color="#EDEDED", lw=0, label="Range supported by the data")
    ax.plot(vv, [sens["value_at_vol"](v) for v in vv], color=INK, lw=1.3, label="Fair value at issue")
    ax.axhline(ISSUE_PRICE, color=MID, lw=0.9, ls="--", label="Issue price (EUR 90)")
    v6 = sens["value_at_vol"](BASE_VOL)
    ax.scatter([BASE_VOL], [v6], color=INK, s=16, zorder=5)
    ax.scatter([iv], [ISSUE_PRICE], color=ACCENT, s=18, zorder=5)
    ax.annotate(f"6%: EUR {v6:.2f}", (BASE_VOL, v6), xytext=(8, -12), textcoords="offset points", fontsize=8.5)
    ax.annotate(f"implied {iv:.2%}", (iv, ISSUE_PRICE), xytext=(6, -13), textcoords="offset points",
                fontsize=8.5, color=ACCENT)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Pricing volatility of the index")
    ax.set_ylabel("EUR per certificate")
    ax.set_xlim(0.02, 0.15)
    ax.legend(loc="lower right")
    _save(fig, out, "figure4_value_vs_volatility")

    # Figure 5 - value through time
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(val.index, val["value"], color=INK, lw=1.2, marker="o", ms=2.2, label="Fair value, 6% volatility")
    ax.plot(val.index, val["value_mark"], color=MID, lw=1.0, ls="-", marker="o", ms=1.8, mfc="white",
            label="Fair value, realised-volatility mark")
    ax.plot(val.index, val["intrinsic"], color=DARK, lw=0.8, ls=":", label="Discounted intrinsic value (forward)")
    ax.axhline(ISSUE_PRICE, color=MID, lw=0.9, ls="--", label="Issue price (EUR 90)")
    ax.set_ylabel("EUR per certificate")
    _legend_below(ax, 2, -0.12)
    ax.set_ylim(0, 250)
    _date_axis(ax)
    _save(fig, out, "figure5_value_through_time")

    # Figure 6 - from option value to issue price
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    labels, vals = zip(*decomposition)
    base, heights, colors = [], [], []
    run = 0.0
    for i, (lab, v) in enumerate(decomposition):
        if i in (0, 3, 5):                    # totals
            base.append(0); heights.append(v); colors.append(DARK if i != 5 else INK); run = v
        else:
            base.append(run + min(v, 0)); heights.append(abs(v)); colors.append("#A6A6A6" if v < 0 else ACCENT); run += v
    ax.bar(range(len(vals)), heights, bottom=base, color=colors, width=0.58, edgecolor=INK, linewidth=0.5)
    for i, (b, h, v) in enumerate(zip(base, heights, vals)):
        ax.text(i, b + h + 1.8, f"{v:+.2f}" if i not in (0, 3, 5) else f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("EUR per certificate")
    ax.set_ylim(0, 100)
    _save(fig, out, "figure6_price_decomposition")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=str(here / "Groupwork_data_students.xlsx"))
    ap.add_argument("--paths", type=int, default=100_000)
    args = ap.parse_args()
    set_style()

    data = load_data(Path(args.data))
    index = build_index(data["fund"], data["eur1m"])
    strike = float(np.mean([index.loc[d, "index"] for d in STRIKE_DATES]))
    k_eff = strike / A_FACTOR

    vol_ev = volatility_evidence(index)
    val = run_valuation(index, data, strike, vol_ev["vol_exante_daily"])
    issue = val.loc[ISSUE_DATE]
    S0, tf, tp, rf, rp = issue["index"], issue["t_fix"], issue["t_pay"], issue["r_fix"], issue["r_pay"]

    def value_at_vol(s, r_shift=0.0, a=A_FACTOR):
        return certificate_bs(S0, strike, tf, tp, rf + r_shift, rp + r_shift, s, a).value

    implied = optimize.brentq(lambda s: value_at_vol(s) - ISSUE_PRICE, 0.01, 1.0)
    v_base = value_at_vol(BASE_VOL)
    v_nofee = value_at_vol(BASE_VOL, a=1.0)
    v_credit = v_base * math.exp(-ISSUER_SPREAD * tp)
    decomposition = [
        ("Option value\nwithout fee", v_nofee),
        ("Embedded fee\n1.1% p.a.", v_base - v_nofee),
        ("Issuer credit\n(100 bp)", v_credit - v_base),
        ("Fair value\nto investor", v_credit),
        ("Issue\npremium", ISSUE_PRICE - v_credit),
        ("Issue\nprice", ISSUE_PRICE),
    ]
    sens = dict(value_at_vol=value_at_vol, implied_vol=implied)

    # Diagnostics
    life = slice(INDEX_START + pd.Timedelta(days=1), FINAL_FIXING)
    diag_index = return_diagnostics(index.loc[life, "idx_logret"])
    diag_fund = return_diagnostics(index.loc[life, "logret"])

    # Monte Carlo
    rng = np.random.default_rng(SEED)
    fv_d, fv_l, fv_w = (vol_ev[k] for k in ("fund_vol_daily_preissue", "fund_vol_life", "fund_vol_weekly"))
    scen = [
        (f"Fund vol {fv_d:.1%}\n(daily, pre-issue)", fv_d, "normal"),
        (f"Fund vol {fv_l:.1%}\n(realised, life)", fv_l, "normal"),
        (f"Fund vol {fv_w:.1%}\n(weekly, pre-issue)", fv_w, "normal"),
        (f"Fund vol {fv_w:.1%}\nStudent-t, 4 d.f.", fv_w, "t"),
        ("Stress test\nfund vol 8.0%", 0.08, "normal"),
    ]
    mc = []
    for lab, s, dist in scen:
        res = monte_carlo(index, strike, rf, rp, tp, s, args.paths, rng, dist)
        res["label"] = lab
        res["bs_at_mean_vol"] = value_at_vol(res["vol_mean"])
        mc.append(res)

    make_figures(here / "figures", index, val, strike, vol_ev, sens, decomposition)

    final_idx = index.loc[FINAL_FIXING, "index"]
    settlement = round(CA * max(0, final_idx / strike * A_FACTOR - 1) + 1e-9, 2)
    results = dict(
        strike=strike, k_eff=k_eff, a_factor=A_FACTOR, participation=CA * A_FACTOR / strike,
        breakeven=k_eff * (1 + ISSUE_PRICE / CA),
        issue=dict(S=S0, t_fix=tf, t_pay=tp, r_fix=rf, r_pay=rp, r_quoted=issue["r_quoted"],
                   value=v_base, d1=issue["d1"], d2=issue["d2"], delta=issue["delta"], vega=issue["vega"],
                   value_quoted_curve=certificate_bs(S0, strike, tf, tp, issue["r_quoted"], issue["r_quoted"], BASE_VOL).value,
                   implied_vol=implied, value_nofee=v_nofee, value_credit=v_credit,
                   premium=ISSUE_PRICE - v_base, premium_credit=ISSUE_PRICE - v_credit),
        final_index=final_idx, settlement=settlement,
        vol_evidence={k: v for k, v in vol_ev.items()},
        vol_values={k: value_at_vol(vol_ev[k]) for k in ("vol_exante_daily", "vol_exante_weekly", "index_vol_life")},
        diag_index=diag_index, diag_fund=diag_fund,
        monte_carlo=[{k: v for k, v in m.items() if k != "path_vol"} for m in mc],
        valuation=val.reset_index().assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict("records"),
    )
    with open(here / "results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)

    print(f"Strike {strike:.4f}   effective strike {k_eff:.4f}   break-even {results['breakeven']:.2f}")
    print(f"Issue-date value (6%) EUR {v_base:.2f}   implied vol {implied:.2%}   final index {final_idx:.4f}"
          f"   settlement EUR {settlement:.2f}")
    for m in mc:
        print(f"MC {m['label'].replace(chr(10), ' '):38s} {m['value']:7.2f} (se {m['se']:.2f})"
              f"  mean index vol {m['vol_mean']:.2%}")


if __name__ == "__main__":
    main()
