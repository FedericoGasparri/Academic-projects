# What Does Adaptivity Buy?

Sapienza University of Rome, MSc in Finance

Conformal prediction bounds for daily equity volatility, on eleven stocks and indices from 2006 to
2026. The project measures what adaptive conformal inference (ACI) adds once volatility is already
modelled with a GARCH-type forecast.

[Read the paper](paper/main.pdf)

## Main results

90% bounds, average over eleven series. The quantile score is a proper score; lower is better.

| Comparison | Change in quantile score |
|---|---|
| GARCH instead of constant volatility | -18.8% |
| Asymmetric GARCH (GJR-t) instead of GARCH-t | -1.9% |
| ACI, step 0.005, on the GJR-t forecast | +0.2% (not significant) |
| ACI, step 0.05, on the GJR-t forecast | +13.2% |
| Aggregated ACI (AgACI) on a constant forecast | -19.1% |

* Stable rolling coverage comes from the step size, not from the forecast. A closed form without data
  predicts its standard deviation: 0.27 points at step 0.05, against 0.28 in the data and 0.47 with
  forecasts in random order. A bound that is correct every day would give 1.34.
* AgACI, which aggregates step sizes, is never significantly worse than any single step size. It does not
  beat a fixed level when the forecast is good.
* Calibration at a fixed level is the useful part, above all at the 99% level.

## Installation

Python 3.10 or later.

    python -m venv .venv
    .venv\Scripts\activate            (Windows)
    source .venv/bin/activate         (macOS, Linux)
    pip install -r requirements.txt

## Usage

    python scripts/download_data.py      # prices from Yahoo Finance, to data/prices.csv
    pytest -q                            # tests, no data needed
    python scripts/make_forecasts.py     # daily refits, about 2 minutes on two cores
    python scripts/run_experiments.py    # about 2 minutes
    python scripts/run_pitfalls.py       # implementation errors
    python scripts/run_simulations.py    # 900 simulated paths, about 10 minutes
    python scripts/make_figures.py
    python scripts/make_tables.py
    cd paper && pdflatex main && pdflatex main

Stored results are included, so the tables and the paper can be rebuilt without the data. The figures
also need `results/paths.npz`, which holds daily returns and is written by `run_experiments.py`. Yahoo
revises adjusted prices after dividends, so a new download can change the last digits.

## Structure

    acvol/data.py          prices, returns, range volatility
    acvol/volatility.py    rolling GARCH, GARCH-t and GJR-t fits
    acvol/conformal.py     fixed level, ACI, weighted ACI, DtACI, quantile tracking, aggregation
    acvol/theory.py        closed forms for ACI
    acvol/evaluation.py    quantile score, coverage tests, Diebold-Mariano
    acvol/experiment.py    all bounds for one series
    acvol/simulation.py    simulated returns with a known correct bound
    scripts/               download, experiments, figures, tables
    tests/                 checks against independent implementations and closed forms
    results/               stored results behind every number in the paper
    paper/                 LaTeX source, figures and PDF

## Data notice

`data/prices.csv` and `results/paths.npz` contain data from Yahoo Finance and are listed in
`.gitignore`. Use the download script and the experiments to recreate them.

Research code, not investment advice.
