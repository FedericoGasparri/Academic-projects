# When Does Tuning Matter?

**Hyperparameters, calibration and regulatory capital in credit default models**

Sapienza University of Rome, Risk Management and Capital Requirements

📄 [Read the paper](paper/main.pdf)

## Overview

The project follows a random forest for credit card default from its hyperparameters to the IRB capital
requirement. It asks which modelling choices matter for expected loss and capital, and not only for the AUC.

## Main results

| Modelling choice | AUC | Expected loss | Capital |
|---|---|---|---|
| Tuning, probabilities not calibrated | +0.020 | −5.2% | **+3.4%** |
| Tuning, probabilities calibrated | +0.020 | −3.3% | **−6.3%** |
| Balanced training sample, no correction | −0.001 | +108% | +28% |

- Thirty random draws reach on average 95% of the gain of the full grid of 576 configurations.
- The IRB formula is concave in the PD, so it lowers capital for better models and also for overconfident ones.
- The change of sign appears when the default rate is above about 10%. At lower rates tuning lowers capital in both cases.

## Method

- Exact replication of the original coursework, then evaluation at the population default rate
- Complete table of cross-validated scores, used to replay random and Bayesian search thousands of times
- Four ways of producing PDs: balanced, prior corrected, full sample, isotonic calibration
- Ten random splits with tuning repeated inside each one, and corrected confidence intervals
- IRB expected loss and capital for revolving retail exposures, with robustness checks

## Running the code

Python 3.11 or later.

```bash
pip install -r requirements.txt
pytest -q                              # validation tests, a few seconds

cd scripts
python run_replication.py              # coursework results, under a minute
python run_grid.py                     # 576 grid points, about an hour on two cores
python run_splits.py                   # ten splits, about half an hour
python run_analysis.py                 # capital, calibration and robustness
python make_tables.py && python make_figures.py
cd ../paper && pdflatex main && pdflatex main
```

The stored results in `results/` are enough to rebuild tables and figures without running the experiments.

## Structure

```
pdcap/      data, IRB formula, calibration and tests, search strategies
scripts/    experiments, tables and figures
tests/      validation against independent benchmarks
results/    stored results behind every number in the paper
paper/      LaTeX source, figures and PDF
```

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
UCI Machine Learning Repository (Yeh and Lien, 2009). The file is downloaded at the first run.

## Authors

Federico Gasparri. The paper extends a group project written with Laura Anedda, Danilo Capaldi and
Giuseppina Orefice, who are co-authors of the original grid, searches and balanced design.

The capital figures illustrate a mechanism: the data describe defaults over one month, not one year. See Section 9 of the paper.
