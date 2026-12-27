# Structured Certificate Valuation

**Commerzbank Efficiency Growth Index Certificate (ISIN DE000CZ37TL7)**

Bocconi University, MAFINRISK. Derivatives course, Prof. Davide Maspero, December 2026

📄 [Read the full report](Certificate_Valuation_Report.pdf)  
💻 [View the Python code](certificate_analysis.py)

## Overview

The certificate is economically a European call on a volatility-controlled index, which invests in a euro bond fund with up to 150% exposure. The project rebuilds the index from its contractual rules, values the certificate from issue to maturity and compares the result with the issue price.

## Method

- Daily index reconstruction from fund NAVs and Euribor fixings
- Bootstrapped EUR zero curve and Black–Scholes valuation
- Monte Carlo simulation of the volatility-control rule as a robustness check
- Parallel implementation in Excel and Python

## Key results

| | |
|---|---|
| Issue price | EUR 90.00 |
| Fair value at issue (6% volatility) | EUR 40.84 |
| Volatility implied by the issue price | 12.44% |
| Index volatility supported by the data at issue | 4.5%–6.0% |
| Settlement amount at maturity | EUR 135.75 |

The certificate was issued at more than twice its model value. The favourable final payoff came from the subsequent rally in euro bonds and does not justify the issue price.

## Running the code

`certificate_analysis.py` rebuilds the index and the zero curve, values the certificate, runs the Monte Carlo simulation and draws the report's figures.

```bash
pip install numpy pandas scipy matplotlib openpyxl
python certificate_analysis.py Groupwork_data_students.xlsx
```

The input workbook was supplied with the assignment and is not included in this repository. The figures use the TeX Gyre Pagella font.

## Authors

Federico Gasparri, Thomas Chastaing, Roberto Russo, Andrei Sadchikov
