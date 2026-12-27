# Market Regime Detection

**Hidden Markov Models with skew-normal emissions**

Sapienza University of Rome, MSc in Finance

📄 [Read the full study, with R code](HMM_Regime_Detection_Final.md)

## Overview

The study identifies latent market regimes in the daily log-returns of the STOXX Europe 600 (2010–2025) and uses them to build regime-aware risk management strategies.

## Method

- Hidden Markov Models with one to four states, compared using AIC and BIC
- Skew-normal emissions to capture asymmetric returns, estimated by direct likelihood maximization
- Extreme Value Theory (Peaks-Over-Threshold) for 99% Value-at-Risk
- Out-of-sample strategy evaluation on 2023–2025

## Key results

| Out-of-sample, 2023–2025 | Total return | Sharpe ratio | Maximum drawdown |
|---|---|---|---|
| Benchmark | 23.40% | 0.70 | −17% |
| Regime-based strategy | 27.74% | 1.14 | −7.3% |
| Regime-based strategy with VaR filter | 29.59% | 1.51 | −7.5% |

The strategies are a simplified, didactic prototype, as discussed in the study's conclusions.

## Author

Federico Gasparri
