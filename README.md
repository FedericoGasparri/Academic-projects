# Academic Projects

Coursework and research projects in quantitative finance, completed during my graduate studies at **Bocconi University** and **Sapienza University of Rome**. Topics include derivatives pricing, fixed income, market risk and financial econometrics.

## Bocconi University

*Specialized Master in Quantitative Finance (MAFINRISK), in progress*

| Project | Summary | Methods | Tools |
|---|---|---|---|
| [**Structured Certificate Valuation**](bocconi-mafinrisk/efficiency-growth-certificate/) | Valuation of a Commerzbank certificate on a volatility-controlled index, compared with its issue price | Black–Scholes, curve bootstrapping, Monte Carlo | Python, Excel |

## Sapienza University of Rome

*MSc in Finance*

| Project | Summary | Methods | Tools |
|---|---|---|---|
| [**When Does Tuning Matter?**](sapienza-msc/tuning-calibration-capital/) ([paper](sapienza-msc/tuning-calibration-capital/paper/main.pdf)) | Effect of tuning, class balancing and calibration on expected loss and IRB capital in credit default models | Random forests, probability calibration, IRB formula | Python, LaTeX |
| [**What Does Adaptivity Buy?**](sapienza-msc/adaptive-conformal-volatility/) ([paper](sapienza-msc/adaptive-conformal-volatility/paper/main.pdf)) | What adaptive conformal inference adds to GARCH volatility bounds, on eleven stocks and indices from 2006 to 2026 | Conformal prediction, GARCH, online aggregation, simulation | Python, LaTeX |
| [**Market Regime Detection**](sapienza-msc/hmm-regime-detection/) | Regime identification on the STOXX Europe 600, applied to risk management | Hidden Markov Models, skew-normal emissions, EVT, VaR | R |
| [**Binomial to Black–Scholes Convergence**](sapienza-msc/crr-bs-convergence/) | Option pricing library with an interactive convergence [dashboard](https://htmlpreview.github.io/?https://raw.githubusercontent.com/FedericoGasparri/Academic-projects/main/sapienza-msc/crr-bs-convergence/crr_bs_dashboard.html) | CRR and Jarrow–Rudd trees, American options | Python, Plotly |
| [**Zero-Coupon Yield Curve**](sapienza-msc/zero-coupon-yield-curve/) | Euro zero-coupon curve built from Euribor and swap rates | Bootstrapping, interpolation, Nelson–Siegel–Svensson | Python |

## Repository structure

```
Academic-projects/
├── bocconi-mafinrisk/
│   └── efficiency-growth-certificate/
└── sapienza-msc/
    ├── adaptive-conformal-volatility/
    ├── crr-bs-convergence/
    ├── hmm-regime-detection/
    ├── tuning-calibration-capital/
    └── zero-coupon-yield-curve/
```

Each folder has its own README with the scope, the method and, for group work, the co-authors.

---

For independent work, see [Personal Projects](https://github.com/FedericoGasparri/Personal-projects).
