# Zero-Coupon Yield Curve

**Construction of the euro term structure from market rates**

Sapienza University of Rome, November 2024

📄 [Read the full report, with Python code](ZeroCoupon_Curve.pdf)

## Overview

The project builds a continuous zero-coupon curve from Euribor rates (up to one year) and interest rate swaps (2 to 30 years), then discusses what its shape implies for the macroeconomic outlook.

## Method

- Interpolation of market rates across maturities
- Nelson–Siegel–Svensson parametric model
- Bootstrapping of zero-coupon rates from swap rates

## Authors

Laura Anedda, Federico Gasparri, Danilo Capaldi, Michela Costa
