"""Loading of the price file. Returns and volatility measures are in percent."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "JPM": "JPMorgan", "XOM": "Exxon Mobil",
    "JNJ": "Johnson & Johnson", "PG": "Procter & Gamble", "CAT": "Caterpillar",
    "^GSPC": "S&P 500", "^NDX": "Nasdaq 100", "^GDAXI": "DAX", "^N225": "Nikkei 225"}


@dataclass
class Series:
    ticker: str
    dates: np.ndarray    # datetime64[D]
    r: np.ndarray        # log return from adjusted closes, percent
    rng: np.ndarray      # Parkinson (1980) volatility from the daily range, percent


def load_prices(path=ROOT / "data" / "prices.csv"):
    """Return {ticker: Series}. The first price of each ticker only starts the returns."""
    raw = pd.read_csv(path, parse_dates=["date"])
    out = {}
    for ticker in NAMES:
        g = raw[raw.ticker == ticker].sort_values("date")
        r = 100 * np.diff(np.log(g.adj_close.to_numpy()))
        rng = 100 * np.log(g.high.to_numpy() / g.low.to_numpy()) / np.sqrt(4 * np.log(2))
        out[ticker] = Series(ticker, g.date.to_numpy()[1:].astype("datetime64[D]"), r, rng[1:])
    return out
