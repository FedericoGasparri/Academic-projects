"""Download the daily prices used in the paper and save them to one CSV file.

Usage
-----
    pip install yfinance pandas
    python scripts/download_data.py

Output: data/prices.csv, in long format with columns
date, ticker, open, high, low, close, adj_close, volume.

Open, high, low and close are adjusted for splits. adj_close is also adjusted
for dividends and is the series used for returns.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

START = "2000-01-01"
END = "2026-12-25"  # exclusive: the last day requested is 24 December 2026

TICKERS = {
    "AAPL": "Apple (main case)",
    "MSFT": "Microsoft",
    "JPM": "JPMorgan Chase",
    "XOM": "Exxon Mobil",
    "JNJ": "Johnson & Johnson",
    "PG": "Procter & Gamble",
    "CAT": "Caterpillar",
    "^GSPC": "S&P 500",
    "^NDX": "Nasdaq 100",
    "^GDAXI": "DAX",
    "^N225": "Nikkei 225",
}

COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
PRICES = ["open", "high", "low", "close", "adj_close"]
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "prices.csv"


def download(ticker, attempts=3, wait=5):
    """Return the daily history of one ticker, retrying on failure."""
    error = "no data returned"
    for attempt in range(1, attempts + 1):
        try:
            raw = yf.Ticker(ticker).history(
                start=START, end=END, interval="1d", auto_adjust=False, actions=False
            )
            if not raw.empty:
                data = raw[list(COLUMNS)].rename(columns=COLUMNS)
                # Keep the exchange's local calendar date.
                data.insert(0, "date", [d.strftime("%Y-%m-%d") for d in raw.index])
                data.insert(1, "ticker", ticker)
                return data.dropna(subset=PRICES).reset_index(drop=True)
        except Exception as exc:  # network errors, rate limits, format changes
            error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(wait * attempt)
    raise RuntimeError(error)


def warnings_for(data):
    """List data problems worth knowing about. Nothing is changed or removed."""
    found = []
    if data["date"].duplicated().any():
        found.append("duplicate dates")
    if (data[PRICES] <= 0).any().any():
        found.append("non-positive prices")
    if (data["high"] < data["low"]).any():
        found.append("high below low")
    if data["date"].iloc[0] > "2000-01-31":
        found.append(f"starts late ({data['date'].iloc[0]})")
    if data["date"].iloc[-1] < "2026-12-01":
        found.append(f"ends early ({data['date'].iloc[-1]})")
    gap = pd.to_datetime(data["date"]).diff().dt.days.max()
    if gap > 12:
        found.append(f"gap of {gap:.0f} days")
    return found


def main():
    frames, failed = [], []
    for ticker, name in TICKERS.items():
        try:
            data = download(ticker)
        except RuntimeError as exc:
            failed.append(ticker)
            print(f"{ticker:8s} FAILED  {exc}")
            continue
        frames.append(data)
        notes = "; ".join(warnings_for(data)) or "ok"
        print(
            f"{ticker:8s} {len(data):5d} days  "
            f"{data['date'].iloc[0]} to {data['date'].iloc[-1]}  {notes}  [{name}]"
        )
        time.sleep(1)

    if not frames:
        sys.exit("\nNothing downloaded. Check the connection or run: pip install -U yfinance")

    OUTPUT.parent.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(OUTPUT, index=False, float_format="%.6f")
    print(f"\nSaved {OUTPUT}")
    if failed:
        sys.exit(f"Missing: {', '.join(failed)}. Wait a few minutes and run the script again.")


if __name__ == "__main__":
    main()
