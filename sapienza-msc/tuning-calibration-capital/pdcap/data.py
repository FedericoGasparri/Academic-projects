"""Loading, cleaning and encoding of the UCI "Default of Credit Card Clients" data."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "default_of_credit_card_clients.xls"
UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
PAY = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]


def download(path: Path = DATA_FILE) -> Path:
    """Fetch the workbook from the UCI repository if it is not already present."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UCI_URL) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        path.write_bytes(z.read(next(n for n in z.namelist() if n.endswith(".xls"))))
    return path


def checksum(path: Path = DATA_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw() -> pd.DataFrame:
    df = pd.read_excel(download(), header=1)
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    return df.rename(columns={"default_payment_next_month": "default"}).drop(columns="id")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Performing portfolio used in the paper, with the number of rows lost at each step."""
    log = {"raw": len(df)}
    df = df[(df.education != 0) & (df.marriage != 0)]
    log["valid_codes"] = len(df)
    df = df.drop_duplicates()
    log["unique"] = len(df)
    # Three or more months in arrears: already in default, hence PD = 1 and outside the model.
    df = df[df.pay_0 < 3].reset_index(drop=True)
    log["performing"] = len(df)
    return df, log


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Features: one-hot repayment status, as in the original coursework."""
    x = pd.get_dummies(df.drop(columns="default"), columns=PAY)
    return x.astype(np.float32)


def exposure(df: pd.DataFrame, ccf: float = 0.10) -> np.ndarray:
    """EAD: drawn balance plus a conversion factor on the undrawn limit."""
    drawn = df.bill_amt1.clip(lower=0).to_numpy(float)
    return drawn + ccf * np.maximum(df.limit_bal.to_numpy(float) - drawn, 0.0)


def balance(y: np.ndarray, seed: int) -> np.ndarray:
    """Indices of a 50/50 sample: every default and as many non-defaults, drawn at random."""
    rng = np.random.default_rng(seed)
    bad, good = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.sort(np.concatenate([bad, rng.choice(good, len(bad), replace=False)]))
