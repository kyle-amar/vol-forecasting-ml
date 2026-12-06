"""Download (with local cache) daily OHLC data and estimate daily variance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import MIN_VARIANCE

CACHE_DIR = Path("data/raw")
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _download_one(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf  # imported here so the rest of the package works offline

    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[[c for c in OHLCV if c in df.columns]]


def load_ohlc(tickers: list[str], start: str, end: str, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Return {ticker: OHLCV DataFrame}, using a CSV cache in data/raw/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in tickers:
        path = CACHE_DIR / f"{t.replace('^', '')}.csv"
        if path.exists() and not refresh:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            try:
                df = _download_one(t, start, end)
            except Exception as exc:  # network errors, delisted tickers...
                print(f"  [skip] {t}: {exc}")
                continue
            df.to_csv(path)
        out[t] = df
    return out


def garman_klass_variance(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass (1980) estimator of the daily variance from open, high, low and close.

    sigma^2 = 0.5 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2
    It uses the whole intraday range, so it is far less noisy than a squared daily return.
    """
    hl = np.log(df["High"] / df["Low"])
    co = np.log(df["Close"] / df["Open"])
    var = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    return var.clip(lower=MIN_VARIANCE).rename("var")


def synthetic_ohlc(n_tickers: int = 5, n_days: int = 3000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Fake OHLC data with persistent stochastic volatility, used for tests and offline runs."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-01", periods=n_days)
    out = {}
    for k in range(n_tickers):
        log_vol = np.empty(n_days)
        log_vol[0] = np.log(0.012)
        for t in range(1, n_days):  # AR(1) log-volatility: volatility clusters
            log_vol[t] = log_vol[t - 1] + 0.02 * (np.log(0.012) - log_vol[t - 1]) + 0.12 * rng.standard_normal()
        vol = np.exp(log_vol)
        ret = vol * rng.standard_normal(n_days)
        close = 100 * np.exp(np.cumsum(ret))
        open_ = close * np.exp(-ret * rng.uniform(0.3, 0.7, n_days))
        spread = vol * np.abs(rng.standard_normal(n_days)) * 0.8 + 1e-4
        high = np.maximum(open_, close) * np.exp(spread)
        low = np.minimum(open_, close) * np.exp(-spread)
        volume = rng.lognormal(15, 0.3, n_days) * (1 + 20 * vol)
        out[f"SYN{k}"] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates
        )
    return out
