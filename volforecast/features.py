"""Feature engineering. Every feature at date t only uses information available at the close of t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import garman_klass_variance

HAR_FEATURES = ["lv_d", "lv_w", "lv_m"]


def ticker_features(df: pd.DataFrame, vix: pd.Series | None = None, n_lags: int = 10) -> pd.DataFrame:
    """Build the feature table of one ticker. Target = log variance of the next day."""
    var = garman_klass_variance(df)
    ret = np.log(df["Close"]).diff()

    f = pd.DataFrame(index=df.index)
    # HAR components (Corsi, 2009): daily, weekly and monthly averages of the variance, in logs
    f["lv_d"] = np.log(var)
    f["lv_w"] = np.log(var.rolling(5).mean())
    f["lv_m"] = np.log(var.rolling(22).mean())
    f["lv_q"] = np.log(var.rolling(66).mean())
    # Individual lags of the log variance
    for k in range(1, n_lags):
        f[f"lv_lag{k}"] = f["lv_d"].shift(k)
    # Returns: leverage effect (volatility rises more after negative returns)
    f["ret"] = ret
    f["ret_neg"] = ret.clip(upper=0)
    f["abs_ret"] = ret.abs()
    f["ret_neg_w"] = f["ret_neg"].rolling(5).sum()
    f["ret_m"] = ret.rolling(22).sum()
    # Trading activity
    if "Volume" in df.columns:
        lvol = np.log(df["Volume"].replace(0, np.nan))
        f["volume_shock"] = lvol - lvol.rolling(22).mean()
    # Market-wide fear gauge
    if vix is not None:
        lvix = np.log(vix.reindex(df.index).ffill())
        f["lvix"] = lvix
        f["dlvix"] = lvix.diff()

    f["target"] = f["lv_d"].shift(-1)   # tomorrow's log variance
    f["var_next"] = var.shift(-1)       # tomorrow's variance, for evaluation
    return f


def build_panel(ohlc: dict[str, pd.DataFrame], vix: pd.Series | None = None) -> pd.DataFrame:
    """Stack all tickers into one panel indexed by (date, ticker), dropping incomplete rows."""
    frames = []
    for ticker, df in ohlc.items():
        f = ticker_features(df, vix)
        f["ticker"] = ticker
        frames.append(f)
    panel = pd.concat(frames).replace([np.inf, -np.inf], np.nan).dropna()
    panel.index.name = "date"
    return panel.set_index("ticker", append=True).sort_index()


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in ("target", "var_next")]
