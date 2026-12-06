"""Walk-forward backtest and loss functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import feature_columns
from .models import LogVarianceModel


def mse(y: np.ndarray, f: np.ndarray) -> float:
    """Mean squared error on the variance (sensitive to the few very volatile days)."""
    return float(np.mean((y - f) ** 2))


def qlike(y: np.ndarray, f: np.ndarray) -> float:
    """QLIKE loss: y/f - log(y/f) - 1. Robust to noise in the realised variance (Patton, 2011),
    and it punishes under-predicting volatility more than over-predicting it."""
    r = y / f
    return float(np.mean(r - np.log(r) - 1))


def walk_forward(panel: pd.DataFrame, models: list[LogVarianceModel], first_test_year: int,
                 val_fraction: float = 0.2, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window backtest, refitted once a year.

    For each test year Y: train on every date before 1 January of Y, predict every day of Y.
    The model never sees data from the period it forecasts (no look-ahead).
    Returns (forecasts, lasso_coefficients_by_year).
    """
    X_all = panel[feature_columns(panel)]
    dates = panel.index.get_level_values("date")
    years = sorted(y for y in dates.year.unique() if y >= first_test_year)
    preds, coefs = [], []
    for year in years:
        train = dates < pd.Timestamp(f"{year}-01-01")
        # drop the last training day: its target is the first test day
        last_train_day = dates[train].max()
        train &= dates < last_train_day
        test = dates.year == year
        out = pd.DataFrame({"var_true": panel.loc[test, "var_next"]})
        for m in models:
            m.fit(X_all[train], panel.loc[train, "target"], val_fraction)
            out[m.name] = m.predict_variance(X_all[test])
            if m.name == "Lasso":
                coefs.append(m.coef_.rename(year))
        preds.append(out)
        if verbose:
            alphas = ", ".join(f"{m.name}={m.alpha_}" for m in models if m.alpha_ is not None)
            print(f"  {year}: train {train.sum():>7} obs, test {test.sum():>6} obs  ({alphas})")
    return pd.concat(preds), pd.DataFrame(coefs)


def summary_table(preds: pd.DataFrame, model_names: list[str], benchmark: str = "HAR") -> pd.DataFrame:
    y = preds["var_true"].to_numpy()
    rows = {}
    for name in model_names:
        f = preds[name].to_numpy()
        rows[name] = {"MSE (x1e8)": mse(y, f) * 1e8, "QLIKE": qlike(y, f)}
    tab = pd.DataFrame(rows).T
    tab["MSE vs HAR"] = tab["MSE (x1e8)"] / tab.loc[benchmark, "MSE (x1e8)"] - 1
    tab["QLIKE vs HAR"] = tab["QLIKE"] / tab.loc[benchmark, "QLIKE"] - 1
    return tab


def yearly_qlike(preds: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    years = preds.index.get_level_values("date").year
    return pd.DataFrame({
        name: preds.groupby(years).apply(lambda g: qlike(g["var_true"].to_numpy(), g[name].to_numpy()))
        for name in model_names
    })
