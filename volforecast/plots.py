"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"HAR": "#1f4e79", "Ridge": "#c0392b", "Lasso": "#2e8b57"}


def _qlike_vec(y, f):
    r = y / f
    return r - np.log(r) - 1


def plot_cumulative_loss_diff(preds: pd.DataFrame, models: list[str], path: Path) -> None:
    """Cumulative QLIKE of HAR minus each model: a rising line means the model beats HAR."""
    y = preds["var_true"].to_numpy()
    base = _qlike_vec(y, preds["HAR"].to_numpy())
    daily = preds.assign(_base=base)
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in models:
        if m == "HAR":
            continue
        diff = pd.Series(base - _qlike_vec(y, preds[m].to_numpy()), index=preds.index)
        diff.groupby(level="date").mean().cumsum().plot(ax=ax, color=COLORS.get(m), label=m, lw=1.6)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Cumulative QLIKE gain over HAR (above 0 = better than HAR)")
    ax.set_xlabel("")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecast_example(preds: pd.DataFrame, ticker: str, models: list[str], path: Path,
                          start: str | None = None, end: str | None = None) -> None:
    """Realised versus forecast annualised volatility for one ticker."""
    sub = preds.xs(ticker, level="ticker").loc[start:end]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sub.index, np.sqrt(252 * sub["var_true"]), color="lightgrey", lw=0.8, label="Realised (Garman-Klass)")
    for m in models:
        ax.plot(sub.index, np.sqrt(252 * sub[m]), color=COLORS.get(m), lw=1.2, label=m)
    ax.set_ylabel("Annualised volatility")
    ax.set_title(f"{ticker}: one-day-ahead volatility forecasts")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lasso_selection(coefs: pd.DataFrame, path: Path, top: int = 15) -> None:
    """Average absolute Lasso coefficient (standardised features) and share of years selected."""
    mean_abs = coefs.abs().mean().sort_values(ascending=True).tail(top)
    share = (coefs[mean_abs.index] != 0).mean()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(mean_abs.index, mean_abs.values, color="#2e8b57")
    for i, (v, s) in enumerate(zip(mean_abs.values, share.values)):
        ax.text(v, i, f"  kept {s:.0%} of years", va="center", fontsize=8)
    ax.set_title("Features kept by the Lasso (mean |coefficient|)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
