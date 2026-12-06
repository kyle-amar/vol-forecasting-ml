"""Run the full study: data -> features -> walk-forward backtest -> tables and figures.

Usage:
    python run.py                 # real data (downloaded once, then cached in data/raw/)
    python run.py --refresh       # force a new download
    python run.py --synthetic     # fake data, no internet needed (quick check)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from volforecast import config
from volforecast.data import load_ohlc, synthetic_ohlc
from volforecast.evaluation import summary_table, walk_forward, yearly_qlike
from volforecast.features import build_panel, feature_columns
from volforecast.models import default_models
from volforecast.plots import plot_cumulative_loss_diff, plot_forecast_example, plot_lasso_selection


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true", help="use fake data (offline test)")
    p.add_argument("--refresh", action="store_true", help="re-download data")
    p.add_argument("--first-test-year", type=int, default=config.FIRST_TEST_YEAR)
    args = p.parse_args()

    results, figures = Path("results"), Path("figures")
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    print("1/4 Loading data")
    if args.synthetic:
        ohlc, vix = synthetic_ohlc(), None
        first_year = 2011
    else:
        ohlc = load_ohlc(config.TICKERS, config.START, config.END, refresh=args.refresh)
        vix_df = load_ohlc([config.VIX_TICKER], config.START, config.END, refresh=args.refresh)
        vix = vix_df[config.VIX_TICKER]["Close"] if vix_df else None
        first_year = args.first_test_year
    print(f"    {len(ohlc)} tickers loaded")

    print("2/4 Building features")
    panel = build_panel(ohlc, vix)
    print(f"    {len(panel)} observations, {len(feature_columns(panel))} features")

    print("3/4 Walk-forward backtest (refit every year)")
    models = default_models(config.RIDGE_ALPHAS, config.LASSO_ALPHAS)
    names = [m.name for m in models]
    preds, lasso_coefs = walk_forward(panel, models, first_year, config.VALIDATION_FRACTION)

    print("4/4 Results")
    table = summary_table(preds, names)
    yearly = yearly_qlike(preds, names)
    print(table.round(4).to_string())
    table.to_csv(results / "summary.csv")
    yearly.to_csv(results / "qlike_by_year.csv")
    lasso_coefs.to_csv(results / "lasso_coefficients.csv")
    preds.to_csv(results / "forecasts.csv")
    with open(results / "summary.md", "w") as fh:
        fh.write("| Model | MSE (x1e8) | QLIKE | MSE vs HAR | QLIKE vs HAR |\n|---|---|---|---|---|\n")
        for name, r in table.iterrows():
            fh.write(f"| {name} | {r['MSE (x1e8)']:.3f} | {r['QLIKE']:.4f} | "
                     f"{r['MSE vs HAR']:+.1%} | {r['QLIKE vs HAR']:+.1%} |\n")
        beat = (yearly["Lasso"] < yearly["HAR"]).mean()
        fh.write(f"\nLasso beats HAR (QLIKE) in {beat:.0%} of the test years.\n")

    example = "SPY" if "SPY" in ohlc else next(iter(ohlc))
    plot_cumulative_loss_diff(preds, names, figures / "cumulative_qlike_gain.png")
    plot_forecast_example(preds, example, names, figures / f"forecast_{example}.png")
    plot_lasso_selection(lasso_coefs, figures / "lasso_selection.png")
    print(f"\nDone. Tables in {results}/, figures in {figures}/")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
