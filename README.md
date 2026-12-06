# Forecasting realised volatility: HAR vs regularised linear models

One-day-ahead forecasts of daily volatility for ~50 US stocks and ETFs (2005–2025), comparing the
**HAR model** of Corsi (2009), the standard benchmark of the literature, with **Ridge** and **Lasso**
regressions on a richer set of predictors. Everything is evaluated **out of sample**, with a
walk-forward backtest that never uses future information.

## Why volatility?

Returns are close to unpredictable, but volatility is not: calm days follow calm days and turbulent
days follow turbulent days (volatility clustering). A forecasting study on volatility therefore
produces real, measurable results, and volatility forecasts are a direct input to risk management,
position sizing and option pricing.

## Method

**1. Data and target.** Daily open/high/low/close from Yahoo Finance. The daily variance is estimated
with the **Garman–Klass** estimator, which uses the intraday range and is much less noisy than a
squared daily return:

$$\hat\sigma^2_t = \tfrac12 \ln(H_t/L_t)^2 - (2\ln 2 - 1)\ln(C_t/O_t)^2 .$$

The models forecast the **log** variance of the next day (logs make the series closer to Gaussian and
guarantee positive forecasts); forecasts are mapped back with the lognormal correction
$\exp(\hat y + s^2/2)$.

**2. Models.**

| Model | Predictors |
|---|---|
| HAR (OLS) | log variance of the last day, average of the last week (5 days) and month (22 days) |
| Ridge | 19 predictors: HAR terms, quarterly average, 9 daily lags, returns, negative returns (leverage effect), weekly negative returns, monthly return, volume shock, VIX level and change |
| Lasso | same 19 predictors; the L1 penalty selects the useful ones |

The HAR model is a simple way to capture the **long memory** of volatility: the market is made of
agents with daily, weekly and monthly horizons.

**3. Walk-forward validation.** For each test year (2010 onwards), the models are trained on all
the data before 1 January of that year and predict every day of the year. The Ridge and Lasso
penalties are chosen on the most recent 20% of the training window, never on the test year. One
pooled model is fitted across all tickers (features are standardised).

**4. Losses.** MSE on the variance, and **QLIKE** $= y/f - \ln(y/f) - 1$, which is robust to the noise
in the realised-variance proxy (Patton, 2011) and penalises under-predicting risk more than
over-predicting it.

## Results

Out-of-sample period 2010–2025, about 200,000 forecasts (50 tickers × 16 years), models refitted every year.

| Model | MSE (×1e8) | QLIKE | MSE vs HAR | QLIKE vs HAR |
|---|---|---|---|---|
| HAR | 18.680 | 0.3197 | — | — |
| Ridge | 18.909 | **0.2960** | +1.2% | **−7.4%** |
| Lasso | 18.730 | **0.2964** | +0.3% | **−7.3%** |

**Key findings**

1. **Ridge and Lasso beat HAR by about 7% in QLIKE**, and the gain is consistent: the cumulative
   gain rises steadily over the 16 years rather than coming from one lucky period.
2. **On MSE it is a tie.** MSE is dominated by a handful of crash days where volatility explodes and no
   model can anticipate the first day of the shock. QLIKE, which weighs every day comparably and
   penalises under-predicting risk, shows the systematic improvement.
3. **The largest gains come on volatility shocks** (May 2010, August 2011, August 2015, February 2018,
   March 2020, April 2025): HAR, which only looks at past volatility, reacts too slowly, while the richer
   models use faster signals such as VIX changes and recent negative returns.
4. **The gain comes from the information, not from the regularisation.** With ~250,000 training
   observations and 19 predictors there is little overfitting: the validation picks the smallest
   penalties and the Lasso keeps every predictor in every year. Ridge and Lasso are therefore almost
   identical. Regularisation would matter with a much larger feature set.
5. **Which information matters.** Beyond yesterday's volatility, the strongest predictors are the
   **quarterly** average (volatility has a memory longer than the monthly HAR term, consistent with the
   long-memory / rough-volatility literature), the change in VIX, abnormal volume, and weekly negative
   returns (**leverage effect**). Predictors are strongly correlated, so the exact ranking is indicative.

![Cumulative QLIKE gain over HAR](figures/cumulative_qlike_gain.png)

*Cumulative difference in daily QLIKE (HAR minus model), averaged across tickers. A rising line means the
model beats HAR; the jumps coincide with volatility shocks.*

![SPY forecasts](figures/forecast_SPY.png)

*SPY: realised volatility (grey, noisy daily proxy) and the three forecasts. The forecasts track the
volatility regimes and adjust one day after shocks; the three models are close day by day, the gain is
small but systematic.*

![Lasso feature selection](figures/lasso_selection.png)

*Mean absolute Lasso coefficient on standardised predictors, across the 16 yearly refits.*

## How to run

```bash
pip install -r requirements.txt
python run.py              # downloads the data once (cached in data/raw/), then runs the study
python run.py --synthetic  # quick offline check on simulated data
pytest                     # unit tests (no look-ahead in the features, losses, pipeline)
```

Outputs: `results/` (summary table, QLIKE by year, Lasso coefficients, all forecasts) and `figures/`.

## Project structure

```
volforecast/
  config.py      tickers, dates, penalty grids
  data.py        download + cache, Garman–Klass variance, synthetic data
  features.py    HAR terms and extra predictors (only past information)
  models.py      HAR / Ridge / Lasso on the log variance, penalty selection
  evaluation.py  walk-forward backtest, MSE and QLIKE
  plots.py       figures
run.py           end-to-end pipeline
tests/           unit tests
```

## Limitations

- Garman–Klass is a daily proxy: true intraday realised variance (5-minute returns) would be less noisy.
- The universe is today's large caps with a long history: there is survivorship bias.
- One pooled model for all tickers: per-asset models could capture different dynamics.
- The August 2015 jump in the cumulative gain is large and should be checked for data outliers in the
  daily high/low (the steady slope outside the jumps does not depend on it).

## Next steps

- Non-linear model: gradient boosting, to test whether interactions add value beyond Lasso.
- A much larger feature set (cross-asset and sector volatilities), where the Lasso selection becomes meaningful.
- Diebold–Mariano test of equal predictive accuracy against HAR.
- Rough volatility: estimate the Hurst exponent of log-volatility (Gatheral, Jaisson & Rosenbaum,
  2018) and add a rough-volatility forecast to the comparison.

## References

- Corsi (2009), *A simple approximate long-memory model of realized volatility*, Journal of Financial Econometrics.
- Garman & Klass (1980), *On the estimation of security price volatilities from historical data*, Journal of Business.
- Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*, Journal of Econometrics.
- Gatheral, Jaisson & Rosenbaum (2018), *Volatility is rough*, Quantitative Finance.
