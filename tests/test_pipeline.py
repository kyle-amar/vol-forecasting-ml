import numpy as np
import pandas as pd

from volforecast.data import garman_klass_variance, synthetic_ohlc
from volforecast.evaluation import qlike, walk_forward
from volforecast.features import build_panel, feature_columns
from volforecast.models import default_models


def test_garman_klass_positive_and_scaled():
    df = synthetic_ohlc(n_tickers=1, n_days=500)["SYN0"]
    var = garman_klass_variance(df)
    assert (var > 0).all()
    # daily vol of the synthetic data is around 1%: variance of order 1e-4
    assert 1e-6 < var.median() < 1e-2


def test_qlike_minimum_at_truth():
    y = np.array([1e-4, 2e-4, 4e-4])
    assert qlike(y, y) == 0
    assert qlike(y, 1.5 * y) > 0 and qlike(y, 0.7 * y) > 0


def test_features_have_no_lookahead():
    df = synthetic_ohlc(n_tickers=1, n_days=400)["SYN0"]
    panel = build_panel({"SYN0": df})
    # changing tomorrow's prices must not change today's features
    df2 = df.copy()
    df2.iloc[-1, :4] *= 1.5
    panel2 = build_panel({"SYN0": df2})
    cols = feature_columns(panel)
    common = panel.index.intersection(panel2.index)[:-1]
    pd.testing.assert_frame_equal(panel.loc[common, cols], panel2.loc[common, cols])


def test_walk_forward_runs_and_beats_naive():
    panel = build_panel(synthetic_ohlc(n_tickers=3, n_days=1500))
    models = default_models([0.1, 1.0, 10.0], [1e-3, 1e-2])
    preds, coefs = walk_forward(panel, models, first_test_year=2012, verbose=False)
    assert set(["HAR", "Ridge", "Lasso"]) <= set(preds.columns)
    assert (preds[["HAR", "Ridge", "Lasso"]] > 0).all().all()
    # a constant forecast (training mean) should do worse than HAR on persistent volatility
    naive = np.full(len(preds), preds["var_true"].mean())
    assert qlike(preds["var_true"].values, preds["HAR"].values) < qlike(preds["var_true"].values, naive)
