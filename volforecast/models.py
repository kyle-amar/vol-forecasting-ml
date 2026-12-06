"""Forecasting models: HAR (OLS benchmark), Ridge and Lasso, all on the log variance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import HAR_FEATURES


class LogVarianceModel:
    """Fits a regression on the log variance and returns forecasts of the variance itself.

    Going back from logs needs a correction: E[e^X] = e^{E[X] + Var(X)/2} for a Gaussian error,
    so we multiply exp(prediction) by exp(s^2 / 2), s^2 = residual variance on the training set.
    """

    def __init__(self, name: str, features: list[str] | None, estimator, alphas: list[float] | None = None):
        self.name = name
        self.features = features          # None = use every feature
        self.estimator = estimator        # function alpha -> sklearn estimator (or estimator if no alpha)
        self.alphas = alphas
        self.alpha_ = None
        self.coef_ = None

    def _make(self, alpha):
        est = self.estimator(alpha) if self.alphas else self.estimator()
        return make_pipeline(StandardScaler(), est)

    def _cols(self, X: pd.DataFrame) -> list[str]:
        return self.features if self.features is not None else list(X.columns)

    def fit(self, X: pd.DataFrame, y: pd.Series, val_fraction: float = 0.2) -> "LogVarianceModel":
        cols = self._cols(X)
        if self.alphas:
            self.alpha_ = self._select_alpha(X[cols], y, val_fraction)
        self.model_ = self._make(self.alpha_).fit(X[cols], y)
        resid = y - self.model_.predict(X[cols])
        self.bias_ = 0.5 * np.var(resid)
        self.coef_ = pd.Series(self.model_[-1].coef_, index=cols)
        return self

    def _select_alpha(self, X: pd.DataFrame, y: pd.Series, val_fraction: float) -> float:
        """Choose the penalty on the most recent block of the training window (time order kept)."""
        dates = X.index.get_level_values("date")
        cutoff = np.sort(dates.unique())[int(len(dates.unique()) * (1 - val_fraction))]
        tr, va = dates < cutoff, dates >= cutoff
        scores = {}
        for a in self.alphas:
            m = self._make(a).fit(X[tr], y[tr])
            scores[a] = np.mean((m.predict(X[va]) - y[va]) ** 2)
        return min(scores, key=scores.get)

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self._cols(X)])

    def predict_variance(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(X) + self.bias_)


def default_models(ridge_alphas: list[float], lasso_alphas: list[float]) -> list[LogVarianceModel]:
    return [
        LogVarianceModel("HAR", HAR_FEATURES, LinearRegression),
        LogVarianceModel("Ridge", None, lambda a: Ridge(alpha=a), ridge_alphas),
        LogVarianceModel("Lasso", None, lambda a: Lasso(alpha=a, max_iter=20000), lasso_alphas),
    ]
