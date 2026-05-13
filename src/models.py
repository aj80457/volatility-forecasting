"""Volatility models: HAR-RV, GARCH(1,1), and a Random Forest baseline.

All models share a common interface:
    .fit(X_train, y_train)
    .predict(X_test) -> pd.Series of forecasts on X_test.index
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


HAR_FEATURES = ["rv_d", "rv_w", "rv_m"]
RF_FEATURES = ["rv_d", "rv_w", "rv_m", "abs_r", "neg_ret_d"]


class HARModel:
    """Corsi (2009) Heterogeneous Autoregressive model of Realized Volatility.

    Linear regression of forward RV on lag-1, lag-5-avg, lag-22-avg RV.
    The cascade of lookbacks approximates the long-memory observed in
    realized volatility without imposing a fractional integration model.
    """
    def __init__(self) -> None:
        self.lr = LinearRegression()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HARModel":
        self.lr.fit(X[HAR_FEATURES].values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        yhat = self.lr.predict(X[HAR_FEATURES].values)
        return pd.Series(np.clip(yhat, 1e-10, None), index=X.index, name="har")


class GarchModel:
    """GARCH(1,1) on demeaned daily log returns, refit on each training window.

    Forecast is the h-step-ahead conditional variance averaged to give the
    same target horizon as HAR / RF.
    """
    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon
        self.result = None
        self._scale = 100.0  # arch_model is numerically happier on percentage returns

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GarchModel":
        r = X["r"].dropna() * self._scale
        am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        self.result = am.fit(disp="off", show_warning=False)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        # Refit per test point would be ideal; we approximate by using the
        # fitted parameters and re-running the recursion on the test-window
        # returns. This is the standard out-of-sample GARCH evaluation.
        params = self.result.params
        omega, alpha, beta = params["omega"], params["alpha[1]"], params["beta[1]"]
        r = (X["r"] * self._scale).values
        sigma2 = np.empty(len(r))
        sigma2[0] = self.result.conditional_volatility.iloc[-1] ** 2
        for t in range(1, len(r)):
            sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        # Convert percent² back to decimal² and average over the horizon.
        sigma2_dec = sigma2 / (self._scale ** 2)
        forecast = pd.Series(sigma2_dec, index=X.index).rolling(self.horizon).mean()
        return forecast.bfill().rename("garch")


class RFModel:
    """Random forest regressor on HAR features plus return-asymmetry signals."""
    def __init__(self, n_estimators: int = 300, max_depth: int = 6, seed: int = 0) -> None:
        self.rf = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=seed, n_jobs=-1, min_samples_leaf=5,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RFModel":
        self.rf.fit(X[RF_FEATURES].values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        yhat = self.rf.predict(X[RF_FEATURES].values)
        return pd.Series(np.clip(yhat, 1e-10, None), index=X.index, name="rf")

    @property
    def feature_importances_(self) -> pd.Series:
        return pd.Series(self.rf.feature_importances_, index=RF_FEATURES, name="importance")
