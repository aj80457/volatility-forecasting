"""Forecast-evaluation losses, regressions, and equal-predictive-accuracy tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def rmse(y: pd.Series, yhat: pd.Series) -> float:
    y, yhat = y.align(yhat, join="inner")
    return float(np.sqrt(((y - yhat) ** 2).mean()))


def mae(y: pd.Series, yhat: pd.Series) -> float:
    y, yhat = y.align(yhat, join="inner")
    return float((y - yhat).abs().mean())


def qlike(y: pd.Series, yhat: pd.Series) -> float:
    """QLIKE loss (Patton 2011): robust to noise in the proxy.

    L = y/yhat - log(y/yhat) - 1
    Penalises under-prediction more than over-prediction, which matches
    practitioner preferences (the cost of underestimating risk is asymmetric).
    """
    y, yhat = y.align(yhat, join="inner")
    yhat = yhat.clip(lower=1e-12)
    y = y.clip(lower=1e-12)
    ratio = y / yhat
    return float((ratio - np.log(ratio) - 1).mean())


def mincer_zarnowitz(y: pd.Series, yhat: pd.Series) -> dict:
    """Regression y = a + b * yhat + e. Unbiased forecast => (a, b) = (0, 1)."""
    y, yhat = y.align(yhat, join="inner")
    x = np.vstack([np.ones(len(yhat)), yhat.values]).T
    coef, *_ = np.linalg.lstsq(x, y.values, rcond=None)
    resid = y.values - x @ coef
    ss_res = (resid ** 2).sum()
    ss_tot = ((y.values - y.values.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"a": float(coef[0]), "b": float(coef[1]), "r2": float(r2)}


def diebold_mariano(y: pd.Series, yhat_a: pd.Series, yhat_b: pd.Series, h: int = 5) -> dict:
    """Two-sided DM test on squared-error loss with Newey-West variance.

    H0: equal expected loss. A positive statistic favors model B (lower loss).
    """
    y, yhat_a = y.align(yhat_a, join="inner")
    _, yhat_b = y.align(yhat_b, join="inner")
    d = (y - yhat_a) ** 2 - (y - yhat_b) ** 2
    d = d.dropna().values
    n = len(d)
    mean_d = d.mean()
    centered = d - mean_d
    lags = h - 1
    var = (centered ** 2).mean()
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (centered[k:] * centered[:-k]).mean()
    se = np.sqrt(max(var, 1e-12) / n)
    stat = mean_d / se
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return {"stat": float(stat), "p_value": float(p), "n": int(n)}
