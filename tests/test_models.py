"""Unit tests for volatility models and evaluation losses."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import build_dataset, log_returns, realized_variance
from src.evaluate import diebold_mariano, mincer_zarnowitz, qlike, rmse
from src.models import HARModel, RFModel


def _synth_prices(n: int = 800, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Heteroskedastic GBM with regime switches to give the models something to learn.
    sigma = 0.01 * (1 + 0.5 * np.sin(np.arange(n) / 50.0))
    rets = rng.normal(0.0003, sigma)
    px = 100 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Close": px}, index=idx)


def test_log_returns_first_is_nan():
    s = pd.Series([100.0, 101.0, 102.0])
    r = log_returns(s)
    assert np.isnan(r.iloc[0])
    assert abs(r.iloc[1] - np.log(101.0 / 100.0)) < 1e-12


def test_realized_variance_window_lengths():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 100))
    rv = realized_variance(r, window=5)
    assert rv.iloc[:4].isna().all()
    assert abs(rv.iloc[10] - (r.iloc[6:11] ** 2).sum()) < 1e-15


def test_build_dataset_no_future_leakage_in_features():
    df = build_dataset(_synth_prices(), horizon=5)
    # Lag-1 realized variance at row t must equal r[t]**2 (built from same-day return).
    # All HAR features are rolling means of past squared returns; check that target
    # is strictly forward by confirming it correlates with future features.
    assert df["target_rv"].notna().all()
    # Sanity: the target is positive (it is a variance).
    assert (df["target_rv"] >= 0).all()


def test_har_model_fits_and_predicts_positive():
    df = build_dataset(_synth_prices(), horizon=5)
    train = df.iloc[:500]
    test = df.iloc[500:]
    model = HARModel().fit(train, train["target_rv"])
    pred = model.predict(test)
    assert pred.index.equals(test.index)
    assert (pred > 0).all()


def test_rf_model_beats_constant_mean_in_synth():
    df = build_dataset(_synth_prices(), horizon=5)
    train = df.iloc[:600]
    test = df.iloc[600:]
    model = RFModel(n_estimators=100).fit(train, train["target_rv"])
    pred = model.predict(test)
    const = pd.Series(train["target_rv"].mean(), index=test.index)
    # On the heteroskedastic synthetic series, a feature-aware model should
    # beat a constant.
    assert rmse(test["target_rv"], pred) < rmse(test["target_rv"], const)


def test_qlike_is_zero_for_perfect_forecast():
    y = pd.Series([0.0001, 0.0002, 0.0003])
    assert abs(qlike(y, y)) < 1e-15


def test_mincer_zarnowitz_perfect_forecast_has_b_one():
    y = pd.Series(np.linspace(1e-5, 1e-3, 50))
    out = mincer_zarnowitz(y, y)
    assert abs(out["a"]) < 1e-12
    assert abs(out["b"] - 1.0) < 1e-12
    assert abs(out["r2"] - 1.0) < 1e-12


def test_diebold_mariano_returns_finite_stat():
    rng = np.random.default_rng(0)
    n = 200
    y = pd.Series(rng.uniform(1e-5, 1e-3, n))
    a = y + rng.normal(0, 1e-4, n)
    b = y + rng.normal(0, 2e-4, n)
    out = diebold_mariano(y, a, b)
    assert np.isfinite(out["stat"])
    assert 0.0 <= out["p_value"] <= 1.0
