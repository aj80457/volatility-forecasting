"""Data loading and realized-variance construction for SPY."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "cache"


def fetch_spy(start: str = "2005-01-01", end: str = "2024-12-31", use_cache: bool = True) -> pd.DataFrame:
    """SPY daily OHLCV from Yahoo Finance, cached to parquet."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"spy_{start}_{end}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    df = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.to_parquet(cache)
    return df


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1))


def realized_variance(daily_returns: pd.Series, window: int = 5) -> pd.Series:
    """Sum of squared returns over a rolling forward window.

    Without intraday data we use daily squared log-returns. This is a noisy
    but unbiased proxy for the true integrated variance; the noise is
    why model evaluation requires loss functions that handle proxy error
    (e.g. QLIKE).
    """
    sq = daily_returns ** 2
    return sq.rolling(window).sum()


def build_dataset(
    spy: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """Frame with target = forward 5-day RV and HAR-style lagged features."""
    px = spy["Close"]
    r = log_returns(px).dropna()
    rv1 = r ** 2  # daily realized variance proxy

    df = pd.DataFrame(index=rv1.index)
    df["r"] = r
    df["abs_r"] = r.abs()
    df["rv_d"] = rv1
    df["rv_w"] = rv1.rolling(5).mean()    # weekly average of daily RV
    df["rv_m"] = rv1.rolling(22).mean()   # monthly average of daily RV
    df["neg_ret_d"] = (r < 0).astype(int) * rv1  # leverage effect proxy

    # Forward target: average daily RV over the next `horizon` days.
    df["target_rv"] = rv1.shift(-1).rolling(horizon).mean().shift(-(horizon - 1))
    # Equivalent forward annualized vol for interpretability.
    df["target_vol_ann"] = np.sqrt(df["target_rv"] * 252)
    return df.dropna()
