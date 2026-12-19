"""Realized volatility of Bitcoin from its own 1-minute prices (never from Kalshi prices).

Two estimators, both annualized with 525,600 minutes a year:
- rolling: standard deviation of 1-minute log returns over a trailing window
- ewma:    exponentially weighted version (RiskMetrics style) with a half-life

Both use only prices before each time point, so the model never sees the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MINUTES_PER_YEAR = 365 * 24 * 60


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def rolling_vol(close: pd.Series, window: str = "24h") -> pd.Series:
    """close: 1-minute closes indexed by UTC time. Returns annualized vol known at each minute."""
    r = log_returns(close)
    sd = r.rolling(window, min_periods=60).std()
    return (sd * np.sqrt(MINUTES_PER_YEAR)).shift(1)  # shift: use only past minutes


def ewma_vol(close: pd.Series, halflife_min: float = 360) -> pd.Series:
    r = log_returns(close).fillna(0.0)
    var = (r ** 2).ewm(halflife=halflife_min, min_periods=60).mean()
    return (np.sqrt(var) * np.sqrt(MINUTES_PER_YEAR)).shift(1)
