"""
vpofa6.synthetic — deterministic synthetic OHLCV for offline testing.

Why this exists:
  1. The sandbox blocks live exchange calls, so we need offline data.
  2. tests/test_backtest_honesty.py needs a series with a KNOWN edge to
     validate the backtester against hand-computed equity.
  3. tests/test_causality.py needs data with planted leakage-detectable
     structure.

All generators are seeded and reproducible. NONE of this is ever used in
production paths — it's test fixtures only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def geometric_brownian(
    n: int = 1000,
    start_price: float = 100.0,
    drift: float = 0.0,
    vol: float = 0.01,
    bar_minutes: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Plain GBM OHLCV. No edge — baseline for noise tests."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    # Build O/H/L around each close with intrabar noise.
    intrabar = np.abs(rng.normal(0, vol * 0.5, n))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) + intrabar * close
    low = np.minimum(open_, close) - intrabar * close
    volume = rng.uniform(100, 1000, n) * (1 + intrabar * 50)
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{bar_minutes}min")
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    }, index=ts)


def trending_with_pullback(
    n: int = 1000,
    start_price: float = 100.0,
    trend_strength: float = 0.0003,
    vol: float = 0.004,
    pullback_period: int = 12,
    seed: int = 7,
) -> pd.DataFrame:
    """Series with a PLANTED tradable structure: uptrend + periodic pullbacks.

    Designed so that:
      - buying at the bottom of a pullback (when price is below short MA)
        and holding ~pullback_period bars has positive expectancy
      - this gives test_backtest_honesty.py an edge to validate against

    Numerically stable: log-returns are stationary around `trend_strength`,
    so the cumulative log-close grows ~linearly and exp() never overflows
    even for large n.
    """
    rng = np.random.default_rng(seed)
    # Stationary per-bar log-return: small positive drift + noise + cycle.
    noise = rng.normal(0, vol, n)
    cycle = np.sin(np.arange(n) * 2 * np.pi / pullback_period) * vol * 2
    log_ret = trend_strength + noise + cycle
    log_close = np.cumsum(log_ret)
    close = start_price * np.exp(log_close - log_close[0])
    intrabar = np.abs(rng.normal(0, vol * 0.6, n))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) + intrabar * close
    low = np.minimum(open_, close) - intrabar * close
    volume = rng.uniform(200, 1500, n) * (1 + np.abs(cycle) * 100)
    ts = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    }, index=ts)
