"""Clean synthetic OHLCV data for v4.4 tests (UTC index, valid OHLC)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import data_layer as dl

TF_FREQ = {"5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}


def make_clean_df(
    n: int = 600, seed: int = 5, *, timeframe: str = "1h", drift: float = 0.0004,
    vol: float = 0.004, start: str = "2024-01-01", cycles: bool = True,
    taker_buy: bool = False, prepare: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    logp = drift * t + rng.normal(0.0, vol, n).cumsum() / 4.0
    if cycles:
        logp += 0.04 * np.sin(t / 35.0) + 0.02 * np.sin(t / 11.0)
    close = 100.0 * np.exp(logp - logp[0])
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.0005, n - 1))
    hi_base = np.maximum(open_, close)
    lo_base = np.minimum(open_, close)
    high = hi_base * (1.0 + rng.uniform(0.0005, 0.004, n))
    low = lo_base * (1.0 - rng.uniform(0.0005, 0.004, n))
    volume = rng.uniform(500.0, 2500.0, n) * (1.0 + 0.5 * np.abs(np.sin(t / 17.0)))
    idx = pd.date_range(start, periods=n, freq=TF_FREQ.get(timeframe, "1h"), tz="UTC")
    data = {
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
    }
    if taker_buy:
        data["taker_buy_volume"] = volume * rng.uniform(0.35, 0.65, n)
    df = pd.DataFrame(data, index=idx)
    df.index.name = "timestamp"
    return dl.prepare_ohlcv(df, timeframe) if prepare else df
