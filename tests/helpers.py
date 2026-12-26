"""Synthetic OHLCV data with the same columns as the dashboard."""

import numpy as np
import pandas as pd

import ml_pipeline as mp


def make_df(n: int = 650, seed: int = 7, drift: float = 0.0006, vol: float = 0.004) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 100 * np.exp(
        drift * t + 0.05 * np.sin(t / 18) + rng.normal(0, vol, n).cumsum() / 6
    )
    high = close * (1 + rng.uniform(0.001, 0.008, n))
    low = close * (1 - rng.uniform(0.001, 0.008, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    vol_ = rng.uniform(500, 2000, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol_},
        index=idx,
    )

    rng_hl = (df["high"] - df["low"]).replace(0, 1e-9)
    df["buy_vol"] = (df["close"] - df["low"]) / rng_hl * df["volume"]
    df["sell_vol"] = (df["high"] - df["close"]) / rng_hl * df["volume"]
    df["delta"] = df["buy_vol"] - df["sell_vol"]
    df["cvd"] = df["delta"].cumsum()
    df["imb_ratio"] = (df["buy_vol"] / df["sell_vol"].replace(0, 1e-9)).clip(0, 10)
    hl = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"] - df["close"].shift()).abs()
    df["atr"] = pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(14).mean()
    df["atr_smoothed"] = mp.compute_smoothed_atr(df, period=14, smooth=10)
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    typ = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap"] = typ
    df["vwap_sd"] = typ.rolling(20).std()
    dpc = df["close"].pct_change().abs() * 100
    avg_dpc = dpc.rolling(20).mean()
    df["absorption"] = (df["delta"].abs() / df["volume"] > 0.25) & (dpc < avg_dpc * 0.5)
    df["stk_bid"] = (
        (df["imb_ratio"] > 3) & (df["imb_ratio"].shift(1) > 3) & (df["imb_ratio"].shift(2) > 3)
    )
    df["stk_ask"] = (
        (df["imb_ratio"] < 0.33) & (df["imb_ratio"].shift(1) < 0.33) & (df["imb_ratio"].shift(2) < 0.33)
    )
    w = 15
    df["bull_div"] = (df["close"] == df["close"].rolling(w).min()) & (df["cvd"] > df["cvd"].rolling(w).min())
    df["bear_div"] = (df["close"] == df["close"].rolling(w).max()) & (df["cvd"] < df["cvd"].rolling(w).max())
    df["delta_shift_up"] = (df["delta"] > 0) & (df["delta"].shift(1) < 0)
    df["delta_shift_down"] = (df["delta"] < 0) & (df["delta"].shift(1) > 0)
    return df
