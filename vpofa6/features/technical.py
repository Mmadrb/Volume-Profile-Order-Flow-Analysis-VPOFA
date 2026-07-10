"""
vpofa6.features.technical — causal technical features + regime detection.

The big fix here is REGIME DETECTION. v5.2's detect_regime (ml_pipeline.py
:1375) fit a linear regression on RAW CLOSE vs time-index and used R² as
"trend strength." R² of price-vs-index is dominated by the price LEVEL, not
the trend — it mislabels constantly on trending-but-volatile assets.

Correct approach: ADX-style trend strength computed on TRUE RANGE (range-
based, not index-based) + volatility regime from realized vol vs its own
median. Direction comes from a moving-average crossover, not from R² sign.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import STRATEGY, TF_SPECS

TECHNICAL_COLUMNS: tuple[str, ...] = (
    "tc_log_ret_1", "tc_log_ret_3", "tc_log_ret_5", "tc_log_ret_10", "tc_log_ret_20",
    "tc_realized_vol_5", "tc_realized_vol_20",
    "tc_hl_range_atr", "tc_momentum_10", "tc_close_vs_open_pct",
    "tc_ma_ratio_20_50", "tc_atr_pct", "tc_rsi_14", "tc_bb_position",
    "tc_trend_strength_adx", "tc_ma_signal", "tc_regime_enc",
    "tc_vol_regime_pct", "tc_vol_trend",
)


def smoothed_atr(df: pd.DataFrame, period: int = 14, smooth: int = 10) -> pd.Series:
    """ATR + SMA smoothing. Period from STRATEGY.atr_period, smooth from STRATEGY.atr_smooth."""
    hl = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"] - df["close"].shift()).abs()
    atr = pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(period).mean()
    return atr.rolling(smooth).mean() if smooth > 1 else atr


def raw_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"] - df["close"].shift()).abs()
    return pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(period).mean()


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX trend strength (Wilder). Returns ADX in [0, ~100].

    Higher = stronger trend (either direction). Direction is NOT encoded here —
    that's tc_ma_signal's job.
    """
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    atr = raw_atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(period).mean() / atr
    minus_di = 100 * minus_dm.rolling(period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()


def detect_regime_series(df: pd.DataFrame, lookback: int = 50) -> pd.Series:
    """Per-bar regime classification: TRENDING_UP / TRENDING_DOWN / RANGING / VOLATILE.

    Vectorized and causal (no per-bar Python loop — replaces v5.2's O(n^2)
    detect_regime(df.iloc[:i+1]) call inside the backtest).

    Logic:
      - ADX > 25  → trending; direction from MA(20) vs MA(50)
      - realized_vol > 1.5 × median(realized_vol, 200) → VOLATILE (overrides trend)
      - else → RANGING
    """
    adx = _adx(df, 14)
    ma20 = df["close"].rolling(20).mean()
    ma50 = df["close"].rolling(50).mean()
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv20 = log_ret.rolling(20).std()
    rv_median = log_ret.rolling(200).std().rolling(50).median()

    regime = pd.Series("RANGING", index=df.index, dtype=str)

    is_volatile = (rv20 > rv_median * 1.5) & rv_median.notna()
    regime[is_volatile] = "VOLATILE"

    is_trending = (adx > 25) & ~is_volatile
    up = is_trending & (ma20 > ma50)
    dn = is_trending & (ma20 < ma50)
    regime[up] = "TRENDING_UP"
    regime[dn] = "TRENDING_DOWN"

    # Warmup mask — first `lookback` bars are unreliable
    warmup = df.index[:lookback]
    regime.loc[warmup] = "UNKNOWN"
    return regime


REGIME_ENCODINGS: dict[str, float] = {
    "UNKNOWN": np.nan,
    "RANGING": 0.0,
    "VOLATILE": 1.0,
    "TRENDING_UP": 2.0,
    "TRENDING_DOWN": 3.0,
}


def compute_technical(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal technical features."""
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    for w in (1, 3, 5, 10, 20):
        out[f"tc_log_ret_{w}"] = log_ret if w == 1 else np.log(close / close.shift(w))
    for w in (5, 20):
        out[f"tc_realized_vol_{w}"] = log_ret.rolling(w).std()

    atr = smoothed_atr(df, STRATEGY.atr_period, STRATEGY.atr_smooth)
    out["tc_atr_pct"] = atr / close.replace(0, np.nan) * 100
    out["tc_hl_range_atr"] = (df["high"] - df["low"]) / atr.replace(0, np.nan)
    out["tc_momentum_10"] = np.log(close / close.shift(10))
    out["tc_close_vs_open_pct"] = (close - df["open"]) / df["open"].replace(0, np.nan) * 100

    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    out["tc_ma_ratio_20_50"] = (ma20 / ma50.replace(0, np.nan) - 1) * 100
    out["tc_ma_signal"] = (ma20 - ma50) / atr.replace(0, np.nan)  # direction-magnitude

    # RSI (Wilder)
    dc = close.diff()
    gains = dc.clip(lower=0).rolling(STRATEGY.atr_period).mean()
    losses = (-dc.clip(upper=0)).rolling(STRATEGY.atr_period).mean()
    out["tc_rsi_14"] = 100 - 100 / (1 + gains / losses.replace(0, np.nan))

    # Bollinger position
    bb_mean = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_lo = bb_mean - 2 * bb_std
    bb_hi = bb_mean + 2 * bb_std
    out["tc_bb_position"] = (close - bb_lo) / (bb_hi - bb_lo).replace(0, np.nan)

    # ADX trend strength (the regime fix)
    out["tc_trend_strength_adx"] = _adx(df, 14)

    # Regime as encoded categorical
    regime = detect_regime_series(df, lookback=50)
    out["tc_regime_enc"] = regime.map(REGIME_ENCODINGS).astype(float)

    # Volume regime + vol trend
    out["tc_vol_regime_pct"] = df["volume"].rolling(50).rank(pct=True) * 100
    vol_early = log_ret.rolling(20).std().shift(10)
    vol_late = log_ret.rolling(10).std()
    out["tc_vol_trend"] = (vol_late / vol_early.replace(0, np.nan) - 1).fillna(0)

    return out.reindex(columns=list(TECHNICAL_COLUMNS)), atr, regime
