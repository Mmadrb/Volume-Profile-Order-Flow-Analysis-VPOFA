"""
vpofa6.labels — cost-adjusted triple-barrier labels, per-timeframe horizon.

Audit findings this fixes:
  1. v5.2 used label_horizon=10 BARS for both 5m and 1d candles (50 min vs
     2 weeks — nonsensical). Here horizon is read from config.TF_SPECS, so
     each TF gets its own (e.g. 24h target = 288×5m / 1×1d).
  2. v5.2 labels ignored transaction costs — tp_hit was computed against
     clean ATR levels. Real trades pay half-spread + fee on entry, so the
     TP must clear that cost before counting as a win. Here entry is shifted
     by the entry cost (half-spread + taker fee), so tp_hit reflects reality.
  3. The direction is decided by the SAME multi-factor rule everywhere
     (labels, backtest, plan) — no more duplicated direction logic across
     ml_pipeline.generate_labels and run_backtest (v5.2:1952 vs :3846).

Direction rule (single source of truth — used by labels AND backtest AND plan):
    score = w_cvd * cvd_slope + w_ma * ma_signal + w_imb * imb_signal
    LONG  if score >= 0 else SHORT
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import STRATEGY, TF_SPECS
from .costs import half_spread_fraction, taker_fee
from .universe import get_meta


def direction_signal(
    df: pd.DataFrame,
    i: int,
    imb_long: float = STRATEGY.imb_long,
    imb_short: float = STRATEGY.imb_short,
) -> str:
    """Multi-factor direction at bar i. Single source of truth.

    w_cvd * cvd_slope(5)  +  w_ma * ma_signal  +  w_imb * imb_signal
    where:
      cvd_slope = mean(diff(cvd[i-5..i]))
      ma_signal = +1 if close[i] > ma20[i] else -1
      imb_signal = +1 if imb_ratio[i] > imb_long, -1 if < imb_short, else 0
    """
    cvd = df["cvd"].values if "cvd" in df.columns else None
    ma20 = df["ma20"].values if "ma20" in df.columns else None
    imb = df["imb_ratio"].values if "imb_ratio" in df.columns else None
    close = df["close"].values

    cvd_slope = 0.0
    if cvd is not None and i >= 5:
        sl = cvd[max(0, i - 5):i]
        if len(sl) > 1:
            cvd_slope = float(np.diff(sl).mean())

    ma_sig = 0.0
    if ma20 is not None and i < len(ma20) and not np.isnan(ma20[i]):
        ma_sig = 1.0 if close[i] > ma20[i] else -1.0

    imb_sig = 0.0
    if imb is not None and i < len(imb) and not np.isnan(imb[i]):
        if imb[i] > imb_long:
            imb_sig = 1.0
        elif imb[i] < imb_short:
            imb_sig = -1.0

    score = (STRATEGY.w_cvd * cvd_slope
             + STRATEGY.w_ma * ma_sig
             + STRATEGY.w_imb * imb_sig)
    return "LONG" if score >= 0 else "SHORT"


def generate_labels(
    df: pd.DataFrame,
    timeframe: str,
    symbol: str = "",
    exchange: str = "binance",
) -> pd.DataFrame:
    """Triple-barrier labels with cost-adjusted entry.

    Returns DataFrame with columns:
      y_tp_hit       : 1.0 if TP touched before SL within horizon (cost-adjusted)
      y_direction    : +1 / -1 (forward return sign past threshold)
      y_return       : forward log-return at horizon
      y_valid        : bool — label is computable at this bar
      y_direction_rule: "LONG"/"SHORT" — the rule-based direction at entry
    Indexed like df.
    """
    spec = TF_SPECS[timeframe]
    horizon = spec.label_horizon_bars
    n = len(df)

    meta = get_meta(symbol)
    category = meta.category if meta else "major"

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values

    # ATR for stop/target distances — smoothed, from df if present
    if "atr_smoothed" in df.columns:
        atrs = df["atr_smoothed"].values
    elif "atr" in df.columns:
        atrs = df["atr"].values
    else:
        atrs = np.full(n, np.nan)

    # Entry cost fraction: half-spread + taker fee. Shifts the effective
    # entry against the direction (longs enter higher, shorts lower).
    entry_cost_frac = half_spread_fraction(timeframe, category) + taker_fee(exchange)

    y_tp = np.full(n, np.nan)
    y_dir = np.full(n, np.nan)
    y_ret = np.full(n, np.nan)
    y_valid = np.zeros(n, dtype=bool)
    y_dir_rule = np.array([""] * n, dtype=object)

    for i in range(n - horizon):
        entry_raw = closes[i]
        atr_i = atrs[i]
        if np.isnan(atr_i) or atr_i <= 0:
            continue

        direction = direction_signal(df, i)
        y_dir_rule[i] = direction

        # Cost-adjusted effective entry.
        # Long: pay half-spread+fee → effective entry = entry * (1 + cost)
        # Short: receive bid minus fee → effective entry = entry * (1 - cost)
        if direction == "LONG":
            eff_entry = entry_raw * (1.0 + entry_cost_frac)
            sl = eff_entry - STRATEGY.sl_atr_mult * atr_i
            tp = eff_entry + STRATEGY.tp_atr_mult * atr_i
        else:
            eff_entry = entry_raw * (1.0 - entry_cost_frac)
            sl = eff_entry + STRATEGY.sl_atr_mult * atr_i
            tp = eff_entry - STRATEGY.tp_atr_mult * atr_i

        tp_hit = 0.0
        for j in range(i + 1, min(i + 1 + horizon, n)):
            h, l = highs[j], lows[j]
            if direction == "LONG":
                if l <= sl:
                    break          # SL first → loss
                if h >= tp:
                    tp_hit = 1.0   # TP first → win
                    break
            else:
                if h >= sl:
                    break
                if l <= tp:
                    tp_hit = 1.0
                    break

        fwd_ret = float(np.log(closes[i + horizon] / entry_raw))
        y_ret[i] = fwd_ret
        y_tp[i] = tp_hit
        y_dir[i] = 1.0 if fwd_ret > 1e-4 else (-1.0 if fwd_ret < -1e-4 else 0.0)
        y_valid[i] = True

    return pd.DataFrame({
        "y_tp_hit": y_tp,
        "y_direction": y_dir,
        "y_return": y_ret,
        "y_valid": y_valid,
        "y_direction_rule": y_dir_rule,
    }, index=df.index)
