"""
vpofa6.features.orderflow — causal order-flow features.

All vectorized pandas ops using only present-and-past data (rolling, shift,
cumsum). Nothing here looks forward.

Replaces the order-flow logic that v5.2 scattered between ml_dashboard._compute_of
and ml_pipeline.build_feature_matrix. Here it's in one place, fully causal,
and produces a stable column set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORDERFLOW_COLUMNS: tuple[str, ...] = (
    "of_delta_zscore", "of_delta_ma_ratio",
    "of_cvd_slope_3", "of_cvd_slope_10",
    "of_bull_div_flag", "of_bear_div_flag",
    "of_stk_bid_5bar", "of_stk_ask_5bar",
    "of_absorption_5bar",
    "of_delta_shift_up_5bar", "of_delta_shift_down_5bar",
    "of_imb_ratio", "of_imb_ratio_ma5",
    "of_buy_pressure_ratio",
    "of_depth_imbalance",
    "of_order_flow_toxicity",
    "of_amihud_illiquidity",
)


def compute_orderflow(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal order-flow features. df must have OHLCV.

    Returns a DataFrame with ORDERFLOW_COLUMNS, indexed like df.
    """
    out = pd.DataFrame(index=df.index)
    rng = (df["high"] - df["low"]).replace(0, 1e-9)

    # Buy/sell volume decomposition (causal: uses only current bar's OHLC)
    buy_vol = (df["close"] - df["low"]) / rng * df["volume"]
    sell_vol = (df["high"] - df["close"]) / rng * df["volume"]
    delta = buy_vol - sell_vol
    cvd = delta.cumsum()

    # Delta statistics (rolling — causal)
    d_mean20 = delta.rolling(20).mean()
    d_std20 = delta.rolling(20).std().replace(0, np.nan)
    out["of_delta_zscore"] = (delta - d_mean20) / d_std20
    out["of_delta_ma_ratio"] = delta / d_mean20.replace(0, np.nan)

    # CVD slopes
    out["of_cvd_slope_3"] = cvd.diff().rolling(3).mean()
    out["of_cvd_slope_10"] = cvd.diff().rolling(10).mean()

    # Imbalance ratio + MA
    imb = (buy_vol / sell_vol.replace(0, 1e-9)).clip(0, 10)
    out["of_imb_ratio"] = imb
    out["of_imb_ratio_ma5"] = imb.rolling(5).mean()

    # Buy pressure (causal rolling)
    bv_sum = buy_vol.rolling(5).sum()
    sv_sum = sell_vol.rolling(5).sum()
    out["of_buy_pressure_ratio"] = bv_sum / (bv_sum + sv_sum).replace(0, np.nan)

    # Depth imbalance (single bar)
    bv_c = buy_vol; sv_c = sell_vol
    out["of_depth_imbalance"] = bv_c / (bv_c + sv_c).replace(0, np.nan) - 0.5

    # Toxicity & illiquidity (causal — uses current bar only)
    out["of_order_flow_toxicity"] = delta.abs() / df["volume"].replace(0, np.nan)
    log_ret = np.log(df["close"] / df["close"].shift(1))
    out["of_amihud_illiquidity"] = log_ret.abs() / df["volume"].replace(0, np.nan) * 1e6

    # Flag features (rolling max/sum over 5 bars — causal)
    dpc = df["close"].pct_change().abs() * 100
    avg_dpc = dpc.rolling(20).mean()
    absorption = ((delta.abs() / df["volume"].replace(0, np.nan) > 0.25)
                  & (dpc < avg_dpc * 0.5))

    w = 15
    bull_div = ((df["close"] == df["close"].rolling(w).min())
                & (cvd > cvd.rolling(w).min()))
    bear_div = ((df["close"] == df["close"].rolling(w).max())
                & (cvd < cvd.rolling(w).max()))
    stk_bid = ((imb > 3) & (imb.shift(1) > 3) & (imb.shift(2) > 3))
    stk_ask = ((imb < 0.33) & (imb.shift(1) < 0.33) & (imb.shift(2) < 0.33))
    delta_up = (delta > 0) & (delta.shift(1) < 0)
    delta_dn = (delta < 0) & (delta.shift(1) > 0)

    out["of_bull_div_flag"] = bull_div.rolling(5).max().astype(float)
    out["of_bear_div_flag"] = bear_div.rolling(5).max().astype(float)
    out["of_stk_bid_5bar"] = stk_bid.rolling(5).sum().astype(float)
    out["of_stk_ask_5bar"] = stk_ask.rolling(5).sum().astype(float)
    out["of_absorption_5bar"] = absorption.rolling(5).sum().astype(float)
    out["of_delta_shift_up_5bar"] = delta_up.rolling(5).sum().astype(float)
    out["of_delta_shift_down_5bar"] = delta_dn.rolling(5).sum().astype(float)

    return out.reindex(columns=list(ORDERFLOW_COLUMNS))
