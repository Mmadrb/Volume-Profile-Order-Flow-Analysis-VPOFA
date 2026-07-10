"""
vpofa6.features.matrix — assemble the full causal feature matrix.

Combines:
  - rolling volume profile (causal — the leakage fix)
  - order-flow (causal)
  - technical + regime (causal, ADX-based)
  - engineered interactions (built ON the causal VP features, not full-sample)

Replaces v5.2 build_feature_matrix (ml_pipeline.py:1695) which:
  - leaked full-sample VP into every bar
  - mixed two regime definitions (rolling-fill in features vs fresh detect_regime
    in backtest)
  - included "lob_real", "vpofa_gates", "multi_tf", "latent" columns hardcoded
    to NaN — dead columns that polluted the feature space

Here every column is real, causal, and contributes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .vp_rolling import rolling_volume_profile, VP_COLUMNS
from .orderflow import compute_orderflow, ORDERFLOW_COLUMNS
from .technical import compute_technical, TECHNICAL_COLUMNS, smoothed_atr

from ..config import STRATEGY

INTERACTION_COLUMNS: tuple[str, ...] = (
    "ix_cvd_x_vawidth",
    "ix_poc_dist_vol_norm",
    "ix_val_atr_ratio",
    "ix_vah_atr_ratio",
    "ix_of_vp_confluence",
)

# Combined canonical column order — stable across the whole package.
# Order matters for model persistence: a trained model's feature_names list
# must map 1:1 onto this tuple.
ALL_FEATURE_COLUMNS: tuple[str, ...] = (
    VP_COLUMNS + ORDERFLOW_COLUMNS + TECHNICAL_COLUMNS + INTERACTION_COLUMNS
)


def build_feature_matrix(
    df: pd.DataFrame,
    vp_lookback: int = 200,
    vp_n_bins: int = 60,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build the full causal feature matrix.

    Returns (features, atr_smoothed, regime_series).
    `features` has column order == ALL_FEATURE_COLUMNS.
    """
    if len(df) < 250:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=str)

    vp = rolling_volume_profile(df, lookback=vp_lookback, n_bins=vp_n_bins)
    of = compute_orderflow(df)
    tc, atr, regime = compute_technical(df)

    # Interactions — built on the CAUSAL vp/tc columns (no full-sample leak)
    ix = pd.DataFrame(index=df.index)
    cvd_s10 = of["of_cvd_slope_10"]
    va_w = vp["vp_va_width"] / atr.replace(0, np.nan)
    dist_poc = vp["vp_dist_poc_pct"]
    rv20 = tc["tc_realized_vol_20"]
    dist_val = vp["vp_dist_val_pct"]
    dist_vah = vp["vp_dist_vah_pct"]
    trend_s = tc["tc_trend_strength_adx"]
    hvn_dist = vp["vp_nearest_hvn_dist_pct"]

    ix["ix_cvd_x_vawidth"] = cvd_s10 * va_w
    ix["ix_poc_dist_vol_norm"] = dist_poc / rv20.replace(0, np.nan)
    ix["ix_val_atr_ratio"] = dist_val * trend_s
    ix["ix_vah_atr_ratio"] = dist_vah * trend_s
    ix["ix_of_vp_confluence"] = cvd_s10 / (hvn_dist + 0.01)

    feats = pd.concat([vp, of, tc, ix], axis=1)

    # Drop warmup rows (no reliable features before lookback)
    warmup = max(vp_lookback, 60)
    feats = feats.iloc[warmup:]
    atr = atr.iloc[warmup:]
    regime = regime.iloc[warmup:]

    feats = feats.reindex(columns=list(ALL_FEATURE_COLUMNS))
    return feats, atr, regime
