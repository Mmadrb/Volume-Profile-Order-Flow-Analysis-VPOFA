"""
vpofa6.features.vp_rolling — CAUSAL volume profile.

THIS IS THE HIGHEST-EV FIX IN THE WHOLE REBUILD.

v5.2 crime (ml_pipeline.py:1727-1745): `build_feature_matrix` computed
poc/vah/val/hvn ONCE from the entire dataframe, then injected those full-
sample statistics into EVERY historical bar. A bar at index 100 "knew" the
POC computed from bars 100..1500. That's future information in features,
which inflates every IC, every accuracy, every reported edge.

Fix: at bar i, compute the volume profile using ONLY bars [i-L+1 .. i].
L = rolling lookback (default 200 bars). This is causal by construction —
no bar's features can see a future bar's price.

Vectorized implementation: we precompute a per-bar histogram of (price-bin,
volume) contributions, then roll-sum across bars. O(N * n_bins) total, not
O(N^2).

A VP at bar i is a histogram over price bins of the volume traded in the
lookback window. POC = bin with max volume. VA = 70% volume band around POC.
HVN = local peaks; HVZ = top-10% bins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


# Canonical column order produced by rolling_volume_profile — exported so
# matrix.py can build the combined feature schema without import gymnastics.
VP_COLUMNS: tuple[str, ...] = (
    "vp_poc", "vp_vah", "vp_val", "vp_va_width",
    "vp_dist_poc_pct", "vp_dist_vah_pct", "vp_dist_val_pct",
    "vp_in_value_area", "vp_nearest_hvn_dist_pct",
    "vp_nearest_hvz_dist_pct", "vp_shape_enc",
)


@dataclass
class VPBar:
    """Volume profile statistics at a single bar — all causal."""
    poc: float           # price of max-volume bin
    vah: float           # value area high (70% band upper)
    val: float           # value area low (70% band lower)
    va_width: float      # vah - val
    hvn_nearest: float   # nearest high-volume-node price to current close
    hvz_nearest: float   # nearest high-volume-zone price to current close
    in_value_area: bool  # is current close within [val, vah]?
    shape: str           # profile shape classifier


def _bin_indices(
    highs: np.ndarray,
    lows: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """For each bar, the (overlapping) bin indices its range touches.

    Returns a list-of-arrays: bar i → array of bin indices.
    Used to distribute volume across the bins a bar's high-low spans.
    """
    n_bins = len(edges) - 1
    out: list[np.ndarray] = []
    for h, l in zip(highs, lows):
        lo_bin = np.searchsorted(edges, l, side="right") - 1
        hi_bin = np.searchsorted(edges, h, side="left")
        lo_bin = max(0, min(lo_bin, n_bins - 1))
        hi_bin = max(0, min(hi_bin, n_bins))
        if hi_bin <= lo_bin:
            hi_bin = lo_bin + 1
        out.append(np.arange(lo_bin, hi_bin))
    return out


def _compute_vp_for_window(
    window_highs: np.ndarray,
    window_lows: np.ndarray,
    window_vols: np.ndarray,
    edges: np.ndarray,
    centers: np.ndarray,
) -> VPBar | None:
    """Compute one VP snapshot from a window of bars (causal by construction)."""
    if len(window_highs) < 20 or window_vols.sum() <= 0:
        return None

    n_bins = len(centers)
    profile = np.zeros(n_bins)
    bin_lists = _bin_indices(window_highs, window_lows, edges)
    rng = np.where(window_highs != window_lows,
                   window_highs - window_lows, 1e-9)

    for i, bins in enumerate(bin_lists):
        # Guard against NaN/inf inputs (a single bad bar must not poison the profile)
        v = window_vols[i]
        r = rng[i]
        if not np.isfinite(v) or not np.isfinite(r) or r <= 0 or len(bins) == 0:
            continue
        # distribute volume uniformly across touched bins, weighted by overlap
        for b in bins:
            lo_edge = edges[b]
            hi_edge = edges[b + 1]
            overlap = max(0.0, min(window_highs[i], hi_edge)
                          - max(window_lows[i], lo_edge))
            profile[b] += v * overlap / r

    total = profile.sum()
    if total <= 0:
        return None

    poc_idx = int(np.argmax(profile))
    poc = centers[poc_idx]

    # Value area: expand from POC until 70% of volume captured.
    target = total * 0.70
    lo = hi = poc_idx
    acc = profile[poc_idx]
    while acc < target:
        up = profile[hi + 1] if hi < n_bins - 1 else 0.0
        dn = profile[lo - 1] if lo > 0 else 0.0
        if up == 0 and dn == 0:
            break
        if up >= dn and hi < n_bins - 1:
            hi += 1; acc += profile[hi]
        elif lo > 0:
            lo -= 1; acc += profile[lo]
        else:
            break
    vah, val = centers[hi], centers[lo]

    # HVN: bins above 60th percentile (local peaks approximated by threshold)
    hvn_mask = profile >= np.percentile(profile, 60)
    hvn_prices = centers[hvn_mask]
    # HVZ: bins above 90th percentile
    hvz_mask = profile >= np.percentile(profile, 90)
    hvz_prices = centers[hvz_mask]

    # Shape classification (rough): compare volume at POC vs tails.
    tail = np.concatenate([profile[:max(1, n_bins//10)],
                           profile[-max(1, n_bins//10):]]).mean()
    ratio = profile[poc_idx] / (tail + 1e-9)
    if ratio > 3.0:
        shape = "P-shape"   # one dominant node
    elif profile[:n_bins//2].sum() > profile[n_bins//2:].sum() * 1.3:
        shape = "b-shape"   # heavy at lows
    elif profile[n_bins//2:].sum() > profile[:n_bins//2].sum() * 1.3:
        shape = "B-shape"   # heavy at highs
    else:
        shape = "D-shape"   # balanced

    return VPBar(
        poc=poc, vah=vah, val=val, va_width=(vah - val),
        hvn_nearest=np.nan, hvz_nearest=np.nan,  # filled per-close below
        in_value_area=False, shape=shape,
    ), hvn_prices, hvz_prices, poc, vah, val


def rolling_volume_profile(
    df: pd.DataFrame,
    lookback: int = 200,
    n_bins: int = 60,
) -> pd.DataFrame:
    """Compute causal per-bar volume profile features.

    Returns a DataFrame indexed like df, with columns:
        vp_poc, vp_vah, vp_val, vp_va_width,
        vp_dist_poc_pct, vp_dist_vah_pct, vp_dist_val_pct,
        vp_in_value_area, vp_nearest_hvn_dist_pct, vp_nearest_hvz_dist_pct,
        vp_shape_enc

    Every column at index i is computed from bars [max(0,i-L+1) .. i] ONLY.
    """
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values
    vols = df["volume"].values
    closes = df["close"].values

    # [Phase-1-audit-adjacent fix, found by tests/test_causality.py]
    # This USED to compute bin edges from the full-series min/max, reasoning
    # in a comment that "using full range is OK because it only defines bin
    # EDGES, not the volume distribution." That reasoning is wrong: POC/VAH/
    # VAL are reported as PRICE values (bin centers), so if the edges shift
    # because a future bar set a new high/low, the SAME historical window's
    # volume distribution gets assigned different bin centers — a bar from
    # the past silently changes value when the future changes. The causality
    # test in tests/test_causality.py caught exactly this: truncating the
    # series changed vp_dist_poc_pct for bars that existed in both runs.
    # Fix: edges are now computed PER WINDOW, from that window's own
    # high/low only — genuinely causal, no full-series statistic anywhere.

    # Pre-allocate outputs
    poc = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    val = np.full(n, np.nan)
    va_width = np.full(n, np.nan)
    dist_poc = np.full(n, np.nan)
    dist_vah = np.full(n, np.nan)
    dist_val = np.full(n, np.nan)
    in_va = np.zeros(n, dtype=float)
    nearest_hvn = np.full(n, np.nan)
    nearest_hvz = np.full(n, np.nan)
    shape_enc = np.full(n, np.nan)

    shape_map = {"P-shape": 1.0, "b-shape": -1.0, "D-shape": 0.0, "B-shape": 0.5}

    for i in range(n):
        if i < 50:   # need a meaningful window
            continue
        start = max(0, i - lookback + 1)
        wh = highs[start:i + 1]
        wl = lows[start:i + 1]
        wv = vols[start:i + 1]

        # Bin edges from THIS WINDOW's own price range only — no bar outside
        # [start, i] may influence where a bin boundary falls.
        w_min = float(wl.min())
        w_max = float(wh.max())
        if w_max <= w_min:
            continue
        w_edges = np.linspace(w_min, w_max, n_bins + 1)
        w_centers = (w_edges[:-1] + w_edges[1:]) / 2

        result = _compute_vp_for_window(wh, wl, wv, w_edges, w_centers)
        if result is None:
            continue
        vp_bar, hvn_prices, hvz_prices, p, vh, vl = result
        close = closes[i]

        poc[i] = p
        vah[i] = vh
        val[i] = vl
        va_width[i] = vh - vl
        dist_poc[i] = (close - p) / p * 100 if p > 0 else np.nan
        dist_vah[i] = (close - vh) / vh * 100 if vh > 0 else np.nan
        dist_val[i] = (close - vl) / vl * 100 if vl > 0 else np.nan
        in_va[i] = float(min(vl, vh) <= close <= max(vl, vh))
        if len(hvn_prices):
            nearest_hvn[i] = np.min(np.abs(close - hvn_prices)) / close * 100 if close > 0 else np.nan
        if len(hvz_prices):
            nearest_hvz[i] = np.min(np.abs(close - hvz_prices)) / close * 100 if close > 0 else np.nan
        shape_enc[i] = shape_map.get(vp_bar.shape, np.nan)

    return pd.DataFrame({
        "vp_poc": poc,
        "vp_vah": vah,
        "vp_val": val,
        "vp_va_width": va_width,
        "vp_dist_poc_pct": dist_poc,
        "vp_dist_vah_pct": dist_vah,
        "vp_dist_val_pct": dist_val,
        "vp_in_value_area": in_va,
        "vp_nearest_hvn_dist_pct": nearest_hvn,
        "vp_nearest_hvz_dist_pct": nearest_hvz,
        "vp_shape_enc": shape_enc,
    }, index=df.index)


def _empty_vp_df(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=list(VP_COLUMNS))
