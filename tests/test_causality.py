"""
tests/test_causality.py — referenced by vpofa6/synthetic.py's own docstring
since the module was written ("needs data with planted leakage-detectable
structure"), but never existed anywhere in the delivered project
(Phase-1 audit finding #29).

This is the single most important test in this project. The #1 finding in
the Phase-1 audit was that the LEGACY system's volume profile was computed
ONCE over an entire historical window and broadcast identically across every
bar — meaning a bar from a year ago could "see" where price traded far in
its own future. vpofa6/features/vp_rolling.py fixes this with a rolling
window. This test is how you PROVE that fix holds, and how you catch it if
anyone (including an AI agent in a later phase) ever reintroduces the bug.

Method: compute the full feature matrix on a FULL series, then again on a
TRUNCATED prefix of the same series. If feature computation is genuinely
causal (bar i only ever depends on data at or before bar i), the feature
values for any bar that exists in both computations must be IDENTICAL,
because truncating the future must not be able to change the past. If a
future full-sample statistic leaks in, truncating shifts it, and this test
fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vpofa6 import synthetic
from vpofa6.features.matrix import build_feature_matrix
from vpofa6.features.vp_rolling import rolling_volume_profile
from vpofa6.labels import generate_labels


TRUNCATE_AT = 900   # well past the 250-bar minimum + warmup, well before series end
FULL_N = 1500


def _full_and_truncated():
    df_full = synthetic.trending_with_pullback(n=FULL_N, seed=3)
    df_trunc = df_full.iloc[:TRUNCATE_AT].copy()
    feats_full, atr_full, regime_full = build_feature_matrix(df_full)
    feats_trunc, atr_trunc, regime_trunc = build_feature_matrix(df_trunc)
    return feats_full, atr_full, regime_full, feats_trunc, atr_trunc, regime_trunc


def test_feature_matrix_is_causal_truncation_invariant():
    """The core leakage test: features for bars present in both a full and a
    truncated run must match exactly. This is what the original
    ml_dashboard._compute_vp() + ml_pipeline.build_feature_matrix() combo
    would have FAILED, since a full-sample POC/VAH/VAL shifts the moment you
    add or remove bars anywhere in the series, including the past."""
    feats_full, _, _, feats_trunc, _, _ = _full_and_truncated()
    common_idx = feats_full.index.intersection(feats_trunc.index)
    assert len(common_idx) > 100, "test setup produced too little overlap to be meaningful"

    a = feats_full.loc[common_idx]
    b = feats_trunc.loc[common_idx]
    for col in a.columns:
        # NaNs can legitimately appear (e.g. divide-by-zero guards); compare
        # non-NaN values only, but require the NaN pattern itself to match too.
        a_nan = a[col].isna()
        b_nan = b[col].isna()
        assert (a_nan == b_nan).all(), (
            f"column '{col}': NaN pattern differs between full and truncated "
            f"runs — a future-dependent computation is changing where this "
            f"feature is even defined."
        )
        a_vals = a[col][~a_nan].values
        b_vals = b[col][~b_nan].values
        if len(a_vals) == 0:
            continue
        assert np.allclose(a_vals, b_vals, rtol=1e-9, atol=1e-12), (
            f"LEAKAGE: column '{col}' differs between the full-series and "
            f"truncated-series computation for bars that exist in both — "
            f"this bar's feature value depended on data after it."
        )


def test_rolling_volume_profile_specifically_is_causal():
    """Narrower, more direct version of the same test focused on vp_rolling
    alone, since it's the single highest-value fix in the whole rebuild and
    deserves its own dedicated, easy-to-read regression test."""
    df_full = synthetic.trending_with_pullback(n=FULL_N, seed=5)
    df_trunc = df_full.iloc[:TRUNCATE_AT].copy()
    vp_full = rolling_volume_profile(df_full)
    vp_trunc = rolling_volume_profile(df_trunc)

    common_idx = vp_full.index.intersection(vp_trunc.index)
    assert len(common_idx) > 100
    for col in ["vp_dist_poc_pct", "vp_dist_vah_pct", "vp_dist_val_pct"]:
        a = vp_full.loc[common_idx, col].dropna()
        b = vp_trunc.loc[common_idx, col].dropna()
        shared = a.index.intersection(b.index)
        assert np.allclose(a.loc[shared].values, b.loc[shared].values, rtol=1e-9, atol=1e-12), (
            f"LEAKAGE in rolling_volume_profile column '{col}': a bar's POC/VAH/VAL "
            f"distance changed when future bars were removed from the series."
        )


def test_direction_signal_does_not_need_future_bars():
    """direction_signal() decides LONG/SHORT at bar i and must be reproducible
    knowing only bars [0..i] — it is the entry decision, not the label, so
    unlike y_tp_hit it must NEVER need lookahead. (generate_labels()'s
    y_valid legitimately requires future bars to resolve TP/SL — that's what
    a label is — so this test targets direction_signal directly rather than
    going through generate_labels, which would conflate the two concepts.)"""
    df_full = synthetic.trending_with_pullback(n=1200, seed=9)
    feats, atr, _ = build_feature_matrix(df_full)
    df_lbl = df_full.copy()
    df_lbl["atr_smoothed"] = atr

    check_bar = 700
    # Truncate to exactly one bar past check_bar — direction_signal(df, i)
    # must not need anything beyond index i to produce its answer.
    df_trunc = df_lbl.iloc[: check_bar + 1].copy()

    from vpofa6.labels import direction_signal
    full_dir = direction_signal(df_lbl, check_bar)
    trunc_dir = direction_signal(df_trunc, check_bar)
    assert full_dir == trunc_dir, (
        "direction_signal changed when future bars were removed — the entry "
        "decision is depending on data it shouldn't have access to yet."
    )


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
