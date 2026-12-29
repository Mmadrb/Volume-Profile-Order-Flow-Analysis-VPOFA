"""Core pipeline tests: splits, no look-ahead, label rule, backtest rule."""

import numpy as np
import pandas as pd

import ml_pipeline as mp
from helpers import make_df


def test_walk_forward_splits_have_embargo():
    splits = mp.purged_walk_forward_splits(535, 5, 10, 200, 50)
    assert len(splits) == 5
    for tr, te in splits:
        assert tr.max() < te.min()
        assert te.min() - tr.max() > 10
        assert len(tr) >= 200 and len(te) >= 50
    assert mp.purged_walk_forward_splits(335, 5, 10, 200, 50) == []


def test_future_bars_do_not_change_past_features_or_labels():
    cfg = mp.MLConfig()
    df = make_df()
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)

    cut = len(df) - 40
    df2 = df.copy()
    tail = df.index[cut:]
    df2.loc[tail, "close"] = df2.loc[tail, "close"] * 1.40
    df2.loc[tail, "high"] = df2.loc[tail, "high"] * 1.45
    df2.loc[tail, "low"] = df2.loc[tail, "low"] * 1.35
    df2.loc[tail, "open"] = df2.loc[tail, "open"] * 1.40
    df2.loc[tail, "volume"] = df2.loc[tail, "volume"] * 3.0
    X2 = mp.build_feature_matrix(df2, None, cfg)
    y2 = mp.generate_labels(df2, cfg)

    before = X.index[X.index < df.index[cut]]
    for col in X.columns:
        a = X.loc[before, col].to_numpy(dtype=float)
        b = X2.reindex(before)[col].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-9), col

    lab_before = y.index[: cut - int(cfg.label_horizon) - 1]
    a = y.loc[lab_before, "y_tp_hit"].to_numpy(dtype=float)
    b = y2.reindex(lab_before)["y_tp_hit"].to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True)


def test_live_and_training_features_match_with_rolling_vp():
    cfg = mp.MLConfig()
    df = make_df()
    vp = mp.compute_vp(df, max_bars=cfg.vp_window_bars)
    X = mp.build_feature_matrix(df, vp, cfg)
    live = mp.engineer_features(df, vp, signal=None, cfg=cfg)
    row = X.iloc[-1]
    for f in ("dist_poc_pct", "dist_vah_pct", "dist_val_pct", "in_value_area",
              "va_width_atr", "nearest_hvn_dist_pct", "nearest_hvz_dist_pct",
              "va_position", "regime_persistence", "is_ranging", "vol_trend",
              "rsi_14", "trend_strength", "add_rate_proxy"):
        a, b = float(live[f]), float(row[f])
        if np.isnan(a) and np.isnan(b):
            continue
        assert abs(a - b) <= 1e-6 * max(1.0, abs(b)), f


def test_labels_follow_the_live_signal_rule():
    cfg = mp.MLConfig()
    df = make_df()
    y = mp.generate_labels(df, cfg)
    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df["atr_smoothed"].to_numpy(dtype=float)

    checked = 0
    for i in range(60, len(df) - int(cfg.label_horizon) - 1):
        vp_i = mp.compute_vp_at(df, i, max_bars=cfg.vp_window_bars)
        sigs = mp.generate_vp_signals(closes[i], vp_i, atrs[i])
        if not sigs:
            continue
        checked += 1
        best = max(sigs, key=lambda s: float(s["rr"]))
        slip = closes[i] * cfg.backtest_slippage_bps / 10000
        if best["dir"] == "LONG":
            sl_check, tp_check = best["stop"] + slip, best["tp1"] + slip
        else:
            sl_check, tp_check = best["stop"] - slip, best["tp1"] - slip
        expected = 0
        for j in range(i + 1, min(i + 1 + int(cfg.label_horizon), len(df))):
            if best["dir"] == "LONG":
                if lows[j] <= sl_check:
                    expected = 0
                    break
                if highs[j] >= tp_check:
                    expected = 1
                    break
            else:
                if highs[j] >= sl_check:
                    expected = 0
                    break
                if lows[j] <= tp_check:
                    expected = 1
                    break
        assert int(y["y_tp_hit"].iloc[i]) == expected, f"bar {i}"
    assert checked >= 5


def test_training_and_backtest_mirror_the_signal_rule():
    cfg = mp.MLConfig()
    df = make_df()
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    assert len(trained.fold_results) == 5
    assert all(fr.regime != "UNKNOWN" for fr in trained.fold_results)
    assert isinstance(trained.oof_scores, pd.Series)
    assert trained.oof_scores.notna().sum() > 250

    res = mp.run_backtest(df, trained, None, cfg)
    assert len(res.equity_curve) > 10
    assert all(np.isfinite(x) for x in res.equity_curve)

    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr_smoothed"].to_numpy(dtype=float)
    for t in res.trade_log:
        # Signal bar, then entry at the NEXT bar close (same rule as paper).
        i = int(df.index.get_loc(t["signal_time"]))
        assert int(df.index.get_loc(t["entry_time"])) == i + 1
        assert t["entry_time"] > t["signal_time"]
        vp_i = mp.compute_vp_at(df, i, max_bars=cfg.vp_window_bars)
        sigs = mp.generate_vp_signals(closes[i], vp_i, atrs[i])
        best = max(sigs, key=lambda s: float(s["rr"]))
        assert t["direction"] == best["dir"]
        assert t["level"] == best["level"]
        assert float(t["ml_score"]) >= cfg.min_ml_score
        c = float(df["close"].iloc[i + 1])
        # Entry is the next close plus random adverse slippage N(0, 5 bps).
        # 20 bps is 4 standard deviations, so a valid fill never exceeds it.
        assert abs(t["entry"] - c) / c <= 0.002
    for a, b in zip(res.trade_log, res.trade_log[1:]):
        assert b["entry_time"] >= a["exit_time"]


def test_small_training_reports_needed_candles():
    cfg = mp.MLConfig()
    df = make_df(330)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg)
    assert not trained.is_valid
    assert "Not enough data" in trained.error
