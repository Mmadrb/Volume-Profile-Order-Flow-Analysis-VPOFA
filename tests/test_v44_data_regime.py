"""v4.4 tests: data layer, provenance, validation and regime detection."""

import numpy as np
import pandas as pd
import pytest

import data_layer as dl
import regime_engine as re_
from synthetic import make_clean_df


# ── Data layer ───────────────────────────────────────────────────────────────

def test_validate_clean_data_passes():
    df = make_clean_df(120, timeframe="1h")
    rep = dl.validate_ohlcv(df, "1h", "BTCUSDT")
    assert rep.ok and not rep.errors, rep.errors
    assert rep.counts["duplicates"] == 0 and rep.counts["gaps"] == 0
    assert rep.counts["invalid_high_low"] == 0
    assert rep.rows == 120


def test_validation_reports_problems_without_repairing():
    df = make_clean_df(120, timeframe="1h", prepare=False)
    bad = df.copy()
    # Duplicate, gap, invalid high/low, negative volume, non-finite price.
    bad = pd.concat([bad.iloc[:50], bad.iloc[49:]])
    bad.iloc[10, bad.columns.get_loc("high")] = bad["low"].iloc[10] - 1.0
    bad.iloc[20, bad.columns.get_loc("volume")] = -5.0
    bad.iloc[30, bad.columns.get_loc("close")] = np.nan
    bad = bad.drop(bad.index[60:63])
    before = bad.copy()
    rep = dl.validate_ohlcv(bad, "1h", "TEST")
    assert not rep.ok
    text = " ".join(rep.errors)
    assert "Duplicate" in text
    assert "High < Low" in text or "outside High-Low" in text
    assert "Non-positive" in text or "Non-finite" in text
    assert "Negative volume" in text
    assert rep.counts["gaps"] >= 1
    # The validator does not silently change the frame.
    pd.testing.assert_frame_equal(bad, before)


def test_validation_timezone_staleness_incomplete_and_jumps():
    df = make_clean_df(60, timeframe="1h", prepare=False)
    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    rep = dl.validate_ohlcv(naive, "1h", "TEST")
    assert not rep.ok and any("UTC" in e for e in rep.errors)

    jump = df.copy()
    jump.iloc[-1, jump.columns.get_loc("close")] *= 1.8
    jump.iloc[-1, jump.columns.get_loc("high")] = max(
        jump["high"].iloc[-1], jump["close"].iloc[-1] * 1.01)
    rep_j = dl.validate_ohlcv(jump, "1h", "TEST")
    assert rep_j.ok and rep_j.counts["price_jumps"] >= 1
    assert any("move more" in w for w in rep_j.warnings)

    now = df.index[-1] + pd.Timedelta(hours=10)
    rep_s = dl.validate_ohlcv(df, "1h", "TEST", now=now, check_staleness=True)
    assert any("stale" in w.lower() for w in rep_s.warnings)

    # Now before the last bar closes -> incomplete candle warning.
    now_open = df.index[-1] + pd.Timedelta(minutes=30)
    rep_o = dl.validate_ohlcv(df, "1h", "TEST", now=now_open)
    assert rep_o.checks["incomplete_last_bar"] is True
    assert any("open" in w.lower() for w in rep_o.warnings)


def test_order_flow_provenance_trade_derived_vs_proxy_vs_unavailable():
    proxy = make_clean_df(80, timeframe="1h")
    assert proxy.attrs["order_flow_source"] == dl.PROVENANCE_OHLCV_PROXY
    prov = dl.order_flow_provenance(proxy.columns)
    assert prov["delta"] == dl.PROVENANCE_OHLCV_PROXY
    assert dl.order_flow_provenance(["delta"])["cvd"] == dl.PROVENANCE_UNAVAILABLE

    real = make_clean_df(80, timeframe="1h", taker_buy=True)
    assert real.attrs["order_flow_source"] == dl.PROVENANCE_TRADE_DERIVED
    assert (real["buy_vol"] >= 0).all() and (real["sell_vol"] >= 0).all()
    assert np.allclose(real["buy_vol"] + real["sell_vol"], real["volume"], atol=1e-6)


def test_dataset_hash_version_and_storage_separation(tmp_path):
    layer = dl.DataLayer(root=tmp_path)
    raw = make_clean_df(90, timeframe="1h", prepare=False)
    prepared = dl.prepare_ohlcv(raw, "1h")
    h1 = dl.frame_hash(prepared)
    h2 = dl.frame_hash(prepared.copy())
    assert h1 == h2 and len(h1) == 64
    prepared2 = prepared.copy()
    prepared2.iloc[10, prepared2.columns.get_loc("close")] *= 1.01
    assert dl.frame_hash(prepared2) != h1
    assert dl.dataset_version(prepared, "1h", "BTCUSDT").endswith(h1[:16])

    raw_path = layer.save_raw("BTCUSDT", "1h", raw)
    proc_path, meta_path = layer.save_processed("BTCUSDT", "1h", prepared)
    assert raw_path.exists() and proc_path.exists() and meta_path.exists()
    assert "delta" not in pd.read_csv(raw_path).columns
    loaded = layer.load("BTCUSDT", "1h")
    assert {"delta", "atr_smoothed", "vwap"}.issubset(loaded.columns)
    assert loaded.attrs["order_flow_source"] == dl.PROVENANCE_OHLCV_PROXY
    meta = layer.load_meta("BTCUSDT", "1h")
    assert meta["data_hash"] == h1 and meta["rows"] == 90
    assert layer.list_datasets()[0]["dataset_version"] == dl.dataset_version(prepared, "1h", "BTCUSDT")


# ── Regime features and leakage ──────────────────────────────────────────────

def test_regime_features_are_causal():
    df = make_clean_df(260, timeframe="1h")
    feats = re_.build_regime_features(df, include_vp=False)
    cut = 200
    df2 = df.copy()
    cols = ["open", "high", "low", "close", "volume"]
    df2.loc[df2.index[cut:], cols] = df2.loc[df2.index[cut:], cols].astype(float) * 1.5
    feats2 = re_.build_regime_features(df2, include_vp=False)
    before = feats.index[:cut]
    for col in feats.columns:
        a = feats.loc[before, col].to_numpy(dtype=float)
        b = feats2.loc[before, col].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-9), col


def test_labels_and_rule_detector_contract():
    df = make_clean_df(400, timeframe="1h")
    feats = re_.build_regime_features(df, include_vp=False)
    labels = re_.label_regime(feats)
    assert set(labels.dropna().unique()) <= set(re_.REGIMES)
    assert labels.notna().sum() > 250
    det = re_.RuleRegimeDetector(min_confidence=0.45)
    res = det.predict_row(feats.iloc[-1])
    assert res.regime in re_.REGIMES
    assert abs(sum(res.probabilities.values()) - 1.0) < 1e-9
    assert 0.0 <= res.confidence <= 1.0
    if res.regime == "UNCERTAIN":
        assert res.uncertain
    else:
        assert res.confidence >= 0.45 and not res.uncertain
    # Very low confidence is forced to UNCERTAIN
    low = re_.result_from_probs(
        {"TRENDING_UP": 0.21, "TRENDING_DOWN": 0.20, "RANGING": 0.20,
         "HIGH_VOLATILITY": 0.20, "UNCERTAIN": 0.19}, min_confidence=0.5)
    assert low.regime == "UNCERTAIN" and low.uncertain


def test_walk_forward_predictions_are_out_of_sample_lgbm():
    df = make_clean_df(460, timeframe="1h", seed=9)
    feats = re_.build_regime_features(df, include_vp=False)
    labels = re_.label_regime(feats)
    wf = re_.walk_forward_regime_predictions(
        df, "lightgbm", features=feats, labels=labels, n_folds=2,
        embargo_bars=5, min_train=150, min_test=40, min_confidence=0.45,
        n_estimators=50, num_leaves=7, min_child_samples=20, calibrate=False,
    )
    preds = wf.predictions
    assert len(wf.fold_results) == 2
    # Test fold rows never appear in that fold's training rows.
    valid_idx = feats.notna().any(axis=1) & labels.notna()
    Xv = feats.loc[valid_idx]
    splits = __import__("ml_pipeline").purged_walk_forward_splits(
        len(Xv), 2, 5, 150, 40)
    for k, (tr, te) in enumerate(splits):
        fold_rows = preds[preds["fold"] == k].index
        assert set(fold_rows) == set(Xv.index[te])
        assert set(fold_rows).isdisjoint(set(Xv.index[tr]))
    prob_cols = [f"prob_{r}" for r in re_.REGIMES]
    assert np.allclose(preds[prob_cols].sum(axis=1), 1.0, atol=1e-6)
    m = wf.metrics
    for key in ("accuracy", "macro_f1", "confusion_matrix", "persistence",
                "transition_frequency", "brier_score", "log_loss", "uncertain_rate"):
        assert key in m
    assert 0.0 <= m["accuracy"] <= 1.0
    assert wf.models[0].feature_importance_
    # Reject invalid configuration clearly.
    with pytest.raises(ValueError, match="Not enough valid rows"):
        re_.walk_forward_regime_predictions(
            df, "lightgbm", features=feats, labels=labels, n_folds=5,
            min_train=200, min_test=50)


def test_hmm_is_causal_and_states_are_interpreted():
    df = make_clean_df(360, timeframe="1h", seed=4)
    feats = re_.build_regime_features(df, include_vp=False)
    valid = feats["adx_14"].notna()
    X = feats.loc[valid]
    y = re_.label_regime(X)
    hmm = re_.HMMRegimeDetector(n_states=3, min_confidence=0.3, n_iter=12)
    hmm.fit(X, y)
    assert len(hmm.state_map_) == 3
    assert set(hmm.state_map_.values()) <= set(re_.REGIMES)
    tm = hmm.transition_matrix_
    assert tm.shape == (3, 3)
    assert np.allclose(tm.sum(axis=1), 1.0, atol=1e-6)
    probs = hmm.predict_proba(X)
    assert list(probs.columns) == re_.REGIMES
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    # Causal filtering: adding future rows must not change past probabilities.
    k = 220
    p_first = hmm.predict_proba(X.iloc[:k])
    p_full = hmm.predict_proba(X)
    assert np.allclose(p_first.to_numpy(), p_full.iloc[:k].to_numpy(), atol=1e-9)
    series = hmm.predict_series(X.iloc[:60])
    assert set(series["regime"]) <= set(re_.REGIMES)


def test_regime_metrics_perfect_prediction():
    y = ["TRENDING_UP"] * 10 + ["RANGING"] * 10
    probs = np.array([[1.0, 0, 0, 0, 0]] * 10 + [[0, 0, 1.0, 0, 0]] * 10)
    m = re_.regime_metrics(y, y, probs)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["persistence"] == pytest.approx(18 / 19)
    assert m["brier_score"] == pytest.approx(0.0, abs=1e-9)
    assert m["detection_delay_bars"] == 0.0
