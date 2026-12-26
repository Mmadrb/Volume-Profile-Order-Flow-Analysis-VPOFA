"""v4.3.1 Phase 2 & 4 tests: Kronos honesty, drift groups, model checksum, metrics."""

import numpy as np
import pandas as pd
import pytest

import decision_engine as de
import kronos_engine as ke
import ml_pipeline as mp
import storage
from helpers import make_df


def _kronos_good(**over):
    base = {
        "kronos_exp_ret_pct": 1.0,
        "kronos_ret_1_pct": 0.1,
        "kronos_up_prob": 0.80,
        "kronos_uncertainty_pct": 0.5,
        "kronos_range_pct": 1.2,
        "kronos_dd_pct": 0.1,
        "kronos_vol_ratio": 1.0,
        "kronos_bull_frac": 1.0,
        "kronos_edge": 2.0,
        "kronos_exp_high_pct": 1.2,
        "kronos_exp_low_pct": -0.1,
        "kronos_path_dispersion_pct": 0.0,
    }
    base.update(over)
    return base


def test_wilson_interval_and_small_sample_share():
    lo, hi = ke.wilson_interval(8, 8)
    assert 0.6 < lo < 1.0 and hi == pytest.approx(1.0)
    lo2, hi2 = ke.wilson_interval(4, 8)
    assert lo2 < 0.5 < hi2
    assert ke.wilson_interval(0, 0) == (None, None)
    # Default config asks for 8 sampled paths.
    assert mp.MLConfig().kronos_sample_count == 8


def test_evaluation_has_brier_logloss_and_reliability():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(60):
        p = 0.2 + 0.6 * (i % 5) / 4.0
        up = 1.0 if rng.random() < p else -1.0
        rows.append({"expected_ret_pct": (0.8 if p >= 0.5 else -0.8),
                     "realized_ret_pct": up, "up_prob": p, "edge": 1.0,
                     "uncertainty_pct": 0.5})
    ev = ke.evaluate_kronos_forecasts(rows, round_trip_cost_pct=0.30)
    assert ev["n_calibration"] == 60
    assert ev["reliable"] is False          # n < 200
    assert 0.0 <= ev["brier_score"] <= 1.0
    assert ev["log_loss"] > 0.0
    rel = ev["reliability"]
    assert len(rel) == 5
    assert sum(b["n"] for b in rel) == 60
    for b in rel:
        if b["n"]:
            assert 0.0 <= b["mean_predicted"] <= 1.0
            assert 0.0 <= b["realized_freq"] <= 1.0


def test_calibration_fit_needs_200_rows_and_applies_in_gate():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(50):
        y = 1.0 if rng.random() < 0.6 else -1.0
        rows.append({"expected_ret_pct": 1.0 * y, "realized_ret_pct": y,
                     "edge": 1.0 * y, "up_prob": 0.7})
    assert ke.fit_probability_calibration(rows) is None      # too small

    rows = []
    for i in range(240):
        up = 1.0 if rng.random() < 0.65 else -1.0
        rows.append({"expected_ret_pct": 1.0 * up, "realized_ret_pct": up,
                     "edge": 1.0 * up, "up_prob": 0.65 if up > 0 else 0.35})
    cal = ke.fit_probability_calibration(rows)
    assert cal is not None
    assert cal["version"] == ke.CALIBRATION_VERSION and cal["n"] == 240
    p = ke.apply_probability_calibration(1.0, 1.0, cal)
    assert 0.5 < p <= 1.0
    p_down = ke.apply_probability_calibration(-1.0, -1.0, cal)
    assert 0.0 <= p_down < 0.5

    # Calibration map replaces the raw path share in the gate.
    cfg = mp.MLConfig(use_kronos=True)
    low_share = _kronos_good(kronos_up_prob=0.01)      # raw share too low
    ok_raw, reasons_raw, _ = de.kronos_check("LONG", low_share, 1.0, 100.0, cfg)
    assert not ok_raw and any("path share" in r for r in reasons_raw)
    cal_strong = {"version": 1, "features": ["expected_ret_pct", "edge"],
                  "coef": [1.0, 0.5], "intercept": 0.0, "n": 300, "created_at": "x"}
    ok_cal, reasons_cal, _ = de.kronos_check("LONG", low_share, 1.0, 100.0, cfg,
                                             calibration=cal_strong)
    assert ok_cal, reasons_cal


def test_feature_flags_split_features_and_gate():
    cfg = mp.MLConfig(use_kronos=True, kronos_use_features=False, kronos_use_gate=True)
    df = make_df().tail(250).copy()
    vp = mp.compute_vp(df, max_bars=160)

    class _FcGood:
        features = _kronos_good()

    class _FcBad:
        features = _kronos_good(kronos_exp_ret_pct=-1.0, kronos_up_prob=0.2, kronos_edge=-2.0)

    sig = {"strat": "B", "dir": "LONG", "entry": 100.0, "stop": 98.0, "tp1": 105.0,
           "rr": 2.0, "level": "VAL 99", "tier": "B", "size_mult": 0.7}
    d_good = de.build_decisions([dict(sig)], df, vp, None, cfg, kronos_forecast=_FcGood())
    d_bad = de.build_decisions([dict(sig)], df, vp, None, cfg, kronos_forecast=_FcBad())
    assert d_good[0]["approved"] is True
    assert d_bad[0]["approved"] is False           # gate is on

    # Arm C: features on, gate off -> bad forecast does not block.
    cfg_c = mp.MLConfig(use_kronos=True, kronos_use_features=True, kronos_use_gate=False)
    d_c = de.build_decisions([dict(sig)], df, vp, None, cfg_c, kronos_forecast=_FcBad())
    assert d_c[0]["approved"] is True


def test_decision_metrics_counts_actions_and_reasons():
    decisions = [
        {"action": "LONG", "approved": True, "reasons": ["ML score and Kronos checks passed"]},
        {"action": "NO_TRADE", "approved": False, "reasons": ["ML score 0.40 is below the 0.55 minimum"]},
        {"action": "NO_TRADE", "approved": False, "reasons": ["ML score 0.40 is below the 0.55 minimum"]},
        {"action": "SHORT", "approved": True, "reasons": ["ML score check passed"]},
    ]
    m = de.decision_metrics(decisions)
    assert m["total"] == 4 and m["approved"] == 2 and m["long"] == 1 and m["short"] == 1
    assert m["no_trade"] == 2
    assert m["reject_reasons"]["ML score 0.40 is below the 0.55 minimum"] == 2
    assert "ML score check passed" not in m["reject_reasons"]


def test_drift_psi_is_grouped_and_clean_window_is_monitor():
    rng = np.random.default_rng(5)
    idx = pd.date_range("2026-01-01", periods=400, freq="1h")
    feats = [f for g in ("price_returns", "technical", "order_flow")
             for f in mp.FEATURE_GROUPS[g] if f not in ("bull_div_flag", "bear_div_flag",
                                                         "stb_bid_5bar")]
    X = pd.DataFrame(rng.normal(size=(400, len(feats))), index=idx, columns=feats)
    y_ret = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    y_lab = pd.Series((rng.random(400) < 0.5).astype(float), index=idx)

    class _ConstModel:
        is_valid = True
        feature_names = feats
        avg_accuracy = 0.5
        model = None

        class _M:
            @staticmethod
            def predict(arr):
                return np.full(len(arr), 0.5)

        model = _M()

    train_sample = X.iloc[:300]
    X_recent = X.iloc[300:350]          # same distribution, clean window
    report = mp.monitor_drift(
        _ConstModel(), X_recent, y_ret.iloc[300:350], train_sample,
        cfg=mp.MLConfig(), y_recent_label=y_lab.iloc[300:350], label_type="tp_hit",
    )
    assert report.feature_drift_scores                # per-feature PSI is kept
    assert report.feature_group_drift_scores          # scores are grouped
    assert set(report.feature_group_drift_scores) <= {"price_returns", "technical", "order_flow"}
    assert report.psi_threshold_used == pytest.approx(0.20)
    assert report.bonferroni_adjusted is False
    assert all(v <= 0.20 for v in report.feature_group_drift_scores.values())
    assert report.action == "MONITOR", (report.action, report.reason,
                                        report.feature_group_drift_scores)

    # Strong shift: group PSI is high -> RETRAIN/REFIT, never RETIRE without an
    # accuracy drop (PSI alone is not enough).
    X_shift = X.iloc[300:350].apply(lambda c: c * 5.0 + 50.0)
    report2 = mp.monitor_drift(
        _ConstModel(), X_shift, y_ret.iloc[300:350], train_sample,
        cfg=mp.MLConfig(), y_recent_label=y_lab.iloc[300:350], label_type="tp_hit",
    )
    assert any(v > 0.20 for v in report2.feature_group_drift_scores.values())
    assert report2.action in ("RETRAIN", "REFIT"), (report2.action, report2.reason)
    assert report2.action != "RETIRE"


def test_feature_group_report_marks_available_missing_and_constant():
    df = make_df(200)
    X = mp.build_feature_matrix(df, None, mp.MLConfig())
    rep = {r["group"]: r for r in mp.feature_group_report(X)}
    assert rep["price_returns"]["status"] == "ok"
    assert rep["lob_real"]["status"] == "missing"
    assert rep["lob_real"]["missing"] == rep["lob_real"]["features"]
    X2 = X.copy()
    for c in mp.FEATURE_GROUPS["technical"]:
        if c in X2.columns:
            X2[c] = 1.0
    rep2 = {r["group"]: r for r in mp.feature_group_report(X2)}
    assert rep2["technical"]["status"] == "constant"
    assert rep2["technical"]["constant"] == rep2["technical"]["available"]


def test_model_save_load_checksum_and_trusted_path(tmp_path):
    cfg = mp.MLConfig(n_folds=3, min_test_bars=30)
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error

    model_dir = tmp_path / "models"
    path = trained.save(str(model_dir))
    sidecar = type(path)(str(path) + ".sha256")
    assert sidecar.exists()

    # trusts only the given folder for this test
    loaded = mp.TrainedModel.load(str(path), trusted_dir=str(model_dir))
    assert loaded.is_valid and loaded.symbol == "TEST/USDT"

    # outside the trusted folder -> refused
    with pytest.raises(ValueError, match="outside"):
        mp.TrainedModel.load(str(path))

    # missing sidecar -> refused
    sidecar.unlink()
    with pytest.raises(ValueError, match="checksum file is missing"):
        mp.TrainedModel.load(str(path), trusted_dir=str(model_dir))

    # changed file -> refused
    sidecar.write_text("0" * 64 + "  " + path.name + "\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        mp.TrainedModel.load(str(path), trusted_dir=str(model_dir))


def test_kronos_forecast_record_stores_settings_and_records(tmp_path):
    df = make_df(120)

    class FakePredictor:
        max_context = 2048

        def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_p=0.9,
                    sample_count=1, verbose=False):
            last = float(df["close"].iloc[-1])
            closes = last * (1.0 + 0.001 * np.arange(1, pred_len + 1))
            return pd.DataFrame({"open": closes, "high": closes * 1.004,
                                 "low": closes * 0.996, "close": closes,
                                 "volume": np.full(pred_len, 10.0)},
                                index=pd.DatetimeIndex(y_timestamp))

    f = ke.KronosForecaster(
        ke.KronosConfig(lookback=64, pred_len=5, sample_count=8, temperature=0.9,
                        top_p=0.8, revision="rev-1", cache_dir=str(tmp_path / "kc")),
        predictor=FakePredictor(),
    )
    fc = f.forecast(df, "TEST/USDT", "1h")
    assert fc.samples == 8 and fc.temperature == 0.9 and fc.top_p == 0.8
    assert fc.revision == "rev-1" and fc.lookback == 64
    rec = ke.forecast_to_record(fc, "TEST/USDT", "1h")
    assert rec["samples"] == 8 and rec["revision"] == "rev-1"
    assert rec["temperature"] == 0.9 and rec["top_p"] == 0.8
    assert rec["lookback"] == 64
