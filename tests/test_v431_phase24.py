"""VPOFA regression tests for drift monitoring and model persistence."""

import numpy as np
import pandas as pd
import pytest

import decision_engine as de
import ml_pipeline as mp
import storage
from helpers import make_df


def test_decision_metrics_counts_actions_and_reasons():
    decisions = [
        {"action": "LONG", "approved": True, "reasons": ["ML score check passed"]},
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
