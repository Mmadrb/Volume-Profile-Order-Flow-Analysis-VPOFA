"""Kronos integration tests.

These tests use a deterministic fake predictor, so they run without
PyTorch, model weights or network access. They check the same contracts
the real Kronos model must satisfy: past-only input, cached forecasts,
live/training feature parity, decision rules, cost floor, storage,
evaluation, and execution-service sizing.
"""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

import decision_engine as de
import execution_service as es
import kronos_engine as ke
import ml_pipeline as mp
import storage
from helpers import make_df


class FakePredictor:
    """Deterministic OHLCV forecast: close grows by ``drift`` per bar."""

    max_context = 2048

    def __init__(self, drift: float = 0.001, vol: float = 0.004):
        self.drift = drift
        self.vol = vol
        self.calls: list[dict] = []

    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_p=0.9,
                sample_count=1, verbose=False):
        self.calls.append({
            "rows": len(df),
            "last": str(x_timestamp.iloc[-1]),
            "first": str(x_timestamp.iloc[0]),
            "pred_len": int(pred_len),
        })
        last = float(df["close"].iloc[-1])
        vol = float(df["volume"].iloc[-1]) if "volume" in df.columns else 1.0
        closes = last * (1.0 + self.drift * np.arange(1, pred_len + 1))
        return pd.DataFrame(
            {
                "open": closes - last * self.vol,
                "high": closes * (1.0 + self.vol),
                "low": closes * (1.0 - self.vol),
                "close": closes,
                "volume": np.full(pred_len, vol),
                "amount": closes * vol,
            },
            index=pd.DatetimeIndex(y_timestamp),
        )


def _forecaster(tmp_path, predictor=None, lookback=64, pred_len=10, samples=8, name="cache"):
    cfg = ke.KronosConfig(
        lookback=lookback, pred_len=pred_len, sample_count=samples,
        cache_dir=str(tmp_path / name),
    )
    return ke.KronosForecaster(cfg, predictor=predictor or FakePredictor())


def _signal(direction="LONG", rr=2.0, size_mult=0.7):
    if direction == "LONG":
        stop, tp = 98.0, 105.0
    else:
        stop, tp = 102.0, 95.0
    return {
        "strat": "B", "dir": direction, "entry": 100.0, "stop": stop, "tp1": tp,
        "rr": rr, "level": "VAL 99", "level_name": "VAL", "zone_price": 99.0,
        "tier": "B", "size_mult": size_mult, "gate_status": None,
    }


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


# ── forecast features ────────────────────────────────────────────────────────

def test_forecast_features_single_and_multi_path():
    cur = 100.0
    idx = pd.date_range("2026-01-01 01:00", periods=10, freq="1h")
    up = pd.DataFrame({
        "open": np.linspace(101, 110, 10), "high": np.linspace(101, 110, 10) * 1.001,
        "low": np.linspace(101, 110, 10) * 0.999, "close": np.linspace(101, 110, 10),
        "volume": np.full(10, 20.0),
    }, index=idx)
    f = ke.forecast_features_from_paths([up], cur, np.full(50, 20.0))
    assert set(f) == set(ke.KRONOS_FEATURES)
    assert f["kronos_exp_ret_pct"] == pytest.approx(10.0)
    assert f["kronos_ret_1_pct"] == pytest.approx(1.0)
    # v4.3.1: one path gives no usable path share; no normal-CDF fill.
    assert np.isnan(f["kronos_up_prob"])
    assert f["kronos_dd_pct"] == pytest.approx(0.0)
    assert f["kronos_bull_frac"] == pytest.approx(1.0)
    assert f["kronos_vol_ratio"] == pytest.approx(1.0)
    assert f["kronos_exp_high_pct"] > 10.0
    assert f["kronos_exp_low_pct"] < 1.0
    assert f["kronos_edge"] == pytest.approx(10.0 / f["kronos_uncertainty_pct"])

    down = up.copy()
    close = np.linspace(99, 90, 10)
    down["close"] = close
    down["high"] = close * 1.001
    down["low"] = close * 0.999
    # Two paths: dispersion shows, but the share needs 8+ paths.
    f2 = ke.forecast_features_from_paths([up, down], cur, np.full(50, 20.0))
    assert f2["kronos_exp_ret_pct"] == pytest.approx(0.0)
    assert np.isnan(f2["kronos_up_prob"])
    assert f2["kronos_path_dispersion_pct"] > 0.0
    assert f2["kronos_uncertainty_pct"] >= f2["kronos_path_dispersion_pct"]

    # Eight paths (4 up, 4 down): up_prob is the share of positive paths.
    paths8 = [up, up, up, up, down, down, down, down]
    f8 = ke.forecast_features_from_paths(paths8, cur, np.full(50, 20.0))
    assert f8["kronos_up_prob"] == pytest.approx(0.5)
    assert f8["kronos_path_dispersion_pct"] > 0.0
    # Explicit min_samples_for_prob=2 restores a share for two paths.
    f2b = ke.forecast_features_from_paths([up, down], cur, np.full(50, 20.0), min_samples_for_prob=2)
    assert f2b["kronos_up_prob"] == pytest.approx(0.5)

    # Missing/invalid input stays NaN instead of raising.
    bad = ke.forecast_features_from_paths([], cur, None)
    assert all(np.isnan(v) for v in bad.values())


# ── forecaster: past-only input, determinism, cache ─────────────────────────

def test_forecast_uses_past_bars_only_and_caches(tmp_path):
    df = make_df(200)
    pred = FakePredictor(drift=0.002)
    f = _forecaster(tmp_path, pred, lookback=64, pred_len=5)
    fc = f.forecast(df, "TEST/USDT", "1h")
    assert not fc.from_cache
    assert pred.calls[0]["rows"] == 64
    assert pred.calls[0]["last"] == str(df.index[-1])
    assert pred.calls[0]["first"] == str(df.index[-64])
    assert len(fc.mean_path) == 5
    assert fc.features["kronos_exp_ret_pct"] > 0

    # Second call for the same bar comes from the disk cache.
    n_calls = len(pred.calls)
    assert n_calls == 8   # 8 sampled paths
    fc2 = f.forecast(df, "TEST/USDT", "1h")
    assert fc2.from_cache and len(pred.calls) == n_calls
    assert fc2.features == pytest.approx(fc.features)
    assert fc2.samples == 8

    # A changed last bar gives a new forecast.
    df2 = df.copy()
    df2.loc[df2.index[-1], "close"] *= 1.02
    fc3 = f.forecast(df2, "TEST/USDT", "1h")
    assert not fc3.from_cache and len(pred.calls) == 2 * n_calls


def test_forecast_with_multiple_samples(tmp_path):
    df = make_df(120)
    f = _forecaster(tmp_path, FakePredictor(drift=0.002), lookback=64, pred_len=5, samples=8)
    fc = f.forecast(df, "TEST/USDT", "1h")
    assert len(fc.sample_returns_pct) == 8
    assert fc.features["kronos_up_prob"] == pytest.approx(1.0)

    # Fewer than 8 samples: no usable direction share (NaN).
    f3 = _forecaster(tmp_path, FakePredictor(drift=0.002), lookback=64, pred_len=5,
                     samples=3, name="few")
    fc3 = f3.forecast(df, "TEST/USDT", "1h")
    assert len(fc3.sample_returns_pct) == 3
    assert np.isnan(fc3.features["kronos_up_prob"])


# ── historical feature matrix: causality and caching ─────────────────────────

def test_kronos_feature_matrix_has_no_look_ahead(tmp_path):
    df = make_df(140)
    pred = FakePredictor(drift=0.0015)
    f = _forecaster(tmp_path, pred, lookback=50, pred_len=5, name="c1")
    X = ke.build_kronos_feature_matrix(df, f, "TEST/USDT", "1h", pred_len=5)
    assert list(X.columns) == ke.KRONOS_FEATURES
    assert X.index[0] == df.index[ke.MIN_BARS - 1]
    assert X.index[-1] == df.index[-1]
    # Every forecast call saw at most `lookback` bars ending at its own row.
    assert max(c["rows"] for c in pred.calls) <= 50
    assert max(c["last"] for c in pred.calls) == str(df.index[-1])
    assert str(df.index[100]) in {c["last"] for c in pred.calls}

    # Changing future bars must not change earlier feature rows.
    cut = 120
    df2 = df.copy()
    tail = df2.index[cut:]
    df2.loc[tail, "close"] *= 1.5
    df2.loc[tail, "high"] *= 1.5
    df2.loc[tail, "low"] *= 1.5
    df2.loc[tail, "open"] *= 1.5
    f2 = _forecaster(tmp_path, FakePredictor(drift=0.0015), lookback=50, pred_len=5, name="c2")
    X2 = ke.build_kronos_feature_matrix(df2, f2, "TEST/USDT", "1h", pred_len=5)
    before = X.index[X.index < df.index[cut]]
    a = X.loc[before].to_numpy(dtype=float)
    b = X2.reindex(before).to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-12)

    # Second build for the same data hits the disk cache (no new model calls).
    n_before = len(pred.calls)
    X_again = ke.build_kronos_feature_matrix(df, f, "TEST/USDT", "1h", pred_len=5)
    assert len(pred.calls) == n_before
    assert np.allclose(X.to_numpy(dtype=float), X_again.to_numpy(dtype=float), equal_nan=True)


# ── pipeline integration: features, parity, training, backtest ──────────────

def test_live_and_training_kronos_features_match(tmp_path):
    cfg = mp.MLConfig()
    df = make_df()
    f = _forecaster(tmp_path, lookback=64, pred_len=cfg.label_horizon)
    Xk = ke.build_kronos_feature_matrix(df, f, "TEST/USDT", "1h", pred_len=cfg.label_horizon)
    X = mp.build_feature_matrix(df, None, cfg, kronos_df=Xk)
    assert all(name in X.columns for name in ke.KRONOS_FEATURES)
    assert X[ke.KRONOS_FEATURES].notna().any().any()

    live = mp.engineer_features(
        df, mp.compute_vp(df, max_bars=cfg.vp_window_bars), cfg=cfg,
        kronos_features=Xk.iloc[-1].to_dict(),
    )
    row = X.iloc[-1]
    for name in ke.KRONOS_FEATURES:
        assert float(live[name]) == pytest.approx(float(row[name]), rel=1e-9, abs=1e-12), name

    # Without a Kronos matrix the features are present but NaN (old behaviour).
    X_none = mp.build_feature_matrix(df, None, cfg)
    assert X_none[ke.KRONOS_FEATURES].isna().all().all()


def test_training_and_backtest_accept_kronos_features(tmp_path):
    cfg = mp.MLConfig()
    df = make_df()
    f = _forecaster(tmp_path, lookback=64, pred_len=cfg.label_horizon)
    Xk = ke.build_kronos_feature_matrix(df, f, "TEST/USDT", "1h", pred_len=cfg.label_horizon)
    X = mp.build_feature_matrix(df, None, cfg, kronos_df=Xk)
    y = mp.generate_labels(df, cfg)

    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    assert any(name in trained.feature_names for name in ke.KRONOS_FEATURES)

    res = mp.run_backtest(df, trained, None, cfg, kronos_df=Xk)
    assert len(res.equity_curve) > 10
    assert all(np.isfinite(x) for x in res.equity_curve)


# ── decision engine ──────────────────────────────────────────────────────────

def test_kronos_gate_rules_and_cost_floor():
    cfg = mp.MLConfig(use_kronos=True)
    atr, price = 1.0, 100.0  # atr_pct = 1%; round-trip cost floor = 0.30%
    ok, reasons, factor = de.kronos_check("LONG", _kronos_good(), atr, price, cfg)
    assert ok and reasons == [] and factor == pytest.approx(1.0)
    ok, reasons, factor = de.kronos_check("SHORT", _kronos_good(), atr, price, cfg)
    assert not ok and factor == 0.0 and any("points up" in r for r in reasons)

    short_good = _kronos_good(kronos_exp_ret_pct=-1.0, kronos_up_prob=0.2, kronos_edge=-2.0)
    ok, reasons, factor = de.kronos_check("SHORT", short_good, atr, price, cfg)
    assert ok and factor == pytest.approx(1.0)

    # Expected move 0.20% is below the 0.30% round-trip cost floor.
    ok, reasons, _ = de.kronos_check(
        "LONG", _kronos_good(kronos_exp_ret_pct=0.2, kronos_edge=0.4), atr, price, cfg,
    )
    assert not ok and any("floor" in r for r in reasons)

    # Too much forecast width.
    ok, reasons, _ = de.kronos_check(
        "LONG", _kronos_good(kronos_uncertainty_pct=9.0, kronos_edge=0.11), atr, price, cfg,
    )
    assert not ok and any("width" in r for r in reasons)

    # Path share too low in the trade direction.
    ok, reasons, _ = de.kronos_check("LONG", _kronos_good(kronos_up_prob=0.51), atr, price, cfg)
    assert not ok and any("path share" in r for r in reasons)

    # No usable path share (samples < 8 -> NaN) blocks the trade.
    ok, reasons, _ = de.kronos_check(
        "LONG", _kronos_good(kronos_up_prob=np.nan), atr, price, cfg,
    )
    assert not ok and any("No usable path share" in r for r in reasons)

    # Edge too small.
    ok, reasons, _ = de.kronos_check("LONG", _kronos_good(kronos_edge=0.05), atr, price, cfg)
    assert not ok and any("edge" in r for r in reasons)

    # Size factor scales with edge and respects the minimum.
    ok1, _, f1 = de.kronos_check("LONG", _kronos_good(kronos_edge=0.60), atr, price, cfg)
    ok2, _, f2 = de.kronos_check("LONG", _kronos_good(kronos_edge=0.30), atr, price, cfg)
    assert ok1 and ok2 and f1 == pytest.approx(0.60) and f2 == pytest.approx(0.30)

    # Missing forecast.
    ok, reasons, _ = de.kronos_check("LONG", None, atr, price, cfg)
    assert not ok and any("No Kronos forecast" in r for r in reasons)


def test_build_decisions_long_short_no_trade(tmp_path):
    df = make_df().tail(250).copy()
    price = float(df["close"].iloc[-1])
    vp = mp.compute_vp(df, max_bars=160)

    class _Fc:
        features = _kronos_good()

    # LONG approved when ML score passes (no model -> score 0.5, not filtered).
    cfg = mp.MLConfig(use_kronos=True, vp_window_bars=160)
    decisions = de.build_decisions([_signal("LONG")], df, vp, None, cfg,
                                   kronos_forecast=_Fc(), symbol="TEST/USDT", timeframe="1h")
    assert len(decisions) == 1
    d = decisions[0]
    assert d["action"] == "LONG" and d["approved"] is True
    assert d["size_mult"] == pytest.approx(0.7)
    assert d["kronos"]["available"] is True

    # The same forecast rejects a SHORT candidate -> NO_TRADE with a reason.
    decisions = de.build_decisions([_signal("SHORT")], df, vp, None, cfg,
                                   kronos_forecast=_Fc(), symbol="TEST/USDT", timeframe="1h")
    d = decisions[0]
    assert d["action"] == "NO_TRADE" and d["approved"] is False and d["size_mult"] == 0.0
    assert d["candidate_direction"] == "SHORT" and d["reasons"]

    # No signal at all -> one NO_TRADE decision.
    decisions = de.build_decisions([], df, vp, None, cfg, kronos_forecast=_Fc(),
                                   symbol="TEST/USDT", timeframe="1h")
    assert len(decisions) == 1
    assert decisions[0]["action"] == "NO_TRADE" and decisions[0]["candidate_direction"] is None

    # Kronos required but forecast missing -> NO_TRADE.
    decisions = de.build_decisions([_signal("LONG")], df, vp, None, cfg,
                                   kronos_forecast=None, symbol="TEST/USDT", timeframe="1h")
    assert decisions[0]["action"] == "NO_TRADE"
    assert any("No Kronos forecast" in r for r in decisions[0]["reasons"])

    # Kronos optional and missing -> old ML-filter-only behaviour approves.
    cfg_optional = mp.MLConfig(use_kronos=True, kronos_required=False, vp_window_bars=160)
    decisions = de.build_decisions([_signal("LONG")], df, vp, None, cfg_optional,
                                   kronos_forecast=None, symbol="TEST/USDT", timeframe="1h")
    assert decisions[0]["action"] == "LONG" and decisions[0]["approved"] is True

    # Kronos disabled -> approved regardless of forecast (backward compatible).
    cfg_off = mp.MLConfig(vp_window_bars=160)
    decisions = de.build_decisions([_signal("LONG")], df, vp, None, cfg_off,
                                   kronos_forecast=None, symbol="TEST/USDT", timeframe="1h")
    assert decisions[0]["action"] == "LONG" and decisions[0]["size_mult"] == pytest.approx(0.7)


def test_conflicting_signals_keep_only_the_best_side():
    df = make_df().tail(250).copy()
    vp = mp.compute_vp(df, max_bars=160)
    cfg = mp.MLConfig(vp_window_bars=160)
    decisions = de.build_decisions(
        [_signal("LONG"), _signal("SHORT")], df, vp, None, cfg,
        symbol="TEST/USDT", timeframe="1h",
    )
    approved = [d for d in decisions if d["approved"]]
    assert len(approved) == 1
    rejected = [d for d in decisions if not d["approved"]]
    assert any("Conflicting" in r for d in rejected for r in d["reasons"])


# ── storage + evaluation ─────────────────────────────────────────────────────

@pytest.fixture
def kdb(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "kronos.db"))
    storage.init_db()
    return storage


def test_kronos_storage_and_evaluation(kdb):
    rec = {
        "created_at": "2026-01-01 00:00:00 UTC", "symbol": "BTC/USDT", "tf": "1h",
        "asof": "2026-01-01T00:00:00", "pred_len": 10, "model": "NeoQuasar/Kronos-mini",
        "expected_ret_pct": 1.0, "up_prob": 0.8, "uncertainty_pct": 0.5, "edge": 2.0,
        "features_json": "{}",
    }
    id1 = kdb.add_kronos_forecast(rec)
    assert id1 > 0
    assert kdb.add_kronos_forecast(rec) == id1          # duplicate ignored
    rec2 = dict(rec, asof="2026-01-01T01:00:00", expected_ret_pct=-0.5, up_prob=0.3,
                edge=-1.0)
    id2 = kdb.add_kronos_forecast(rec2)
    kdb.update_kronos_realized(id1, 1.5)
    kdb.update_kronos_realized(id2, 0.4)
    rows = kdb.list_kronos_forecasts("BTC/USDT", "1h")
    assert len(rows) == 2
    assert kdb.list_kronos_forecasts("BTC/USDT", "1h", only_unevaluated=True) == []

    ev = ke.evaluate_kronos_forecasts(rows, round_trip_cost_pct=0.30, min_abs_expected_pct=0.05)
    assert ev["n_forecasts"] == 2 and ev["n_evaluated"] == 2 and ev["n_scored"] == 2
    # LONG (+1.5) hit, SHORT (realized +0.4) missed -> 50% directional hit.
    assert ev["directional_hit_rate"] == pytest.approx(0.5)
    # After cost: +1.5-0.3 = +1.2 and -0.4-0.3 = -0.7 -> mean +0.25.
    assert ev["after_cost_mean_pct"] == pytest.approx(0.25)
    assert ev["after_cost_total_pct"] == pytest.approx(0.5)
    assert ev["after_cost_hit_rate"] == pytest.approx(0.5)
    empty = ke.evaluate_kronos_forecasts([])
    assert empty["n_evaluated"] == 0 and empty["directional_hit_rate"] is None


def test_refresh_forecast_evaluations_uses_realized_bars(kdb, tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_KRONOS_CACHE", str(tmp_path / "kc"))
    df = make_df(120)
    asof = df.index[50]
    kdb.add_kronos_forecast({
        "created_at": "2026-01-01 00:00:00 UTC", "symbol": "TEST/USDT", "tf": "1h",
        "asof": pd.Timestamp(asof).isoformat(), "pred_len": 10, "model": "fake",
        "expected_ret_pct": 0.4, "up_prob": 0.7, "uncertainty_pct": 0.5, "edge": 0.8,
        "features_json": "{}",
    })
    updated = ke.refresh_forecast_evaluations(df, "TEST/USDT", "1h")
    assert updated == 1
    rows = kdb.list_kronos_forecasts("TEST/USDT", "1h")
    expected = (float(df["close"].iloc[60]) / float(df["close"].iloc[50]) - 1.0) * 100.0
    assert rows[0]["realized_ret_pct"] == pytest.approx(expected)


def test_forecast_to_record_serialisable(tmp_path):
    df = make_df(120)
    f = _forecaster(tmp_path, lookback=64, pred_len=5)
    fc = f.forecast(df, "TEST/USDT", "1h")
    rec = ke.forecast_to_record(fc, "TEST/USDT", "1h")
    assert rec["symbol"] == "TEST/USDT" and rec["pred_len"] == 5
    assert json.loads(rec["features_json"])["kronos_exp_ret_pct"] == pytest.approx(
        fc.features["kronos_exp_ret_pct"]
    )


# ── automatic execution (paper service, real HTTP) ───────────────────────────

@pytest.fixture
def exec_client(tmp_path, monkeypatch):
    env = {
        "VPOFA_EXEC_DB": str(tmp_path / "exec.db"),
        "VPOFA_EXEC_TOKEN": "kronos-token",
        "VPOFA_EXEC_ADMIN_TOKEN": "admin-token",
        "VPOFA_EXEC_MODE": "paper",
        "VPOFA_EXEC_MAX_RISK_USD": "50",
        "VPOFA_EXEC_MAX_POSITION_USD": "500",
        "VPOFA_EXEC_MAX_OPEN_POSITIONS": "1",
        "VPOFA_EXEC_MAX_DAILY_LOSS_USD": "100",
        "VPOFA_EXEC_MAX_DEVIATION_PCT": "1.0",
        "VPOFA_EXEC_MAX_ORDERS_PER_MIN": "100",
        "VPOFA_EXEC_SYMBOLS": "BTC/USDT,ETH/USDT",
        "VPOFA_EXEC_START_EQUITY": "10000",
        "VPOFA_EXEC_FEE_PCT": "0.001",
        "VPOFA_EXEC_HOST": "127.0.0.1",
        "VPOFA_EXEC_PORT": "0",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("VPOFA_AUTO_EXECUTE", raising=False)
    srv = es.create_server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", "kronos-token"
    srv.shutdown()
    srv.server_close()


def _decision(**over):
    d = {
        "symbol": "BTC/USDT", "timeframe": "1h", "signal_time": "2026-01-01T00:00:00",
        "action": "LONG", "approved": True, "entry": 100.0, "stop": 90.0, "tp1": 130.0,
        "size_mult": 0.5, "ml_score": 0.7, "level": "VAL 99",
        "kronos": {"available": True, "exp_ret_pct": 1.2, "up_prob": 0.8,
                   "uncertainty_pct": 0.5, "edge": 1.5},
    }
    d.update(over)
    return d


def test_send_decision_to_execution_scales_risk(exec_client):
    url, token = exec_client
    ok, msg = de.send_decision_to_execution(_decision(), url=url, token=token, reference_price=100.0)
    assert ok, msg
    # v4.3.1: size from the estimated fill (100.05). size 0.5 -> risk 25 / 10.05.
    req = urllib.request.Request(url + "/state")
    req.add_header("X-Auth-Token", token)
    with urllib.request.urlopen(req, timeout=5) as resp:
        state = json.loads(resp.read().decode())
    assert len(state["open_positions"]) == 1
    assert state["open_positions"][0]["qty"] == pytest.approx(25.0 / 10.05, rel=1e-5)
    assert state["open_positions"][0]["entry"] == pytest.approx(100.0 * 1.0005)

    # NO_TRADE and unapproved decisions are never sent.
    ok, msg = de.send_decision_to_execution(_decision(action="NO_TRADE", approved=False),
                                            url=url, token=token)
    assert not ok and "approved" in msg.lower()


def test_execution_service_validates_risk_fraction(exec_client):
    url, token = exec_client
    body = {"symbol": "BTC/USDT", "side": "BUY", "price": 100.0, "stop": 98.0,
            "reference_price": 100.0, "risk_fraction": 1.5}
    req = urllib.request.Request(url + "/orders", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("X-Auth-Token", token)
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400
    reason = json.loads(exc.value.read().decode())["reason"]
    assert "risk_fraction" in reason


def test_auto_execute_requires_env_opt_in(monkeypatch):
    monkeypatch.delenv("VPOFA_AUTO_EXECUTE", raising=False)
    monkeypatch.setenv("VPOFA_EXEC_URL", "http://127.0.0.1:8787")
    monkeypatch.setenv("VPOFA_EXEC_TOKEN", "x")
    assert not de.auto_execute_enabled()
    monkeypatch.setenv("VPOFA_AUTO_EXECUTE", "YES")
    assert de.auto_execute_enabled()
    monkeypatch.delenv("VPOFA_EXEC_TOKEN")
    assert not de.auto_execute_enabled()


def test_send_decision_is_idempotent_across_restarts(exec_client):
    url, token = exec_client
    ok, msg = de.send_decision_to_execution(_decision(), url=url, token=token, reference_price=100.0)
    assert ok, msg
    # The same decision again: the service returns the stored trade.
    ok2, msg2 = de.send_decision_to_execution(_decision(), url=url, token=token, reference_price=100.0)
    assert ok2 and "already" in msg2.lower(), msg2

    # A new service process on the same database still remembers the key.
    srv2 = es.create_server()
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        url2 = f"http://127.0.0.1:{srv2.server_address[1]}"
        ok3, msg3 = de.send_decision_to_execution(
            _decision(), url=url2, token=token, reference_price=100.0,
        )
        assert ok3 and "already" in msg3.lower(), msg3
        req = urllib.request.Request(url2 + "/state")
        req.add_header("X-Auth-Token", token)
        with urllib.request.urlopen(req, timeout=5) as resp:
            state = json.loads(resp.read().decode())
        assert len(state["open_positions"]) == 1
        assert state["open_positions"][0]["client_order_id"] == de.decision_key(_decision())
    finally:
        srv2.shutdown()
        srv2.server_close()


# ── review follow-up: shared costs, cache versioning, gated evaluation ───────

def test_pipeline_costs_are_shared():
    cfg = mp.MLConfig()
    costs = mp.cost_settings(cfg)
    assert costs["commission_per_side"] == pytest.approx(0.001)
    assert costs["slippage_per_side"] == pytest.approx(0.0005)
    assert costs["round_trip_cost"] == pytest.approx(0.003)
    assert mp.round_trip_cost_pct(cfg) == pytest.approx(0.30)

    # Labels subtract the same round-trip cost as the backtest and the gate.
    df = make_df()
    y = mp.generate_labels(df, cfg)
    valid = y.index[y["y_valid"].fillna(False).astype(bool)]
    assert len(valid) > 0
    i = int(df.index.get_loc(valid[len(valid) // 2]))
    h = int(cfg.label_horizon)
    expected = (
        np.log(float(df["close"].iloc[i + h]) / float(df["close"].iloc[i]))
        - costs["round_trip_cost"]
    )
    assert y["y_return"].iloc[i] == pytest.approx(expected)

    # Legacy label fields no longer change the shared cost.
    legacy = mp.MLConfig(transaction_cost=0.5, slippage_factor=0.5)
    assert mp.cost_settings(legacy) == costs


def test_kronos_cache_key_tracks_model_revision_and_data(tmp_path):
    df = make_df(120)
    base = _forecaster(tmp_path, lookback=64, pred_len=5)
    window = df.tail(64)
    k0 = base._cache_key(window, 5, 1)
    assert base._cache_key(window, 5, 1) == k0
    assert base._cache_key(window, 6, 1) != k0
    assert base._cache_key(window, 5, 2) != k0

    f_rev = ke.KronosForecaster(
        ke.KronosConfig(lookback=64, pred_len=5, revision="rev-2",
                        cache_dir=str(tmp_path / "r")),
        predictor=FakePredictor(),
    )
    assert f_rev._cache_key(window, 5, 1) != k0

    f_other = ke.KronosForecaster(
        ke.KronosConfig(lookback=64, pred_len=5, model_id="NeoQuasar/Kronos-small",
                        cache_dir=str(tmp_path / "m")),
        predictor=FakePredictor(),
    )
    assert f_other._cache_key(window, 5, 1) != k0

    changed = window.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] *= 1.01
    assert base._cache_key(changed, 5, 1) != k0


def test_evaluate_kronos_forecasts_gate_metrics():
    rows = [
        {"expected_ret_pct": 1.0, "realized_ret_pct": 1.5, "up_prob": 0.8,
         "edge": 1.5, "uncertainty_pct": 0.5},
        {"expected_ret_pct": -1.0, "realized_ret_pct": 0.4, "up_prob": 0.3,
         "edge": -1.0, "uncertainty_pct": 0.5},
        # Below the round-trip cost floor -> not gated.
        {"expected_ret_pct": 0.2, "realized_ret_pct": 0.9, "up_prob": 0.8,
         "edge": 2.0, "uncertainty_pct": 0.5},
        # Edge too low -> not gated.
        {"expected_ret_pct": 1.0, "realized_ret_pct": 2.0, "up_prob": 0.8,
         "edge": 0.05, "uncertainty_pct": 0.5},
    ]
    ev = ke.evaluate_kronos_forecasts(
        rows, round_trip_cost_pct=0.30, min_abs_expected_pct=0.30,
        min_edge=0.10, max_uncertainty_pct=5.0,
    )
    assert ev["n_evaluated"] == 4 and ev["n_scored"] == 3
    assert ev["gate_n"] == 2
    # Gated after cost: (1.5 - 0.3) = +1.2 and (-0.4 - 0.3) = -0.7 -> mean 0.25.
    assert ev["gate_after_cost_mean_pct"] == pytest.approx(0.25)
    assert ev["gate_after_cost_hit_rate"] == pytest.approx(0.5)
    assert ev["gate_after_cost_total_pct"] == pytest.approx(0.5)
    none_gated = ke.evaluate_kronos_forecasts(
        rows[:1], round_trip_cost_pct=0.30, min_abs_expected_pct=0.30,
        max_uncertainty_pct=0.1,
    )
    assert none_gated["gate_n"] == 0 and none_gated["gate_after_cost_mean_pct"] is None
