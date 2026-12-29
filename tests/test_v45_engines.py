"""v4.5 tests: engine data/API contracts, paper runner, learning gates, compatibility."""

import json
import sys
import threading
import warnings

import numpy as np
import pandas as pd
import pytest

import data_layer as dl
import engine_contracts as ec
import execution_service as es
import learning_jobs as lj
import ml_engine
import ml_system
import regime_engine as re_
import storage
import trading_runner as tr
from ml_pipeline import _vp_arrays_at
from strategy_engine import (
    CostModel, RiskState, StrategyRiskConfig, StrategySignal, decide_trade,
    strategy_signals,
)
from synthetic import make_clean_df
from test_execution_service import Client

STREAMS = [dict(s) for s in ec.PAPER_STREAMS]


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES AND HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "test.db"))
    storage.init_db()
    return storage


@pytest.fixture
def exec_service(tmp_path, monkeypatch):
    started = []

    def _make(**env):
        base = {
            "VPOFA_EXEC_DB": str(tmp_path / f"exec_{len(started)}.db"),
            "VPOFA_EXEC_TOKEN": "test-token",
            "VPOFA_EXEC_ADMIN_TOKEN": "admin-token",
            "VPOFA_EXEC_MODE": "paper",
            "VPOFA_EXEC_MAX_RISK_USD": "50",
            "VPOFA_EXEC_MAX_POSITION_USD": "2600",
            "VPOFA_EXEC_MAX_OPEN_POSITIONS": "4",
            "VPOFA_EXEC_MAX_DAILY_LOSS_USD": "200",
            "VPOFA_EXEC_MAX_DEVIATION_PCT": "1.0",
            "VPOFA_EXEC_MAX_ORDERS_PER_MIN": "100",
            "VPOFA_EXEC_SYMBOLS": "BTC/USDT,ETH/USDT",
            "VPOFA_EXEC_START_EQUITY": "10000",
            "VPOFA_EXEC_FEE_PCT": "0.001",
            "VPOFA_EXEC_HOST": "127.0.0.1",
            "VPOFA_EXEC_PORT": "0",
        }
        base.update(env)
        monkeypatch.delenv("VPOFA_EXEC_APPROVE_TESTNET", raising=False)
        for k, v in base.items():
            monkeypatch.setenv(k, v)
        srv = es.create_server()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return Client(srv.server_address[1], token="test-token")

    yield _make
    for srv in started:
        srv.shutdown()
        srv.server_close()


def write_frozen(folder, df, symbol="BTCUSDT", tf="1h"):
    folder.mkdir(parents=True, exist_ok=True)
    raw = df.reset_index()
    raw = raw.rename(columns={raw.columns[0]: "open_time"})
    ts = pd.to_datetime(raw["open_time"], utc=True)
    raw["open_time"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    if "taker_buy_volume" in raw.columns:
        cols.append("taker_buy_volume")
    raw[cols].to_csv(folder / f"{symbol}-{tf}.csv", index=False)


def _snapshot(df, folder, *, symbol="BTC/USDT", tf="1h", name="data"):
    fdir = folder / name
    write_frozen(fdir, df, symbol=symbol.replace("/", ""), tf=tf)
    return ec.fetch_market_snapshot(symbol, tf, source="frozen", frozen_dir=fdir,
                                    now=pd.Timestamp("2024-06-01", tz="UTC"))


def _probs(name="TRENDING_UP", conf=0.90):
    rest = (1.0 - conf) / (len(re_.REGIMES) - 1)
    return {r: (conf if r == name else rest) for r in re_.REGIMES}


class AlwaysUp:
    """Deterministic detector for tests: TRENDING_UP with high confidence."""
    name = "rule"
    min_confidence = 0.45

    def predict_row(self, row, previous_regime=None):
        return re_.result_from_probs(_probs(), 0.45, ["test detector"], previous_regime)


class NeverSure:
    """Detector whose top probability is below the threshold."""
    name = "rule"
    min_confidence = 0.45

    def predict_row(self, row, previous_regime=None):
        return re_.result_from_probs(_probs(conf=0.30), 0.45, ["weak"], previous_regime)


TEST_META = {"model_id": "regime-test", "model_type": "rule", "model_version": "1.0"}


@pytest.fixture(scope="module")
def signal_case():
    """Find a synthetic LONG rule signal once for the runner tests."""
    risk = StrategyRiskConfig()
    for seed in range(1, 15):
        df = make_clean_df(n=420, seed=seed)
        highs = df["high"].to_numpy(float)
        lows = df["low"].to_numpy(float)
        vols = df["volume"].to_numpy(float)
        closes = df["close"].to_numpy(float)
        atr = df["atr_smoothed"].to_numpy(float)
        for i in range(200, len(df)):
            if not (np.isfinite(atr[i]) and atr[i] > 0):
                continue
            vp = _vp_arrays_at(highs, lows, vols, i, bins=80, max_bars=200)
            if not vp:
                continue
            sigs = strategy_signals(float(closes[i]), vp, float(atr[i]), risk)
            if not sigs:
                continue
            # The runner picks the best R:R candidate. Use a bar where that is LONG.
            best = max(sigs, key=lambda s: s.rr)
            if best.direction == "LONG":
                return {"seed": seed, "index": i, "df": df, "signal": best}
    raise AssertionError("No synthetic bar with a best-RR LONG signal found")


def _next_bar(df, i, sig):
    """Next bar: open near signal entry, high above target, low above stop."""
    ts = df.index[i + 1]
    open_b = float(sig.entry)
    high_b = float(sig.tp) + 0.5
    low_b = float(sig.stop) + (open_b - float(sig.stop)) * 0.5
    return pd.DataFrame({
        "open": [open_b], "high": [high_b], "low": [low_b],
        "close": [open_b * 1.001], "volume": [1500.0],
    }, index=pd.DatetimeIndex([ts], name="timestamp"))


# ─────────────────────────────────────────────────────────────────────────────
# DATA CONTRACT
# ─────────────────────────────────────────────────────────────────────────────

def test_market_snapshot_from_frozen_is_valid_and_versioned(tmp_path, db):
    df = make_clean_df(n=400, seed=7, prepare=False)
    snap = _snapshot(df, tmp_path)
    assert snap.ok is True
    assert snap.symbol == "BTC/USDT" and snap.timeframe == "1h"
    assert snap.as_of == df.index[-1]
    assert snap.data_version.startswith("BTC/USDT-1h-")
    assert snap.bar_seconds == 3600
    assert len(snap.bars) == 400 and "close" in snap.bars.columns
    assert snap.source.startswith("frozen:")
    assert snap.snapshot_id.startswith("BTC/USDT:1h:")
    assert snap.provenance and snap.quality["ok"] is True
    d = snap.to_dict()
    assert d["schema_version"] == "1.0" and d["ok"] is True and d["rows"] == 400
    assert d["as_of"] == ec.iso_utc(snap.as_of)
    # Freshness: one bar is fine, three bars late is stale.
    assert snap.is_stale(now=snap.as_of + pd.Timedelta(hours=3)) is True
    assert snap.is_stale(now=snap.as_of + pd.Timedelta(minutes=30)) is False


def test_market_snapshot_reports_invalid_data_without_repair(tmp_path, db):
    df = make_clean_df(n=80, seed=3, prepare=False)
    df.iloc[-1, df.columns.get_loc("close")] = df.iloc[-1]["low"] * 0.5
    write_frozen(tmp_path / "bad", df)
    snap = ec.fetch_market_snapshot("BTC/USDT", "1h", source="frozen", frozen_dir=tmp_path / "bad")
    assert snap.ok is False
    assert snap.errors
    assert snap.quality["counts"]["invalid_high_low"] >= 1 or snap.quality["counts"]["invalid_low"] >= 1
    # The frame is not silently repaired.
    assert float(snap.bars["close"].iloc[-1]) == pytest.approx(float(df["close"].iloc[-1]))
    ctx = ml_engine.detect_regime(snap, min_confidence=0.45)
    assert ctx.regime == "UNCERTAIN" and ctx.uncertain is True
    assert ctx.is_valid() is False
    assert any("Market data is not valid" in r for r in ctx.reasons)


def test_market_snapshot_missing_file_fails_closed(tmp_path, db):
    snap = ec.fetch_market_snapshot("ETH/USDT", "1h", source="frozen", frozen_dir=tmp_path / "none")
    assert snap.ok is False and snap.as_of is None
    assert any("No frozen data file" in e for e in snap.errors)
    ctx = ml_engine.detect_regime(snap)
    assert ctx.regime == "UNCERTAIN" and ctx.uncertain is True


def test_make_snapshot_fetcher_returns_snapshot(tmp_path, db):
    df = make_clean_df(n=120, seed=2, prepare=False)
    write_frozen(tmp_path / "f", df)
    fetch = ec.make_snapshot_fetcher("frozen", frozen_dir=tmp_path / "f")
    snap = fetch("BTC/USDT", "1h")
    assert snap.ok and len(snap.bars) == 120


# ─────────────────────────────────────────────────────────────────────────────
# ML CONTRACT
# ─────────────────────────────────────────────────────────────────────────────

def test_regime_context_is_causal_and_expires(tmp_path, db):
    df = make_clean_df(n=420, seed=11)
    cut = 360
    base = _snapshot(df.iloc[:cut], tmp_path, name="base")
    assert base.as_of == df.index[cut - 1]
    # Change later bars only (after as_of). Features and result for bar cut-1 must not change.
    df2 = df.copy()
    later = df2.index[cut:]
    for col in ("open", "high", "low", "close"):
        df2.loc[later, col] = df2.loc[later, col] * 1.25
    feats_orig = re_.build_regime_features(df, vp_window=200, vp_bins=40)
    feats_mut = re_.build_regime_features(df2, vp_window=200, vp_bins=40)
    pd.testing.assert_series_equal(feats_orig.iloc[cut - 1], feats_mut.iloc[cut - 1])
    row_result = re_.RuleRegimeDetector(min_confidence=0.45).predict_row(feats_mut.iloc[cut - 1])
    ctx1 = ml_engine.detect_regime(base, min_confidence=0.45)
    assert ctx1.regime == row_result.regime
    assert ctx1.probabilities == pytest.approx(row_result.probabilities, abs=1e-9)
    assert ctx1.confidence == pytest.approx(row_result.confidence, abs=1e-9)
    assert ctx1.as_of == ec.iso_utc(df.index[cut - 1])
    assert ctx1.snapshot_id == base.snapshot_id and ctx1.data_version == base.data_version
    assert set(ctx1.probabilities) == set(re_.REGIMES)
    assert sum(ctx1.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert ctx1.model_id == "regime-rule-v1" and ctx1.schema_version == "1.0"
    # Valid until the close of the next bar; not valid after it.
    assert ctx1.valid_until == ec.iso_utc(base.as_of + pd.Timedelta(hours=2))

    ctxu = ml_engine.detect_regime(base, detector=AlwaysUp(), model_meta=TEST_META,
                                   min_confidence=0.45)
    assert ctxu.regime == "TRENDING_UP" and ctxu.is_valid(now=base.as_of + pd.Timedelta(hours=1))
    assert ctxu.confidence == pytest.approx(0.90, abs=1e-6)
    assert ctxu.regime_id.startswith("reg_") and ctxu.model_id == "regime-test"
    assert ctxu.trained_until is None and ctxu.feature_set_version == ec.FEATURE_SET_VERSION
    assert ctxu.probabilities["TRENDING_UP"] == pytest.approx(0.90)
    assert not ctxu.is_expired(now=base.as_of + pd.Timedelta(hours=1, minutes=59))
    assert ctxu.is_expired(now=base.as_of + pd.Timedelta(hours=2, seconds=1))
    assert not ctxu.is_valid(now=base.as_of + pd.Timedelta(hours=3))
    # Round trip through the JSON contract.
    assert ec.RegimeContext.from_dict(ctxu.to_dict()).regime_id == ctxu.regime_id
    # Minimum confidence raises the bar: the same model result becomes UNCERTAIN.
    ctxh = ml_engine.detect_regime(base, detector=AlwaysUp(), model_meta=TEST_META,
                                   min_confidence=0.95)
    assert ctxh.regime == "UNCERTAIN" and ctxh.uncertain is True
    assert any("0.95" in r and "uncertain" in r.lower() for r in ctxh.reasons)
    assert ctxh.probabilities["TRENDING_UP"] == pytest.approx(0.90)


def test_regime_model_artifact_checksum_and_fail_closed(tmp_path, db):
    det = re_.RuleRegimeDetector(min_confidence=0.45)
    meta = ml_engine.save_regime_model(
        det, model_id="regime-test-art", model_type="rule", version="1.0",
        trained_until="2024-01-01T00:00:00+00:00", data_version="dv", models_dir=tmp_path,
    )
    assert meta["artifact_sha256"] and meta["feature_set_version"] == ec.FEATURE_SET_VERSION
    loaded = ml_engine.load_regime_model(meta, models_dir=tmp_path)
    assert hasattr(loaded, "predict_row")
    # Tampered file -> checksum mismatch -> fail closed context.
    with open(meta["artifact_path"], "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError):
        ml_engine.load_regime_model(meta, models_dir=tmp_path)
    df = make_clean_df(n=120, seed=4)
    snap = _snapshot(df, tmp_path)
    # A trained model type must load the artifact; the tampered file fails the check.
    bad_meta = dict(meta, model_type="lightgbm")
    ctx = ml_engine.detect_regime(snap, detector=None, model_meta=bad_meta)
    assert ctx.regime == "UNCERTAIN" and ctx.uncertain is True
    assert any("Regime model unavailable" in r for r in ctx.reasons)


# ─────────────────────────────────────────────────────────────────────────────
# TRADING CONTRACT
# ─────────────────────────────────────────────────────────────────────────────

def test_trade_decision_contract_fields_and_order_body(db):
    sig = StrategySignal(direction="LONG", entry=100.0, stop=98.5, tp=105.0, rr=3.33,
                         level_name="VAL", level_price=99.0, reason="test signal")
    state = RiskState(balance=2500.0, equity=2500.0, peak_equity=2500.0, day_start_equity=2500.0)
    bar = pd.Timestamp("2024-01-01 00:00", tz="UTC")

    def _ctx(conf):
        return ec.build_regime_context(
            symbol="BTC/USDT", timeframe="1h", as_of=bar, bar_seconds=3600,
            regime="TRENDING_UP", probabilities=_probs("TRENDING_UP", conf),
            confidence=conf, uncertain=False, reasons=["test"], model_meta=TEST_META,
        )

    dec = decide_trade(
        sig, _ctx(0.9), state, StrategyRiskConfig(), CostModel(), symbol="BTC/USDT",
        decision_id="dec_test1", bar_open_ts=bar, stream="BTC/USDT:1h",
        account={"equity": 2500.0},
    )
    assert dec.approved and dec.action == "LONG"
    assert dec.decision_id == "dec_test1" and dec.stream == "BTC/USDT:1h"
    assert dec.symbol == "BTC/USDT" and dec.bar_open_ts == ec.iso_utc(bar)
    assert dec.regime_id.startswith("reg_") and dec.regime == "TRENDING_UP"
    assert dec.policy_version == ec.POLICY_VERSION and dec.rules_version == ec.RULES_VERSION
    assert dec.risk_config_version == ec.RISK_CONFIG_VERSION
    assert dec.cost_model["round_trip_pct"] == pytest.approx(0.30)
    assert dec.account["equity"] == 2500.0
    # Confidence never changes size.
    low = decide_trade(sig, _ctx(0.51), state, StrategyRiskConfig(), CostModel(),
                       symbol="BTC/USDT", decision_id="dec_test2", stream="BTC/USDT:1h")
    assert low.qty == pytest.approx(dec.qty) and low.notional == pytest.approx(dec.notional)
    body = dec.to_order_body(source="trading_runner:BTC/USDT:1h")
    assert body["symbol"] == "BTC/USDT" and body["side"] == "BUY"
    assert body["client_order_id"] == "dec_test1" and body["stream"] == "BTC/USDT:1h"
    assert body["price"] == 100.0 and body["reference_price"] == 100.0
    assert body["stop"] == 98.5 and body["take_profit"] == 105.0 and body["qty"] == dec.qty
    # A no-trade decision has no order body.
    sig_bad = StrategySignal(direction="SHORT", entry=100.0, stop=101.0, tp=105.0, rr=0.5,
                             level_name="X", level_price=100.0, reason="bad")
    no = decide_trade(sig_bad, _ctx(0.9), state, StrategyRiskConfig(), CostModel(),
                      symbol="BTC/USDT", decision_id="dec_test3")
    assert no.action == "NO_TRADE"
    with pytest.raises(ValueError):
        no.to_order_body()


# ─────────────────────────────────────────────────────────────────────────────
# EXECUTION SERVICE: STREAMS AND BAR MARK
# ─────────────────────────────────────────────────────────────────────────────

def test_execution_streams_one_position_per_stream_and_bar_mark(exec_service):
    c = exec_service()

    def order(stream, cid, side="BUY", price=100.0, stop=98.0, tp=106.0):
        return c.call("POST", "/orders", {
            "symbol": "BTC/USDT", "side": side, "price": price, "stop": stop,
            "take_profit": tp, "qty": 0.1, "reference_price": price,
            "client_order_id": cid, "stream": stream, "source": "test",
        })

    code, r1 = order("BTC/USDT:1h", "a1")
    assert code == 200 and r1["trade"]["stream"] == "BTC/USDT:1h"
    # Same symbol, different stream: allowed.
    code, r2 = order("BTC/USDT:4h", "a2")
    assert code == 200 and r2["ok"] is True
    # Same stream: blocked.
    code, r3 = order("BTC/USDT:1h", "a3")
    assert code == 400 and "already exists" in r3["reason"]

    # Bar hits stop and target: stop is checked first.
    code, m = c.call("POST", "/mark", {"bars": {
        "BTC/USDT:1h": {"high": 110.0, "low": 97.0},
        "BTC/USDT:4h": {"high": 103.0, "low": 99.0},
    }})
    assert code == 200
    closed = {t["stream"]: t for t in m["closed"]}
    assert closed["BTC/USDT:1h"]["exit_reason"] == "SL"
    assert closed["BTC/USDT:1h"]["exit_price"] == pytest.approx(98.0)
    assert [t["stream"] for t in m["open_positions"]] == ["BTC/USDT:4h"]

    # Target hit on the next bar.
    code, m2 = c.call("POST", "/mark", {"bars": {"BTC/USDT:4h": {"high": 107.0, "low": 99.5}}})
    assert m2["closed"][0]["exit_reason"] == "TP"
    assert m2["open_positions"] == []

    # TIME_EXIT close reason is accepted.
    code, r4 = order("BTC/USDT:4h", "a4")
    assert code == 200
    code, cl = c.call("POST", "/close", {"trade_id": r4["trade"]["id"], "price": 100.5,
                                        "reason": "TIME_EXIT"})
    assert code == 200 and cl["trade"]["exit_reason"] == "TIME_EXIT"
    code, bad = c.call("POST", "/close", {"trade_id": r4["trade"]["id"], "price": 100.5,
                                         "reason": "WHATEVER"})
    assert code == 400


# ─────────────────────────────────────────────────────────────────────────────
# TRADING RUNNER END TO END (PAPER EXECUTION SERVICE)
# ─────────────────────────────────────────────────────────────────────────────

def _runner(monkeypatch, tmp_path, folder="r", detector=None, total_capital=2500.0,
            exec_client=None, token="test-token"):
    holder = {"snap": None}
    runner = tr.TradingRunner(
        streams=[{"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"}],
        snapshot_fetcher=lambda sym, tf: holder["snap"],
        execution_client=exec_client, detector=detector or AlwaysUp(),
        model_meta=TEST_META if detector is None else None,
        min_confidence=0.45, total_capital=total_capital,
        enforce_freshness=False,
        now_fn=lambda: pd.Timestamp("2024-03-01 00:00", tz="UTC"),
        source_label="paper",
    )
    return runner, holder


def test_trading_runner_pending_next_bar_entry_tp_outcome_and_idempotency(
    tmp_path, db, exec_service, signal_case, monkeypatch
):
    c = exec_service()
    client = tr.HttpExecutionClient(base_url=c.base, token="test-token")
    runner, holder = _runner(monkeypatch, tmp_path, exec_client=client)
    df = signal_case["df"]
    i = signal_case["index"]
    sig = signal_case["signal"]
    snap_a = _snapshot(df.iloc[: i + 1], tmp_path, name="runner_a")
    assert snap_a.ok and snap_a.as_of == df.index[i]

    # Cycle 1: rule signal at the bar close -> pending order for the next bar.
    holder["snap"] = snap_a
    s1 = runner.run_cycle(force=True)
    assert s1["fatal"] is False and not s1["errors"]
    dec1 = s1["streams"]["BTC/USDT:1h"]["decision"]
    assert dec1["action"] == "LONG" and dec1["execution_status"] == "PENDING_NEXT_BAR"
    assert dec1["regime"] == "TRENDING_UP"
    assert len(storage.list_pending_orders(stream="BTC/USDT:1h", status="pending")) == 1
    assert c.call("GET", "/trades")[1]["trades"] == []
    regs = storage.list_regime_snapshots(stream="BTC/USDT:1h")
    assert len(regs) == 1 and regs[0]["regime"] == "TRENDING_UP"
    assert regs[0]["model_id"] == "regime-test"
    rec_a = storage.list_decision_records(stream="BTC/USDT:1h")[0]
    assert rec_a["decision_id"].startswith("dec_") and rec_a["action"] == "LONG"
    assert rec_a["execution_status"] == "PENDING_NEXT_BAR"
    assert rec_a["regime_id"].startswith("reg_")

    # Re-running the same bar must not create a second decision or pending order.
    s1b = runner.run_cycle(force=True)
    assert s1b["streams"]["BTC/USDT:1h"]["decision"].get("note") == "decision already recorded for this bar"
    assert len(storage.list_pending_orders(stream="BTC/USDT:1h", status="pending")) == 1
    assert len(storage.list_decision_records(stream="BTC/USDT:1h")) == 1

    # Cycle 2: next bar closes. The order fills at that bar's close (the price
    # visible when the cycle runs), and this entry bar is NOT used to mark it.
    bar_b = _next_bar(df, i, sig)
    snap_b = _snapshot(pd.concat([df.iloc[: i + 1], bar_b]), tmp_path, name="runner_b")
    assert snap_b.ok
    holder["snap"] = snap_b
    s2 = runner.run_cycle(force=True)
    assert s2["orders_submitted"] == 1 and not s2["errors"]
    assert s2["marked_closed"] == 0 and s2["outcomes_new"] == 0

    trades = c.call("GET", "/trades")[1]["trades"]
    assert len(trades) == 1
    t = trades[0]
    assert t["status"] == "OPEN" and t["stream"] == "BTC/USDT:1h"
    close_b = float(bar_b["close"].iloc[0])
    assert t["entry"] == pytest.approx(close_b * (1.0 + 5.0 / 10000.0))
    assert t["client_order_id"] == rec_a["decision_id"]
    # The entry bar's high/low did not close the trade (no look-ahead).
    assert storage.list_trade_outcomes(stream="BTC/USDT:1h") == []

    # Cycle 3: the following bar hits the target. Only now is it closed.
    ts_c = df.index[i + 1] + pd.Timedelta(hours=1)
    bar_c = pd.DataFrame({
        "open": [close_b], "high": [float(sig.tp) + 0.5],
        "low": [float(sig.stop) + 0.5], "close": [float(sig.tp) - 0.1],
        "volume": [1500.0],
    }, index=pd.DatetimeIndex([ts_c], name="timestamp"))
    holder["snap"] = _snapshot(pd.concat([df.iloc[: i + 1], bar_b, bar_c]), tmp_path, name="runner_c")
    s3 = runner.run_cycle(force=True)
    assert s3["marked_closed"] == 1 and s3["outcomes_new"] == 1

    trades = c.call("GET", "/trades")[1]["trades"]
    assert len(trades) == 1
    t = trades[0]
    assert t["status"] == "CLOSED"
    assert t["exit_reason"] == "TP" and t["exit_price"] == pytest.approx(sig.tp)

    pend = storage.list_pending_orders(stream="BTC/USDT:1h", status=None)[0]
    assert pend["status"] == "submitted" and pend["trade_id"] == t["id"]
    rec_after = storage.get_decision_record(rec_a["decision_id"])
    assert rec_after["execution_status"] == "CLOSED" and rec_after["trade_id"] == t["id"]

    outcomes = storage.list_trade_outcomes(stream="BTC/USDT:1h")
    assert len(outcomes) == 1
    o = outcomes[0]
    assert o["decision_id"] == rec_a["decision_id"] and o["side"] == "LONG"
    assert o["exit_reason"] == "take_profit" and o["exit_price"] == pytest.approx(sig.tp)
    assert o["regime"] == "TRENDING_UP" and o["model_id"] == "regime-test"
    assert o["rules_version"] == ec.RULES_VERSION and o["mode"] == "paper"
    assert o["funding"] == 0.0
    assert o["net_pnl"] == pytest.approx(t["pnl"], abs=1e-6)
    assert o["fees"] == pytest.approx(t["fee"], abs=1e-6)
    assert o["gross_pnl"] == pytest.approx(o["net_pnl"] + o["fees"], abs=1e-6)
    assert o["gross_pnl"] == pytest.approx((sig.tp - t["entry"]) * t["qty"], abs=1e-5)
    assert o["slippage_cost"] == pytest.approx(abs(t["entry"] - t["planned_price"]) * t["qty"], abs=1e-6)
    assert o["r_multiple"] == pytest.approx(o["net_pnl"] / rec_a["risk_amount"], abs=1e-5)
    # The decision context came from the signal bar; the outcome records that snapshot.
    assert o["snapshot_id"] == snap_a.snapshot_id and o["data_version"] == snap_a.data_version
    # Trade outcomes are append-only: a repeated cycle adds nothing.
    s4 = runner.run_cycle(force=True)
    assert s4["outcomes_new"] == 0
    assert len(storage.list_trade_outcomes(stream="BTC/USDT:1h")) == 1
    assert len(c.call("GET", "/trades")[1]["trades"]) == 1


def test_trading_runner_uncertain_regime_blocks_trade(tmp_path, db, exec_service, signal_case):
    c = exec_service()
    client = tr.HttpExecutionClient(base_url=c.base, token="test-token")
    runner, holder = _runner(None, tmp_path, detector=NeverSure(), exec_client=client)
    df = signal_case["df"]
    i = signal_case["index"]
    holder["snap"] = _snapshot(df.iloc[: i + 1], tmp_path, name="runner_unc")
    summary = runner.run_cycle(force=True)
    dec = summary["streams"]["BTC/USDT:1h"]["decision"]
    assert dec["action"] == "NO_TRADE" and dec["execution_status"] == "NO_TRADE"
    assert summary["streams"]["BTC/USDT:1h"]["regime"] == "UNCERTAIN"
    assert len(storage.list_pending_orders(stream="BTC/USDT:1h", status="pending")) == 0
    assert c.call("GET", "/trades")[1]["trades"] == []
    rec = storage.list_decision_records(stream="BTC/USDT:1h")[0]
    assert rec["action"] == "NO_TRADE" and rec["regime"] == "UNCERTAIN"
    assert any("UNCERTAIN" in r for r in rec["reasons"])


def test_trading_runner_ignores_stale_ccxt_data(tmp_path, db, exec_service, signal_case):
    """Live-sourced data that is older than one bar gives no trade (fail closed)."""
    c = exec_service()
    client = tr.HttpExecutionClient(base_url=c.base, token="test-token")
    runner, holder = _runner(None, tmp_path, exec_client=client)
    df = signal_case["df"]
    i = signal_case["index"]
    snap = _snapshot(df.iloc[: i + 1], tmp_path, name="runner_stale")
    snap.source = "ccxt:binance"
    holder["snap"] = snap
    # now_fn is 2024-03-01; the snapshot bar is from 2024-01-xx -> stale.
    summary = runner.run_cycle(force=True)
    assert summary["streams"]["BTC/USDT:1h"]["data_ok"] is False
    assert summary["streams"]["BTC/USDT:1h"]["regime"] == "UNCERTAIN"
    assert summary.get("orders_submitted", 0) == 0
    assert storage.list_pending_orders(status="pending") == []
    assert c.call("GET", "/trades")[1]["trades"] == []


def test_trading_runner_exits_on_gap_or_open_position(tmp_path, db, exec_service, signal_case):
    """A pending order is cancelled when the next open is outside stop/target."""
    c = exec_service()
    client = tr.HttpExecutionClient(base_url=c.base, token="test-token")
    runner, holder = _runner(None, tmp_path, exec_client=client)
    df = signal_case["df"]
    i = signal_case["index"]
    sig = signal_case["signal"]
    snap_a = _snapshot(df.iloc[: i + 1], tmp_path, name="gap_a")
    holder["snap"] = snap_a
    runner.run_cycle(force=True)
    # Next bar opens far above the target -> gap, no order.
    bar_b = _next_bar(df, i, sig)
    bar_b["open"] = float(sig.tp) + 5.0
    bar_b["high"] = float(sig.tp) + 6.0
    bar_b["low"] = float(sig.tp) + 4.0
    bar_b["close"] = float(sig.tp) + 5.0
    holder["snap"] = _snapshot(pd.concat([df.iloc[: i + 1], bar_b]), tmp_path, name="gap_b")
    s2 = runner.run_cycle(force=True)
    assert s2["orders_submitted"] == 0 and s2["pending_cancelled"] == 1
    assert c.call("GET", "/trades")[1]["trades"] == []
    pend = storage.list_pending_orders(stream="BTC/USDT:1h", status=None)[0]
    assert pend["status"] == "cancelled" and "outside stop/target" in (pend.get("note") or "")
    dec = storage.get_decision_record(pend["decision_id"])
    assert dec["execution_status"] == "CANCELLED_GAP"


# ─────────────────────────────────────────────────────────────────────────────
# LEARNING: PAPER READINESS, ECE, GATES, JOB, ACTIVATION
# ─────────────────────────────────────────────────────────────────────────────

def _outcomes(per_stream, weeks=5.0, start="2024-01-01"):
    t0 = pd.Timestamp(start, tz="UTC")
    rows = []
    for sid, n in per_stream.items():
        for k in range(n):
            rows.append({
                "stream": sid, "entry_ts": ec.iso_utc(t0),
                "exit_ts": ec.iso_utc(t0 + pd.Timedelta(days=weeks * 7)),
                "net_pnl": 1.0,
            })
    return rows


def test_paper_readiness_evaluation_vs_promotion():
    per = {s["stream"]: 30 for s in STREAMS}
    r = lj.paper_readiness(_outcomes(per, weeks=5.0), STREAMS)
    assert r["total_trades"] == 120 and r["weeks"] == pytest.approx(5.0)
    assert r["evaluation_ready"] is True and r["promotion_ready"] is True
    assert r["missing_streams"] == [] and r["reasons"] == []

    # 30 trades in total: evaluation can start, promotion is blocked.
    small = {"BTC/USDT:1h": 8, "BTC/USDT:4h": 8, "ETH/USDT:1h": 7, "ETH/USDT:4h": 7}
    r2 = lj.paper_readiness(_outcomes(small, weeks=5.0), STREAMS)
    assert r2["total_trades"] == 30
    assert r2["evaluation_ready"] is True and r2["promotion_ready"] is False
    assert len(r2["missing_streams"]) == 4

    # 100+ total, but one stream below 30 -> blocked.
    uneven = {"BTC/USDT:1h": 40, "BTC/USDT:4h": 40, "ETH/USDT:1h": 25, "ETH/USDT:4h": 10}
    r3 = lj.paper_readiness(_outcomes(uneven, weeks=5.0), STREAMS)
    assert r3["total_trades"] == 115 and r3["promotion_ready"] is False
    assert r3["missing_streams"] == ["ETH/USDT:1h", "ETH/USDT:4h"]

    # Enough trades, but less than 4 weeks -> blocked.
    r4 = lj.paper_readiness(_outcomes(per, weeks=3.5), STREAMS)
    assert r4["weeks"] == pytest.approx(3.5) and r4["promotion_ready"] is False
    assert any("4 weeks" in x for x in r4["reasons"])

    # No outcomes.
    r5 = lj.paper_readiness([], STREAMS)
    assert r5["total_trades"] == 0 and r5["evaluation_ready"] is False
    assert r5["promotion_ready"] is False


def test_ece_computation_and_gate_rules():
    metrics = {"n": 100, "reliability": [
        {"bin": "0.7-0.8", "n": 60, "mean_confidence": 0.80, "accuracy": 0.75},
        {"bin": "0.5-0.6", "n": 40, "mean_confidence": 0.60, "accuracy": 0.70},
    ]}
    assert lj.compute_ece(metrics) == pytest.approx((60 * 0.05 + 40 * 0.10) / 100)
    assert lj.compute_ece({"n": 10, "reliability": []}) is None

    # Accepted rule: ECE <= 0.05 absolute, and <= 0.02 above the current model.
    assert lj.ece_gate(0.04, 0.03)["pass"] is True
    assert lj.ece_gate(0.05, 0.03)["pass"] is True        # at the absolute cap
    assert lj.ece_gate(0.045, 0.025)["pass"] is True      # delta exactly 0.02
    assert lj.ece_gate(0.045, 0.02)["pass"] is False      # delta 0.025 > 0.02
    assert lj.ece_gate(0.06, 0.01)["pass"] is False       # above the absolute cap
    g = lj.ece_gate(0.06, 0.01)
    assert len(g["reasons"]) >= 1 and g["absolute_cap"] == 0.05 and g["delta_cap"] == 0.02
    assert lj.ece_gate(None, 0.02)["pass"] is False


def _eval_fixture():
    cand = {"macro_f1": 0.70, "log_loss": 0.90, "accuracy": 0.72, "uncertain_rate": 0.20, "n": 400}
    base = {"macro_f1": 0.60, "log_loss": 1.00, "accuracy": 0.65, "uncertain_rate": 0.22, "n": 400}
    per = {}
    for s in STREAMS:
        per[s["stream"]] = {
            "symbol": s["symbol"], "timeframe": s["timeframe"], "data_version": "dv",
            "n_oof_rows": 100,
            "candidate_metrics": {"macro_f1": 0.70, "log_loss": 0.90, "accuracy": 0.72, "uncertain_rate": 0.20},
            "baseline_metrics": {"macro_f1": 0.65, "log_loss": 0.98, "accuracy": 0.66, "uncertain_rate": 0.22},
            "candidate_ece": 0.04, "baseline_ece": 0.03,
        }
    return {
        "model_id": "regime-new", "model_type": "lightgbm",
        "artifact_sha256": "abc123", "data_version": "BTC/USDT:1h=dv1|BTC/USDT:4h=dv2",
        "folds": 5, "embargo": 10, "min_train": 200, "min_test": 50,
        "pooled": {"candidate": cand, "baseline": base},
        "per_dataset": per,
        "bootstrap": {
            "macro_f1_delta": 0.10, "macro_f1_ci_low": 0.04, "macro_f1_ci_high": 0.16,
            "log_loss_delta": -0.10, "log_loss_ci_low": -0.16, "log_loss_ci_high": -0.04,
        },
        "ece": {"candidate": 0.04, "baseline": 0.03},
        "shadow": {"model_id": "regime-new", "n_trades": 120, "trade_edge_improved": True},
    }


def _ready_fixture():
    per = {s["stream"]: 30 for s in STREAMS}
    return {
        "promotion_ready": True, "evaluation_ready": True, "weeks": 5.0,
        "total_trades": 120, "per_stream": per, "reasons": [],
    }


def test_promotion_gates_follow_adr_rules():
    ev, ready = _eval_fixture(), _ready_fixture()
    gates = lj.evaluate_gates(ev, ready, config_hash="cfg1")
    assert set(gates) == {"reproducible", "no_leakage", "beats_baselines",
                          "calibration", "stable", "paper_evidence", "shadow_evidence"}
    assert all(g["pass"] for g in gates.values())

    # No shadow evidence for the candidate -> promotion blocked.
    ev_noshadow = _eval_fixture()
    ev_noshadow.pop("shadow")
    g_ns = lj.evaluate_gates(ev_noshadow, ready, config_hash="cfg1")
    assert g_ns["shadow_evidence"]["pass"] is False

    # Weak OOS gain -> beats_baselines fails.
    ev2 = _eval_fixture()
    ev2["bootstrap"]["macro_f1_ci_low"] = -0.01
    assert lj.evaluate_gates(ev2, ready, config_hash="cfg1")["beats_baselines"]["pass"] is False
    ev3 = _eval_fixture()
    ev3["bootstrap"]["log_loss_ci_high"] = 0.01
    assert lj.evaluate_gates(ev3, ready, config_hash="cfg1")["beats_baselines"]["pass"] is False

    # ECE: 0.06 absolute -> fail; 0.045 vs champion 0.02 -> delta 0.025 -> fail.
    ev4 = _eval_fixture()
    ev4["ece"] = {"candidate": 0.06, "baseline": 0.04}
    g4 = lj.evaluate_gates(ev4, ready, config_hash="cfg1")
    assert g4["calibration"]["pass"] is False
    ev5 = _eval_fixture()
    ev5["ece"] = {"candidate": 0.045, "baseline": 0.02}
    g5 = lj.evaluate_gates(ev5, ready, config_hash="cfg1")
    assert g5["calibration"]["pass"] is False
    assert g5["calibration"]["reference"] == "rule baseline"
    # Champion ECE is the reference when a champion exists.
    champion = {"model_id": "regime-old", "metrics": {"ece": 0.02}}
    g6 = lj.evaluate_gates(ev5, ready, champion=champion, config_hash="cfg1")
    assert g6["calibration"]["pass"] is False and g6["calibration"]["reference"] == "regime-old"
    # 0.04 vs champion 0.03 passes both limits.
    g7 = lj.evaluate_gates(_eval_fixture(), ready, champion={"model_id": "c", "metrics": {"ece": 0.03}}, config_hash="cfg1")
    assert g7["calibration"]["pass"] is True

    # One weak stream -> stable fails.
    ev7 = _eval_fixture()
    ev7["per_dataset"]["ETH/USDT:1h"]["candidate_metrics"]["macro_f1"] = 0.50
    assert lj.evaluate_gates(ev7, ready, config_hash="cfg1")["stable"]["pass"] is False

    # Paper evidence gate fails until promotion minimums are met.
    not_ready = dict(ready, promotion_ready=False, weeks=3.0, total_trades=40,
                     reasons=["Promotion needs at least 4 weeks of paper trading (has 3.00)."])
    gp = lj.evaluate_gates(ev, not_ready, config_hash="cfg1")
    assert gp["paper_evidence"]["pass"] is False
    assert any("4 weeks" in x for x in gp["paper_evidence"].get("reasons", [])) or \
        "4 weeks" in gp["paper_evidence"]["detail"]


def test_learning_job_runs_and_never_self_promotes(tmp_path, db):
    df = make_clean_df(n=420, seed=1)
    snap = _snapshot(df, tmp_path, name="learn_a")

    def fetcher(symbol, timeframe):
        return snap

    res = lj.run_learning_job(
        streams=[{"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"}],
        snapshot_fetcher=fetcher, n_folds=2, embargo=5, min_train=180, min_test=40,
        min_confidence=0.45, vp_window=200, vp_bins=40, created_by="test_job",
    )
    assert res["status"] == "gates_failed", res.get("error")
    assert res["all_pass"] is False
    assert set(res["gates"]) == {"reproducible", "no_leakage", "beats_baselines",
                                 "calibration", "stable", "paper_evidence", "shadow_evidence"}
    assert res["gates"]["paper_evidence"]["pass"] is False
    assert res["gates"]["shadow_evidence"]["pass"] is False
    assert res["gates"]["no_leakage"]["pass"] is True
    assert res["promotion_request_id"] is None and res["approval_id"] is None
    assert res["model_id"].startswith("regime-lightgbm-")
    assert res["artifact_sha256"] and res["ece"]["candidate"] is not None
    # Nothing was promoted and no approval request was created without all gates.
    assert storage.list_promotion_requests() == []
    assert storage.get_champion_model() is None
    assert storage.list_approvals() == []
    models = storage.list_models()
    assert len(models) == 1 and models[0]["model_id"] == res["model_id"]
    assert models[0]["status"] == "candidate"
    runs = storage.list_learning_runs()
    assert len(runs) == 1 and runs[0]["status"] == "gates_failed"
    assert runs[0]["run_id"] == res["run_id"]
    # Report shows the failing gate and the control note.
    assert "paper_evidence" in runs[0]["report"] and "never promotes" in runs[0]["report"]


def test_learning_job_invalid_data_fails_cleanly(tmp_path, db):
    df = make_clean_df(n=60, seed=3, prepare=False)
    df.iloc[-1, df.columns.get_loc("high")] = df.iloc[-1]["low"] * 0.5
    write_frozen(tmp_path / "bad", df)
    fetch = ec.make_snapshot_fetcher("frozen", frozen_dir=tmp_path / "bad")
    res = lj.run_learning_job(
        streams=[{"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"}],
        snapshot_fetcher=fetch, n_folds=2, min_train=100, min_test=20,
    )
    assert res["status"] == "failed" and "invalid data" in res["error"].lower()
    assert storage.list_learning_runs()[0]["status"] == "failed"
    assert storage.list_models() == []


def test_promotion_activation_requires_admin_and_approved_request(db):
    storage.register_model({"model_id": "regime-old", "model_type": "rule", "version": "1.0",
                            "status": "champion", "metrics": {}})
    storage.register_model({"model_id": "regime-new", "model_type": "lightgbm", "version": "1.0",
                            "status": "candidate", "metrics": {"ece": 0.04}})
    aid = storage.request_approval("deploy_production_model", "Promote regime-new",
                                   requested_by="learning_job")
    storage.save_promotion_request({
        "request_id": "prom_1", "candidate_id": "regime-new", "model_id": "regime-new",
        "model_type": "lightgbm", "requested_by": "learning_job",
        "status": "awaiting_approval", "approval_id": aid, "summary": "test",
        "gates": {"calibration": {"pass": True}}, "details": {},
    })
    # Not approved yet: nobody can activate.
    with pytest.raises(PermissionError):
        lj.activate_promotion("prom_1", activated_by="owner", role="owner")
    # A human admin approves the approval record.
    storage.decide_approval(aid, True, "owner", role="owner")
    # Non-admin cannot activate, even after approval.
    with pytest.raises(PermissionError):
        lj.activate_promotion("prom_1", activated_by="trader1", role="trader")
    assert storage.get_champion_model()["model_id"] == "regime-old"
    # Admin activates: champion changes, old champion is retired, live stays off.
    res = lj.activate_promotion("prom_1", activated_by="owner", role="owner")
    assert res["ok"] is True and res["live_trading"] is False and res["model_id"] == "regime-new"
    assert storage.get_champion_model()["model_id"] == "regime-new"
    assert storage.get_model("regime-old")["status"] == "retired"
    req = storage.get_promotion_request("prom_1")
    assert req["status"] == "active" and req["decided_by"] == "owner"
    # Activating twice is a no-op.
    assert lj.activate_promotion("prom_1", activated_by="owner", role="owner")["already_active"] is True
    # A rejected approval can never be activated.
    aid2 = storage.request_approval("deploy_production_model", "reject me", requested_by="learning_job")
    storage.save_promotion_request({
        "request_id": "prom_2", "candidate_id": "regime-new", "model_id": "regime-new",
        "model_type": "lightgbm", "requested_by": "learning_job",
        "status": "awaiting_approval", "approval_id": aid2, "summary": "x", "gates": {}, "details": {},
    })
    storage.decide_approval(aid2, False, "owner", role="owner")
    with pytest.raises(PermissionError):
        lj.activate_promotion("prom_2", activated_by="owner", role="admin")
    assert storage.get_promotion_request("prom_2")["status"] == "awaiting_approval"
    with pytest.raises(PermissionError):
        lj.activate_promotion("prom_2", activated_by="x", role="trader")


# ─────────────────────────────────────────────────────────────────────────────
# LEGACY WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def test_regime_context_same_features_build_later_bar_mutation_keeps_context(tmp_path, db):
    """A second causal check: a snapshot ending at t is unchanged by any later data."""
    df = make_clean_df(n=420, seed=11)
    cut = 360
    snap = _snapshot(df.iloc[:cut], tmp_path, name="causal2")
    ctx_before = ml_engine.detect_regime(snap, min_confidence=0.45)
    df2 = df.copy()
    df2.loc[df2.index[cut]:, ["close", "open", "high", "low"]] *= 2.0
    snap_again = _snapshot(df2.iloc[:cut], tmp_path, name="causal2b")
    ctx_after = ml_engine.detect_regime(snap_again, min_confidence=0.45)
    assert ctx_after.regime_id == ctx_before.regime_id
    assert ctx_after.to_dict() == ctx_before.to_dict()


def test_ml_system_wrapper_is_deprecated_and_uses_shared_data_engine(tmp_path, db):
    src = open(ml_system.__file__, encoding="utf-8").read().lower()
    assert "yfinance" not in src and "import yahoo" not in src
    assert "yfinance" not in sys.modules
    df = make_clean_df(n=420, seed=11)
    snap = _snapshot(df, tmp_path, name="wrapper")
    with pytest.warns(DeprecationWarning):
        eng = ml_system.LiveInferenceEngine(detector=AlwaysUp(), model_meta=TEST_META)
    with pytest.warns(DeprecationWarning):
        ctx = eng.predict("BTC/USDT", "1h", snapshot=snap)
    assert ctx.regime == "TRENDING_UP" and isinstance(ctx, ec.RegimeContext)
    with pytest.warns(DeprecationWarning):
        assert "snapshot" in ml_system.data_source()
    assert hasattr(ml_system, "TradingSystem") and hasattr(ml_system, "RefitEngine")
    assert hasattr(ml_system, "PaperTrader")
    # Importing the wrapper must not touch the network or the champion model file.
    assert "requests" not in src and "urllib" not in src


# ─────────────────────────────────────────────────────────────────────────────
# REVIEW FIXES: MULTI-STREAM LEARNING, LINKED EVIDENCE, ADMIN STORAGE, MARK
# ─────────────────────────────────────────────────────────────────────────────

def test_learning_challenger_handles_multi_stream_shared_timestamps(tmp_path, db):
    """BTC and ETH on the same timeframe share timestamps; the fit must not crash."""
    df = make_clean_df(n=420, seed=5)
    snap_b = _snapshot(df, tmp_path, symbol="BTC/USDT", name="multi_b")
    snap_e = _snapshot(df, tmp_path, symbol="ETH/USDT", name="multi_e")
    assert snap_b.as_of == snap_e.as_of
    ev = lj.evaluate_challenger(
        [snap_b, snap_e], n_folds=2, embargo=5, min_train=180, min_test=40,
        vp_bins=40, register=False,
    )
    assert ev["pooled"]["candidate"]["n"] > 0
    assert ev["bootstrap"]["grouped"] is True and ev["bootstrap"]["n_groups"] == 2
    assert set(ev["per_dataset"]) == {"BTC/USDT:1h", "ETH/USDT:1h"}
    assert ev["model_id"].startswith("regime-lightgbm-")


def test_paper_readiness_links_model_and_mode():
    rows = []
    for s in STREAMS:
        for _ in range(30):
            rows.append({
                "stream": s["stream"], "entry_ts": "2024-01-01T00:00:00+00:00",
                "exit_ts": "2024-02-15T00:00:00+00:00", "net_pnl": 1.0,
                "model_id": "regime-new", "mode": "paper",
            })
    # One trade from another model and one from another mode must not count.
    rows.append({
        "stream": "BTC/USDT:1h", "entry_ts": "2024-01-01T00:00:00+00:00",
        "exit_ts": "2024-02-15T00:00:00+00:00", "net_pnl": 1.0,
        "model_id": "regime-old", "mode": "paper",
    })
    rows.append({
        "stream": "BTC/USDT:1h", "entry_ts": "2024-01-01T00:00:00+00:00",
        "exit_ts": "2024-02-15T00:00:00+00:00", "net_pnl": 1.0,
        "model_id": "regime-new", "mode": "testnet",
    })
    r = lj.paper_readiness(rows, STREAMS, model_id="regime-new", mode="paper")
    assert r["total_trades"] == 120 and r["promotion_ready"] is True
    assert r["skipped_unlinked"] == 2
    assert r["model_id_filter"] == "regime-new" and r["mode_filter"] == "paper"
    r2 = lj.paper_readiness(rows, STREAMS, model_id="regime-other", mode="paper")
    assert r2["total_trades"] == 0 and r2["promotion_ready"] is False


def test_storage_approval_requires_admin_role(db):
    aid = storage.request_approval("deploy_production_model", "test admin gate")
    storage.create_user("trader1", "longenough1", role="trader")
    with pytest.raises(PermissionError):
        storage.decide_approval(aid, True, "trader1")
    with pytest.raises(PermissionError):
        storage.decide_approval(aid, True, "unknown_user")
    assert storage.get_approval(aid)["status"] == "pending"
    storage.create_user("owner1", "longenough2", role="owner")
    storage.decide_approval(aid, True, "owner1")
    assert storage.get_approval(aid)["status"] == "approved"


def test_mark_exclude_ids_skips_new_entry_bar(exec_service):
    c = exec_service()
    code, r = c.call("POST", "/orders", {
        "symbol": "BTC/USDT", "side": "BUY", "price": 100.0, "stop": 98.0,
        "take_profit": 106.0, "qty": 0.1, "reference_price": 100.0,
        "client_order_id": "ex1", "stream": "BTC/USDT:1h", "source": "test",
    })
    assert code == 200 and r["ok"]
    tid = r["trade"]["id"]
    code, m = c.call("POST", "/mark", {
        "bars": {"BTC/USDT:1h": {"high": 110.0, "low": 90.0}},
        "exclude_ids": [tid],
    })
    assert code == 200 and m["closed"] == []
    assert any(t["id"] == tid for t in m["open_positions"])
    code, m2 = c.call("POST", "/mark", {
        "bars": {"BTC/USDT:1h": {"high": 110.0, "low": 90.0}},
    })
    assert m2["closed"][0]["id"] == tid and m2["closed"][0]["exit_reason"] == "SL"


def test_ccxt_symbol_uses_one_market_type():
    assert ec.ccxt_symbol("BTC/USDT") == "BTC/USDT:USDT"
    assert ec.ccxt_symbol("BTCUSDT") == "BTC/USDT:USDT"
    assert ec.ccxt_symbol("BTC/USDT:USDT") == "BTC/USDT:USDT"
    assert ec.ccxt_symbol("BTC/USDT", "spot") == "BTC/USDT"


def test_runner_needs_full_vp_window_before_any_signal(tmp_path, db, signal_case):
    runner, holder = _runner(None, tmp_path)
    df = signal_case["df"]
    i = signal_case["index"]
    assert i >= 200
    # 199 closed bars: no signal, same as the backtest (NO_TRADE).
    snap_short = _snapshot(df.iloc[i - 199:i], tmp_path, name="short_history")
    assert snap_short.ok and len(snap_short.bars) == 199
    assert runner._signals(snap_short) == []
    # 200 or more closed bars: the rule can signal.
    snap_full = _snapshot(df.iloc[: i + 1], tmp_path, name="full_history")
    assert len(snap_full.bars) >= 200
    assert len(runner._signals(snap_full)) >= 1


def test_runner_account_position_cap_blocks_second_stream(tmp_path, db, signal_case):
    """One account position: BTC open blocks a new ETH entry in another stream."""
    class _FakeExec:
        def __init__(self, trades):
            self.trades = trades
            self.placed = []

        def place_order(self, body):
            self.placed.append(body)
            return 200, {"ok": True, "trade": {"id": 99, "status": "OPEN"}}

    trades = [{"id": 1, "symbol": "BTC/USDT", "stream": "BTC/USDT:1h", "side": "BUY",
               "qty": 0.1, "entry": 100.0, "stop": 98.0, "status": "OPEN"}]
    fake = _FakeExec(trades)
    df = signal_case["df"]
    i = signal_case["index"]
    snap = _snapshot(df.iloc[: i + 1], tmp_path, name="cap", symbol="ETH/USDT")
    runner = tr.TradingRunner(
        streams=[
            {"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"},
            {"stream": "ETH/USDT:1h", "symbol": "ETH/USDT", "timeframe": "1h"},
        ],
        snapshot_fetcher=lambda sym, tf: snap,
        execution_client=fake, detector=AlwaysUp(), model_meta=TEST_META,
        total_capital=2500.0, enforce_freshness=False,
    )
    decision = {"symbol": "ETH/USDT", "action": "LONG", "stop": 98.0,
                "take_profit": 106.0, "qty": 0.1}
    order = {"symbol": "ETH/USDT", "side": "BUY", "price": 100.0, "stop": 98.0,
             "take_profit": 106.0, "qty": 0.1, "client_order_id": "dec_cap",
             "stream": "ETH/USDT:1h"}
    storage.save_pending_order({
        "decision_id": "dec_cap", "stream": "ETH/USDT:1h", "symbol": "ETH/USDT",
        "timeframe": "1h", "signal_bar_ts": ec.iso_utc(snap.as_of), "status": "pending",
        "payload": {"decision": decision, "order": order},
    })
    summary = {"errors": [], "pending_cancelled": 0}
    runner._submit_pending(
        {"decision_id": "dec_cap", "stream": "ETH/USDT:1h",
         "symbol": "ETH/USDT", "signal_bar_ts": ec.iso_utc(snap.as_of),
         "payload": {"decision": decision, "order": order}},
        snap, trades, summary,
    )
    assert fake.placed == []
    assert summary["pending_cancelled"] == 1
    pend = storage.list_pending_orders(stream="ETH/USDT:1h", status=None)[0]
    assert pend["status"] == "cancelled"
    assert "account position cap" in (pend.get("note") or "")


def test_account_risk_cap_blocks_decision():
    sig = StrategySignal(direction="LONG", entry=100.0, stop=98.5, tp=105.0, rr=3.33,
                         level_name="VAL", level_price=99.0, reason="test signal")
    state = RiskState(balance=10000.0, equity=10000.0, peak_equity=10000.0,
                      day_start_equity=10000.0, open_positions=0, open_risk_amount=190.0)
    risk = StrategyRiskConfig(max_account_risk_pct=2.0)
    dec = decide_trade(sig, {"regime": "TRENDING_UP", "confidence": 0.9}, state,
                       risk, CostModel(), symbol="BTC/USDT")
    # New trade risk is 1% = 100; 190 + 100 = 290 > 2% of 10000 = 200.
    assert dec.action == "NO_TRADE"
    assert any("Account risk" in r for r in dec.reasons)
    state.open_risk_amount = 0.0
    dec2 = decide_trade(sig, {"regime": "TRENDING_UP", "confidence": 0.9}, state,
                        risk, CostModel(), symbol="BTC/USDT")
    assert dec2.action == "LONG"


def test_backtest_enters_at_next_bar_close_and_waits_for_vp_window():
    import research_engine as rx
    df = make_clean_df(n=520, seed=11)
    res = rx.run_regime_backtest(
        df, None, symbol="BTC/USDT", timeframe="1h", costs=CostModel(),
        regime_enabled=False, vp_window=200,
    )
    assert res.total_trades > 0
    for t in res.trades:
        si = int(df.index.get_loc(pd.Timestamp(t["signal_time"])))
        ei = int(df.index.get_loc(pd.Timestamp(t["entry_time"])))
        assert si >= 199                      # full 200-bar VP window
        assert ei == si + 1                   # next bar
        close_e = float(df["close"].iloc[ei])
        assert abs(t["entry"] - close_e) / close_e <= 0.002


# ─────────────────────────────────────────────────────────────────────────────
# v4.6: SHADOW MODE, PAPER EQUITY SNAPSHOTS, ONE ACCOUNT POSITION CAP
# ─────────────────────────────────────────────────────────────────────────────

SHADOW_META = {"model_id": "regime-shadow", "model_type": "rule", "model_version": "1.0"}


def test_shadow_mode_runs_both_arms_without_orders(tmp_path, db, exec_service, signal_case):
    """Champion arm and challenger arm fill on the same bars; only the champion orders."""
    c = exec_service()
    client = tr.HttpExecutionClient(base_url=c.base, token="test-token")
    holder = {"snap": None}
    runner = tr.TradingRunner(
        streams=[{"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"}],
        snapshot_fetcher=lambda sym, tf: holder["snap"],
        execution_client=client, detector=AlwaysUp(), model_meta=TEST_META,
        shadow_detector=AlwaysUp(), shadow_meta=SHADOW_META,
        min_confidence=0.45, total_capital=2500.0, enforce_freshness=False,
        now_fn=lambda: pd.Timestamp("2024-03-01 00:00", tz="UTC"), source_label="paper",
    )
    df = signal_case["df"]
    i = signal_case["index"]
    sig = signal_case["signal"]
    snap_a = _snapshot(df.iloc[: i + 1], tmp_path, name="shadow_a")
    holder["snap"] = snap_a

    # Cycle 1: champion pending order + shadow PENDING rows. No order for shadow.
    s1 = runner.run_cycle(force=True)
    assert s1["fatal"] is False and not s1["errors"], s1.get("errors")
    assert len(storage.list_pending_orders(stream="BTC/USDT:1h", status="pending")) == 1
    assert c.call("GET", "/trades")[1]["trades"] == []
    pending = storage.list_shadow_trades(stream="BTC/USDT:1h", status="PENDING")
    assert {r["arm"] for r in pending} == {"champion", "challenger"}
    assert {r["model_id"] for r in pending} == {"regime-test", "regime-shadow"}
    assert s1["shadow_opened"] == 0 and s1["shadow_closed"] == 0
    # The paper equity snapshot is stored after the cycle.
    eqs = storage.list_equity_snapshots()
    assert len(eqs) == 1 and eqs[0]["equity"] == pytest.approx(2500.0)
    assert eqs[0]["mode"] == "paper" and eqs[0]["model_id"] == "regime-test"
    assert eqs[0]["open_positions"] == 0

    # Cycle 2: next bar closes. Champion fills through the Execution Service.
    # Both shadow arms open at this close with adverse slippage and are not
    # marked on the entry bar, even though its high hits the target.
    bar_b = _next_bar(df, i, sig)
    snap_b = _snapshot(pd.concat([df.iloc[: i + 1], bar_b]), tmp_path, name="shadow_b")
    holder["snap"] = snap_b
    s2 = runner.run_cycle(force=True)
    assert s2["orders_submitted"] == 1 and not s2["errors"], s2.get("errors")
    assert s2["shadow_opened"] == 2 and s2["shadow_closed"] == 0
    assert len(c.call("GET", "/trades")[1]["trades"]) == 1   # champion order only
    close_b = float(bar_b["close"].iloc[0])
    opened = storage.list_shadow_trades(stream="BTC/USDT:1h", status="OPEN")
    assert {r["arm"] for r in opened} == {"champion", "challenger"}
    for r in opened:
        assert r["entry_price"] == pytest.approx(close_b * (1.0 + 5.0 / 10000.0))
        assert r["entry_ts"] == ec.iso_utc(snap_b.as_of)
        assert r["fees"] == pytest.approx(r["qty"] * r["entry_price"] * 0.001)
        assert r["stop"] == pytest.approx(sig.stop) and r["take_profit"] == pytest.approx(sig.tp)
    # Shadow fills are not paper outcomes.
    assert storage.list_trade_outcomes(stream="BTC/USDT:1h") == []

    # Cycle 3: the next bar hits the target. Paper trade and both shadow arms close.
    ts_c = df.index[i + 1] + pd.Timedelta(hours=1)
    bar_c = pd.DataFrame({
        "open": [close_b], "high": [float(sig.tp) + 0.5],
        "low": [float(sig.stop) + 0.5], "close": [float(sig.tp) - 0.1],
        "volume": [1500.0],
    }, index=pd.DatetimeIndex([ts_c], name="timestamp"))
    holder["snap"] = _snapshot(pd.concat([df.iloc[: i + 1], bar_b, bar_c]),
                              tmp_path, name="shadow_c")
    s3 = runner.run_cycle(force=True)
    assert s3["marked_closed"] == 1 and s3["outcomes_new"] == 1
    assert s3["shadow_closed"] == 2
    closed = storage.list_shadow_trades(stream="BTC/USDT:1h", status="CLOSED")
    assert {r["arm"] for r in closed} == {"champion", "challenger"}
    for r in closed:
        assert r["exit_reason"] == "TP" and r["exit_price"] == pytest.approx(sig.tp)
        assert r["gross_pnl"] == pytest.approx((sig.tp - r["entry_price"]) * r["qty"], abs=1e-6)
        assert r["net_pnl"] == pytest.approx(r["gross_pnl"] - r["fees"], abs=1e-6)
        assert r["net_pnl"] > 0 and r["holding_bars"] == 1
    # Both arms traded the same signal bar and the same exit bar.
    assert {r["signal_bar_ts"] for r in closed} == {ec.iso_utc(snap_a.as_of)}
    assert {r["exit_ts"] for r in closed} == {ec.iso_utc(ts_c)}
    # Shadow never sent an order: the Execution Service still has one trade.
    assert len(c.call("GET", "/trades")[1]["trades"]) == 1
    # One equity snapshot per cycle.
    assert len(storage.list_equity_snapshots()) == 3


def _seed_shadow(model_id, arm, n, net_each, *, prefix=""):
    start = pd.Timestamp("2024-01-01", tz="UTC")
    for k in range(n):
        ts = start + pd.Timedelta(hours=k + 1)
        storage.save_shadow_trade({
            "arm": arm, "model_id": model_id,
            "decision_id": f"shd_{prefix}{arm}_{model_id}_{k}",
            "stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h",
            "signal_bar_ts": ec.iso_utc(ts - pd.Timedelta(hours=1)),
            "status": "CLOSED", "action": "LONG", "entry": 100.0, "stop": 98.0,
            "take_profit": 104.0, "qty": 1.0, "notional": 100.0, "risk_amount": 2.0,
            "entry_ts": ec.iso_utc(ts - pd.Timedelta(hours=1)), "entry_price": 100.0,
            "exit_ts": ec.iso_utc(ts), "exit_price": 100.0 + net_each, "exit_reason": "TP",
            "fees": 0.2, "gross_pnl": net_each + 0.2, "net_pnl": net_each,
            "r_multiple": net_each / 2.0, "holding_bars": 1,
        })


def test_shadow_gate_needs_forward_edge_and_admin_activation(db):
    storage.register_model({"model_id": "regime-champ", "model_type": "rule",
                            "version": "1.0", "status": "champion"})
    storage.register_model({"model_id": "regime-new2", "model_type": "lightgbm",
                            "version": "1.0", "status": "candidate"})
    # Only an admin can start Shadow Mode, and only for a candidate model.
    with pytest.raises(PermissionError):
        lj.activate_shadow("regime-new2", activated_by="trader1", role="trader")
    with pytest.raises(ValueError):
        lj.activate_shadow("regime-champ", activated_by="owner", role="owner")
    res = lj.activate_shadow("regime-new2", activated_by="owner", role="owner")
    assert res["ok"] and res["status"] == "shadow"
    assert res["orders"] is False and res["live_trading"] is False
    assert storage.get_shadow_model()["model_id"] == "regime-new2"

    # No shadow trades yet: the gate fails with a reason.
    empty = lj.shadow_evaluation("regime-new2", champion_id="regime-champ")
    assert empty["n_trades"] == 0 and empty["trade_edge_improved"] is False and empty["reasons"]

    _seed_shadow("regime-champ", "champion", 30, 1.0)
    _seed_shadow("regime-new2", "challenger", 99, 2.0)
    not_enough = lj.shadow_evaluation("regime-new2", champion_id="regime-champ")
    assert not_enough["n_trades"] == 99 and not_enough["trade_edge_improved"] is False
    assert any("100" in r for r in not_enough["reasons"])
    _seed_shadow("regime-new2", "challenger", 1, 2.0, prefix="b")

    good = lj.shadow_evaluation("regime-new2", champion_id="regime-champ")
    assert good["n_trades"] == 100 and good["champion_n_trades"] == 30
    assert good["trade_edge_improved"] is True and good["reasons"] == []
    assert good["net_pnl_delta"] == pytest.approx(170.0)
    assert good["expectancy_delta"] == pytest.approx(1.0)
    # Gate G7 passes only when the shadow evidence belongs to this candidate.
    ev = _eval_fixture()
    ev["model_id"] = "regime-new2"
    ev["shadow"] = good
    gates = lj.evaluate_gates(ev, _ready_fixture(), config_hash="cfg1")
    assert gates["shadow_evidence"]["pass"] is True
    ev_other = dict(ev, shadow=dict(good, model_id="regime-other"))
    assert lj.evaluate_gates(ev_other, _ready_fixture(), config_hash="cfg1")["shadow_evidence"]["pass"] is False
    # No shadow evidence -> blocked, with the start command in the detail.
    ev_none = dict(ev)
    ev_none.pop("shadow")
    g_none = lj.evaluate_gates(ev_none, _ready_fixture(), config_hash="cfg1")
    assert g_none["shadow_evidence"]["pass"] is False
    assert "learning_jobs.py shadow" in g_none["shadow_evidence"]["detail"]

    # A weaker challenger with 100 shadow trades does not show an improved edge.
    _seed_shadow("regime-weak", "challenger", 100, 0.5)
    weak = lj.shadow_evaluation("regime-weak", champion_id="regime-champ")
    assert weak["n_trades"] == 100 and weak["trade_edge_improved"] is False
    assert any("net PnL" in r for r in weak["reasons"])
    # Too few champion-arm trades: comparison blocked even if the challenger is better.
    _seed_shadow("regime-few", "challenger", 100, 5.0)
    few = lj.shadow_evaluation("regime-few", champion_id="regime-missing")
    assert few["trade_edge_improved"] is False
    assert any("Champion arm" in r for r in few["reasons"])

    # Starting shadow mode for another model returns the old shadow model to candidate.
    storage.register_model({"model_id": "regime-new3", "model_type": "lightgbm",
                            "version": "1.0", "status": "candidate"})
    lj.activate_shadow("regime-new3", activated_by="admin1", role="admin")
    assert storage.get_shadow_model()["model_id"] == "regime-new3"
    assert storage.get_model("regime-new2")["status"] == "candidate"
    # Shadow mode never changes the champion.
    assert storage.get_champion_model()["model_id"] == "regime-champ"


def test_storage_equity_snapshots_are_ordered_and_limited(db):
    for k, eq in enumerate([10000.0, 10050.0, 9975.5, 10120.0]):
        storage.save_equity_snapshot({
            "as_of": f"2024-01-0{k + 1}T00:00:00+00:00", "mode": "paper",
            "equity": eq, "balance": 10000.0, "realized_pnl": 0.0,
            "unrealized_pnl": eq - 10000.0, "open_positions": 0,
            "open_risk_amount": 0.0, "model_id": "regime-rule-v1",
            "payload": {"total_capital": 10000.0},
        })
    rows = storage.list_equity_snapshots()
    assert [r["equity"] for r in rows] == [10000.0, 10050.0, 9975.5, 10120.0]
    last_two = storage.list_equity_snapshots(limit=2)
    assert [r["equity"] for r in last_two] == [9975.5, 10120.0]
    assert last_two[0]["payload"]["total_capital"] == 10000.0
    assert storage.list_equity_snapshots(mode="testnet") == []


def test_risk_config_has_one_account_position_cap():
    import dataclasses
    cfg = StrategyRiskConfig()
    assert cfg.max_account_positions == 1
    # max_open_positions is only an alias, not a second setting.
    assert "max_open_positions" not in {f.name for f in dataclasses.fields(StrategyRiskConfig)}
    assert cfg.max_open_positions == cfg.max_account_positions == 1
    assert cfg.to_dict()["max_open_positions"] == 1
    wider = StrategyRiskConfig(max_account_positions=3)
    assert wider.max_open_positions == 3 and wider.to_dict()["max_open_positions"] == 3
    assert StrategyRiskConfig().to_dict()["max_account_risk_pct"] == 2.0
