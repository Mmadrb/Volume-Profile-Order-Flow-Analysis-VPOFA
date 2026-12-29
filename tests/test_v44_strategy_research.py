"""v4.4 tests: strategy rules, risk limits, costs, backtest and experiments."""

import numpy as np
import pandas as pd
import pytest

import regime_engine as re_
import research_engine as rx
import storage
from strategy_engine import (
    CostModel, RiskState, StrategyRiskConfig, StrategySignal, atr_stop_signal,
    check_risk_limits, correlation_exposure, decide_trade, position_size,
    strategy_signals,
)
from synthetic import make_clean_df


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "test.db"))
    storage.init_db()
    return storage


def _regime(name="TRENDING_UP", conf=0.8):
    probs = {r: 0.05 for r in re_.REGIMES}
    probs[name] = 0.80
    return re_.result_from_probs(probs, 0.45)


def _signal(direction="LONG", entry=100.0, stop=98.5, tp=105.0):
    return StrategySignal(direction=direction, entry=entry, stop=stop, tp=tp,
                          rr=round(abs(tp - entry) / abs(entry - stop), 2),
                          level_name="VAL", level_price=entry, reason="test signal")


# ── Strategy rules, costs, sizing ────────────────────────────────────────────

def test_cost_model_round_trip_levels():
    assert CostModel.from_pct(0.30).round_trip_pct == pytest.approx(0.30)
    assert CostModel.from_pct(0.14).round_trip_pct == pytest.approx(0.14)
    assert CostModel.from_pct(0.0).round_trip == 0.0
    default = CostModel()
    assert default.round_trip_pct == pytest.approx(0.30)
    assert default.funding_flat and default.to_dict()["round_trip_pct"] == pytest.approx(0.30)


def test_position_size_is_fixed_fractional_and_capped():
    s = position_size(10000.0, 100.0, 98.5, 1.0)
    assert s["risk_amount"] == pytest.approx(100.0)
    assert s["qty"] == pytest.approx(100.0 / 1.5)
    assert s["notional"] == pytest.approx(100.0 / 1.5 * 100.0)
    # Exposure cap limits notional and risk together.
    capped = position_size(10000.0, 100.0, 99.9, 5.0, max_exposure_pct=100.0)
    assert capped["notional"] <= 10000.0 + 1e-6
    assert capped["risk_amount"] == pytest.approx(capped["qty"] * 0.1)
    # No confidence input exists: the function cannot raise size on confidence.
    import inspect
    assert "confidence" not in inspect.signature(position_size).parameters
    zero = position_size(0.0, 100.0, 99.0, 1.0)
    assert zero["qty"] == 0.0


def test_strategy_signals_follow_value_profile_levels():
    df = make_clean_df(320, timeframe="1h")
    import ml_pipeline as mp
    vp = mp.compute_vp(df, max_bars=160)
    price = float(df["close"].iloc[-1])
    atr = float(df["atr_smoothed"].iloc[-1])
    sigs = strategy_signals(price, vp, atr, StrategyRiskConfig())
    for s in sigs:
        assert s.direction in ("LONG", "SHORT")
        if s.direction == "LONG":
            assert s.stop < price < s.tp
        else:
            assert s.tp < price < s.stop
        assert 1.5 <= s.rr <= 8.0
    atr_sig = atr_stop_signal("LONG", price, atr, StrategyRiskConfig())
    assert atr_sig is not None and atr_sig.stop == pytest.approx(price - 1.5 * atr)
    assert atr_sig.tp == pytest.approx(price + 2.5 * atr)


def test_decision_combines_strategy_regime_costs_and_risk():
    state = RiskState(equity=10000.0, balance=10000.0, peak_equity=10000.0,
                      day_start_equity=10000.0)
    risk = StrategyRiskConfig()
    costs = CostModel.from_pct(0.30)
    sig = _signal()

    ok = decide_trade(sig, _regime("TRENDING_UP"), state, risk, costs)
    assert ok.action == "LONG" and ok.approved
    assert ok.stop == sig.stop and ok.take_profit == sig.tp
    assert ok.reasons and any("Regime TRENDING_UP allows LONG" in r for r in ok.reasons)

    # Regime permission only: it cannot change stop or target.
    blocked = decide_trade(sig, _regime("TRENDING_DOWN"), state, risk, costs)
    assert blocked.action == "NO_TRADE"
    assert any("does not allow LONG" in r for r in blocked.reasons)

    uncertain = decide_trade(sig, _regime("UNCERTAIN", 0.99), state, risk, costs)
    assert uncertain.action == "NO_TRADE"

    # Regime filter off (arm A baseline) approves on the same data.
    baseline = decide_trade(sig, _regime("TRENDING_DOWN"), state, risk, costs,
                            regime_enabled=False)
    assert baseline.action == "LONG"

    # Cost check: a tiny target cannot pay for the round trip.
    small = _signal(entry=100.0, stop=99.9, tp=100.05)
    rejected = decide_trade(small, _regime("TRENDING_UP"), state, risk, CostModel.from_pct(0.30))
    assert rejected.action == "NO_TRADE"
    assert any("Reward/cost" in r for r in rejected.reasons)
    # At zero cost the same signal passes the cost check.
    allowed0 = decide_trade(small, _regime("TRENDING_UP"), state, risk, CostModel.from_pct(0.0))
    assert allowed0.action == "LONG"

    # Invalid levels are rejected.
    bad = _signal(direction="LONG", entry=100.0, stop=101.0, tp=105.0)
    assert decide_trade(bad, _regime("TRENDING_UP"), state, risk, costs).action == "NO_TRADE"


def test_risk_limits_block_new_entries():
    risk = StrategyRiskConfig()
    base = RiskState(equity=10000.0, balance=10000.0, peak_equity=10000.0,
                     day_start_equity=10000.0)

    s = RiskState(**{**base.__dict__, "open_positions": 1})
    ok, reasons = check_risk_limits(s, risk)
    assert not ok and any("Max open positions" in r for r in reasons)

    s2 = RiskState(**{**base.__dict__, "equity": 9600.0})
    ok, reasons = check_risk_limits(s2, risk)
    assert not ok and any("Daily loss" in r for r in reasons)

    s3 = RiskState(**{**base.__dict__, "equity": 7500.0, "peak_equity": 10000.0})
    ok, reasons = check_risk_limits(s3, risk)
    assert not ok and any("Drawdown" in r for r in reasons)

    s4 = RiskState(**{**base.__dict__, "exposure_notional": 10000.0})
    ok, reasons = check_risk_limits(s4, risk)
    assert not ok and any("Exposure" in r for r in reasons)

    s5 = RiskState(**{**base.__dict__, "kill_switch": True})
    ok, reasons = check_risk_limits(s5, risk)
    assert not ok and any("Kill switch" in r for r in reasons)

    s6 = RiskState(**{**base.__dict__, "day": "2024-01-01", "day_start_equity": 10000.0})
    s6.equity = 9800.0
    s6.roll_day("2024-01-02")
    assert s6.day_start_equity == pytest.approx(9800.0)

    # Risk limits also block the decision engine.
    dec = decide_trade(_signal(), _regime("TRENDING_UP"), s, risk, CostModel.from_pct(0.3))
    assert dec.action == "NO_TRADE"


def test_correlation_exposure_flags_correlated_open_symbols():
    idx = pd.date_range("2024-01-01", periods=80, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(0, 0.01, 80).cumsum() + 100, index=idx)
    same = base * 2.0 + 5.0
    other = pd.Series(rng.normal(0, 0.01, 80).cumsum() + 50, index=idx)
    out = correlation_exposure({"BTCUSDT": 500.0, "ETHUSDT": 400.0},
                               {"BTCUSDT": base, "ETHUSDT": same}, limit=0.8)
    assert out["notional"] == 900.0 and out["pairs"][0]["over_limit"] is True
    out2 = correlation_exposure({"BTCUSDT": 500.0, "ETHUSDT": 400.0},
                                {"BTCUSDT": base, "ETHUSDT": other}, limit=0.8)
    assert isinstance(out2["correlated_exposure"], bool)


# ── Backtest ─────────────────────────────────────────────────────────────────

def test_backtest_costs_pnl_and_reconciliation():
    df = make_clean_df(520, timeframe="1h", seed=11)
    risk = StrategyRiskConfig()
    res = rx.run_regime_backtest(df, None, symbol="BTCUSDT", timeframe="1h",
                                 costs=CostModel.from_pct(0.30), risk=risk,
                                 regime_enabled=False, arm="baseline")
    assert res.total_trades > 0
    total = sum(t["net_pnl"] for t in res.trades)
    assert res.net_pnl == pytest.approx(total, abs=1e-4)
    assert res.reconciliation_error == pytest.approx(0.0, abs=1e-4)
    for t in res.trades:
        assert t["net_pnl"] == pytest.approx(
            t["gross_pnl"] - t["fees"] - t["funding"], abs=1e-4)
        assert t["fees"] > 0 and t["funding"] >= 0
        if t["direction"] == "LONG":
            assert t["stop"] < t["entry"]
        else:
            assert t["stop"] > t["entry"]
        assert t["exit_reason"] in ("STOP_LOSS", "TAKE_PROFIT", "TIME_EXIT",
                                    "END_OF_DATA", "LIQUIDATION")
        assert t["holding_bars"] <= risk.max_holding_bars + 1
        assert t["regime"] in re_.REGIMES or t["regime"] == "N/A"
    # Trade entries happen after their signal bar and never overlap.
    for t in res.trades:
        assert t["entry_time"] > t["signal_time"]
    for a, b in zip(res.trades, res.trades[1:]):
        assert b["entry_time"] >= a["exit_time"]
    assert res.max_drawdown_pct >= 0.0
    assert res.equity_curve and res.drawdown_curve
    assert res.expectancy_ci_low is not None and res.expectancy_ci_low <= res.expectancy_ci_high
    # Every trade uses fixed-fractional risk of 1% of entry equity at the stop.
    for t in res.trades:
        planned_risk = abs(t["entry"] - t["stop"]) * t["qty"]
        assert planned_risk <= 0.011 * 10000.0 + 1e-3


def test_zero_cost_has_no_fees_and_no_worse_net_pnl():
    df = make_clean_df(520, timeframe="1h", seed=11)
    risk = StrategyRiskConfig()
    r30 = rx.run_regime_backtest(df, None, symbol="BTCUSDT", timeframe="1h",
                                 costs=CostModel.from_pct(0.30), risk=risk, regime_enabled=False)
    r0 = rx.run_regime_backtest(df, None, symbol="BTCUSDT", timeframe="1h",
                                costs=CostModel.from_pct(0.0), risk=risk, regime_enabled=False)
    assert r0.fees_total == 0.0
    assert r0.slippage_total == 0.0
    assert r0.net_pnl >= r30.net_pnl
    assert r0.total_trades >= r30.total_trades  # cost check can only reject more trades


def test_regime_filter_only_blocks_and_never_changes_levels():
    df = make_clean_df(520, timeframe="1h", seed=11)
    preds = pd.DataFrame({
        "regime": "TRENDING_UP",
        "confidence": 0.9,
        "prob_TRENDING_UP": 0.9, "prob_TRENDING_DOWN": 0.025, "prob_RANGING": 0.025,
        "prob_HIGH_VOLATILITY": 0.025, "prob_UNCERTAIN": 0.025,
    }, index=df.index)
    risk = StrategyRiskConfig()
    base = rx.run_regime_backtest(df, None, symbol="BTCUSDT", timeframe="1h",
                                  costs=CostModel.from_pct(0.30), risk=risk,
                                  regime_enabled=False)
    filtered = rx.run_regime_backtest(df, preds, symbol="BTCUSDT", timeframe="1h",
                                      costs=CostModel.from_pct(0.30), risk=risk,
                                      regime_enabled=True)
    # Same signal rule and levels: every filtered trade is LONG and its stop/target
    # equal the strategy rule output at that signal bar (regime did not change levels).
    import ml_pipeline as mp
    assert all(t["direction"] == "LONG" for t in filtered.trades)
    assert filtered.total_trades > 0
    checked = 0
    for t in filtered.trades:
        i = int(df.index.get_loc(pd.Timestamp(t["signal_time"])))
        vp_i = mp._vp_arrays_at(df["high"].to_numpy(float), df["low"].to_numpy(float),
                                df["volume"].to_numpy(float), i, bins=80, max_bars=200)
        sigs = strategy_signals(float(df["close"].iloc[i]), vp_i,
                                float(df["atr_smoothed"].iloc[i]), risk)
        assert any(s.direction == "LONG" and s.stop == pytest.approx(t["stop"])
                   and s.tp == pytest.approx(t["take_profit"]) for s in sigs)
        checked += 1
    assert checked == filtered.total_trades

    # UNCERTAIN regime blocks everything.
    uncertain = preds.copy()
    uncertain["regime"] = "UNCERTAIN"
    blocked = rx.run_regime_backtest(df, uncertain, symbol="BTCUSDT", timeframe="1h",
                                     costs=CostModel.from_pct(0.30), risk=risk,
                                     regime_enabled=True)
    assert blocked.total_trades == 0
    assert any("UNCERTAIN" in k or "does not allow" in k for k in blocked.reject_reasons)


# ── Multi-timeframe alignment ────────────────────────────────────────────────

def test_merge_higher_timeframe_regime_uses_only_closed_bars():
    idx = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
    ltf = pd.DataFrame({"close": 100.0}, index=idx)
    htf_idx = pd.date_range("2024-01-01", periods=12, freq="4h", tz="UTC")
    htf = pd.DataFrame({"regime": ["TRENDING_UP"] * 12, "confidence": [0.8] * 12},
                       index=htf_idx)
    aligned = rx.merge_higher_timeframe_regime(ltf, htf, "4h")
    # 4h bar opened at 00:00 closes at 04:00; earlier 1h bars cannot see it.
    assert aligned.loc[idx[0], "regime"] == "UNCERTAIN"
    assert aligned.loc[idx[3], "regime"] == "UNCERTAIN"
    assert aligned.loc[idx[4], "regime"] == "TRENDING_UP"
    assert aligned.loc[idx[8], "regime"] == "TRENDING_UP"
    ltf_pred = pd.DataFrame({"regime": ["TRENDING_DOWN"] * 48, "confidence": [0.9] * 48},
                            index=idx)
    filt = rx.apply_multi_timeframe_filter(ltf_pred, aligned)
    # HTF allows only LONG -> LTF SHORT is removed.
    assert (filt["regime"] == "UNCERTAIN").all()


# ── Experiment runner ────────────────────────────────────────────────────────

def test_experiment_runs_arms_with_same_data_and_saves_record(db):
    df = make_clean_df(520, timeframe="1h", seed=11)
    res = rx.run_research_experiment(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": df}],
        arms=["baseline", "rule"], cost_pct=0.30, cost_sensitivity_pct=(0.0, 0.30),
        n_folds=2, min_train=150, min_test=40, vp_window=100, vp_bins=30,
        save=True, created_by="tester",
    )
    assert set(res["arms"]) == {"baseline", "rule"}
    for arm, a in res["arms"].items():
        for key in ("trades", "net_pnl", "net_profit_pct", "profit_factor",
                    "max_drawdown_pct", "expectancy", "sharpe_ratio", "sortino_ratio",
                    "win_rate", "exposure_pct", "turnover", "trade_log",
                    "cost_sensitivity", "by_regime"):
            assert key in a, f"{arm} missing {key}"
        assert set(a["cost_sensitivity"]) == {"0.00%", "0.30%"}
        assert "regime_quality" in res and "BTCUSDT|1h" in res["regime_quality"]
        assert "rule" in res["regime_quality"]["BTCUSDT|1h"]
        assert "accuracy" in res["regime_quality"]["BTCUSDT|1h"]["rule"]
    # Same data version recorded for all arms
    assert res["datasets"][0]["dataset_version"].startswith("BTCUSDT-1h-")
    assert "baseline" in res["comparison"] and "rule" in res["comparison"]
    rec = db.get_experiment(res["experiment_id"])
    assert rec is not None and rec["status"] == "completed"
    assert "BTCUSDT" in rec["symbols"] and "1h" in rec["timeframes"]
    weak = rx.summarize_weaknesses(res)
    recs = rx.recommend_next_experiment(res, weak)
    assert isinstance(weak, list) and isinstance(recs, list) and recs
    assert any("zero cost" in r.lower() or "holdout" in r.lower() for r in recs)


def test_holdout_keeps_the_last_part_unseen(db):
    df = make_clean_df(520, timeframe="1h", seed=11)
    res = rx.run_research_experiment(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": df}],
        arms=["baseline", "rule"], cost_pct=0.30, cost_sensitivity_pct=(0.30,),
        n_folds=2, min_train=150, min_test=40, vp_window=100, vp_bins=30,
        holdout_frac=0.2, save=False,
    )
    assert res["config"]["holdout_start"] is not None
    cutoff = pd.Timestamp(res["config"]["holdout_start"])
    # Rule model needs no fit: predictions include the holdout bars (fold -1).
    assert cutoff == df.index[int(len(df) * 0.8)]
    log = db.list_experiments(limit=5)
    assert log == []  # save=False must not write
