"""v4.4 tests: research agent workflow, approval gates and exchange gateway."""

import numpy as np
import pandas as pd
import pytest

import data_layer as dl
import exchange_gateway as gw
import research_agent as ra
import storage
from synthetic import make_clean_df


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "test.db"))
    storage.init_db()
    return storage


AGENT_CFG = {
    "template": "regime_filter_comparison",
    "arms": ["baseline", "rule"],
    "cost_pct": 0.30,
    "cost_sensitivity_pct": [0.0, 0.30],
    "n_folds": 2,
    "min_train": 150,
    "min_test": 40,
    "vp_window": 100,
    "vp_bins": 30,
}


def test_agent_runs_full_workflow_and_keeps_history(db):
    df = make_clean_df(600, timeframe="1h", seed=5)
    run = ra.run_agent_workflow(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": df}], config=AGENT_CFG,
        created_by="tester",
    )
    assert run.status == "completed", run.error
    assert len(run.steps) == 13
    assert all(s.status == "done" for s in run.steps), [(s.name, s.status, s.detail) for s in run.steps]
    assert run.result is not None
    assert run.report.startswith("# VPOFA research report")
    assert "## Web" not in run.report and "## Arm results" in run.report
    assert run.findings and run.recommendations
    result = run.result
    assert result["weaknesses"] and result["recommendations"]
    assert "history_comparison" in result

    rec = db.get_experiment(run.experiment_id)
    assert rec is not None
    assert rec["status"] == "completed"
    assert rec["created_by"] == "tester"
    assert rec["dataset_version"]
    assert rec["label_method"] and rec["model_type"] == "baseline,rule"
    import json
    saved = json.loads(rec["results_json"])
    assert "report" in saved and "arms" in saved
    # All workflow assumptions are recorded with the experiment.
    assert saved["config"]["cost_pct"] == 0.30
    assert saved["config"]["n_folds"] == 2

    # Second run compares against the first experiment record.
    run2 = ra.run_agent_workflow(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": df}], config=AGENT_CFG,
        created_by="tester",
    )
    assert run2.status == "completed", run2.error
    hist = run2.result.get("history_comparison") or []
    assert any(h["experiment_id"] == run.experiment_id for h in hist)
    assert len(db.list_experiments(limit=10)) == 2

    audit_actions = {a["action"] for a in db.list_audit(limit=50)}
    assert "agent_start" in audit_actions and "agent_complete" in audit_actions


def test_agent_stops_on_bad_data_and_unapproved_template(db):
    bad = make_clean_df(300, timeframe="1h", prepare=False)
    bad.index = bad.index.tz_localize(None)  # no timezone -> invalid
    run = ra.run_agent_workflow(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": bad}], config=AGENT_CFG,
    )
    assert run.status == "failed"
    assert "Data quality failed" in run.error
    assert run.steps[1].status == "failed"
    assert db.list_experiments() == []

    good = make_clean_df(300, timeframe="1h")
    run2 = ra.run_agent_workflow(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": good}],
        config={**AGENT_CFG, "template": "not_approved"},
    )
    assert run2.status == "failed"
    assert "not approved" in run2.error

    # An arm outside the template's approved list is refused.
    run3 = ra.run_agent_workflow(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": good}],
        config={**AGENT_CFG, "template": "timeframe_scan", "arms": ["baseline", "hmm"]},
    )
    assert run3.status == "failed"
    assert "not approved" in run3.error


def test_agent_never_bypasses_approval_or_risk_limits(db):
    agent = ra.ResearchAgent(created_by="tester")
    assert not agent.requires_approval("run_backtest")
    for action in ra.SENSITIVE_ACTIONS:
        assert agent.requires_approval(action)
    with pytest.raises(PermissionError) as exc:
        agent.perform_sensitive("enable_live_trading", "test request")
    assert "human approval" in str(exc.value)
    pending = db.list_approvals(status="pending")
    assert len(pending) == 1 and pending[0]["action"] == "enable_live_trading"
    db.decide_approval(pending[0]["id"], False, "owner", role="owner")
    assert db.list_approvals(status="rejected")[0]["id"] == pending[0]["id"]
    with pytest.raises(ValueError):
        agent.perform_sensitive("not_a_sensitive_action")
    with pytest.raises(ValueError):
        agent.request_human_approval("not_a_sensitive_action", "x")
    aid = agent.request_human_approval("deploy_production_model", "model exp-1")
    assert aid > 0 and len(db.list_approvals(status="pending")) == 1


# ── Exchange gateway ─────────────────────────────────────────────────────────

class _FakeExchange:
    def __init__(self, raw):
        self.raw = raw
        self.markets = {"BTC/USDT:USDT": {"id": "BTCUSDT", "precision": {"amount": 0.001}}}

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        return self.raw[-int(limit):]

    def load_markets(self):
        return self.markets

    def fetch_balance(self):
        return {"total": {"USDT": 1000.0}}


def test_gateway_live_is_blocked_and_read_only_has_no_orders(monkeypatch):
    with pytest.raises(gw.LiveTradingDisabled):
        gw.ExchangeGateway(stage="live")
    g = gw.ExchangeGateway(stage="read_only")
    assert g.stage == "read_only"
    with pytest.raises(gw.LiveTradingDisabled):
        g.place_order("BTC/USDT", "buy", 0.01)
    with pytest.raises(PermissionError, match="VPOFA_API_KEY"):
        gw.ExchangeGateway(stage="read_only", api_key="", api_secret="").fetch_account()
    # Keys are read from the environment only.
    monkeypatch.setenv("VPOFA_API_KEY", "k")
    monkeypatch.setenv("VPOFA_API_SECRET", "s")
    g2 = gw.ExchangeGateway(stage="read_only")
    assert g2.has_keys and g2.api_key == "k"
    assert gw.LIVE_TRADING_ENABLED is False


def test_gateway_fetch_ohlcv_and_incomplete_candle_drop(monkeypatch):
    df = make_clean_df(40, timeframe="1h", prepare=False)
    raw = [
        [int(ts.timestamp() * 1000), float(r.open), float(r.high), float(r.low),
         float(r.close), float(r.volume)]
        for ts, r in df.iterrows()
    ]
    fake = _FakeExchange(raw)
    monkeypatch.setattr(gw.ExchangeGateway, "build_exchange", lambda self: fake)
    g = gw.ExchangeGateway(stage="read_only")
    out = g.fetch_ohlcv("BTC/USDT:USDT", "1h", limit=40)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "UTC" and len(out) == 40
    specs = g.instrument_specs("BTC/USDT:USDT")
    assert specs["id"] == "BTCUSDT"

    # Open last candle: the raw report flags it and the prepared frame drops it.
    now = df.index[-1] + pd.Timedelta(minutes=30)
    prepared, rep = gw.fetch_validated_ohlcv(
        "BTC/USDT:USDT", "1h", limit=40, gateway=g, now=now)
    assert rep.ok and rep.checks["incomplete_last_bar"] is True
    assert len(prepared) == 39
    assert len(raw) == 40  # raw data is not changed
    assert prepared.attrs["order_flow_source"] in (
        dl.PROVENANCE_OHLCV_PROXY, dl.PROVENANCE_TRADE_DERIVED)

    # Closed last candle: nothing is dropped.
    prepared2, rep2 = gw.fetch_validated_ohlcv(
        "BTC/USDT:USDT", "1h", limit=40, gateway=g,
        now=df.index[-1] + pd.Timedelta(hours=2))
    assert len(prepared2) == 40 and rep2.checks["incomplete_last_bar"] is False
