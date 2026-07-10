"""Tests for vpofa6.observability — audit log + metrics + structured logging."""
from __future__ import annotations

import os
import json
from datetime import datetime, timezone

import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.observability.audit import (
    AuditLog, AUDIT_EVENTS, audit, get_audit_log,
)
from vpofa6.observability.metrics import (
    Counter, Gauge, Histogram, MetricsRegistry, get_metrics, reset_metrics,
)
from vpofa6.observability.logging import _redact_value
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    reset_metrics()
    yield
    reset_settings()
    reset_metrics()


# ─────────────────────────────────────────────────────────────────────────────
# Audit log
# ─────────────────────────────────────────────────────────────────────────────

def test_audit_log_writes_event(tmp_path, monkeypatch):
    """audit() writes a JSON line to today's audit file."""
    al = AuditLog(log_dir=tmp_path)
    entry = al.write("signal_generated", symbol="BTC/USDT", ml_score=0.7)
    assert entry.event == "signal_generated"
    assert entry.symbol == "BTC/USDT"
    assert entry.sequence == 1

    # Read back
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = tmp_path / f"audit_{today}.jsonl"
    assert path.exists()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "signal_generated"
    assert payload["symbol"] == "BTC/USDT"
    assert payload["detail"]["ml_score"] == 0.7


def test_audit_log_rejects_unknown_event(tmp_path):
    """Unknown event names should raise."""
    al = AuditLog(log_dir=tmp_path)
    with pytest.raises(ValueError, match="unknown audit event"):
        al.write("not_a_real_event")


def test_audit_log_sequence_increments(tmp_path):
    """Sequence numbers increase monotonically."""
    al = AuditLog(log_dir=tmp_path)
    e1 = al.write("signal_generated")
    e2 = al.write("signal_approved")
    e3 = al.write("order_submitted")
    assert e1.sequence < e2.sequence < e3.sequence


def test_audit_log_read_today(tmp_path):
    """read_today returns the entries written today."""
    al = AuditLog(log_dir=tmp_path)
    al.write("signal_generated", symbol="BTC/USDT")
    al.write("signal_approved", symbol="BTC/USDT")
    entries = al.read_today()
    assert len(entries) == 2
    assert entries[0]["event"] == "signal_generated"
    assert entries[1]["event"] == "signal_approved"


def test_audit_events_constant_complete():
    """AUDIT_EVENTS must include every event we expect to write."""
    required = {
        "signal_generated", "signal_approved", "risk_check_passed",
        "risk_check_failed", "order_submitted", "order_accepted",
        "order_filled", "order_rejected", "position_reconciled",
        "position_mismatch", "kill_switch_activated", "emergency_flatten",
        "drawdown_breaker_triggered", "stale_data_detected",
        "model_drift_detected", "exchange_disconnect",
    }
    assert required.issubset(AUDIT_EVENTS)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def test_counter_increments():
    c = Counter("test", "test counter")
    c.inc()
    assert c.value == 1.0
    c.inc(2.5)
    assert c.value == 3.5


def test_counter_with_labels():
    c = Counter("test", "test")
    c.inc(symbol="BTC")
    c.inc(symbol="ETH")
    c.inc(symbol="BTC")
    labeled = c.labeled_values()
    # Keys are tuple(sorted(label items))
    btc_key = tuple(sorted({"symbol": "BTC"}.items()))
    eth_key = tuple(sorted({"symbol": "ETH"}.items()))
    assert labeled[btc_key] == 2.0
    assert labeled[eth_key] == 1.0


def test_gauge_set_and_inc():
    g = Gauge("test", "test gauge")
    g.set(42.0)
    assert g.value == 42.0
    g.inc(8.0)
    assert g.value == 50.0
    g.dec(10.0)
    assert g.value == 40.0


def test_histogram_observe():
    h = Histogram("test", "test histogram")
    h.observe(0.1)
    h.observe(0.5)
    h.observe(2.0)
    s = h.summary()
    assert s["count"] == 3
    assert s["sum"] == pytest.approx(2.6)
    assert s["avg"] == pytest.approx(2.6 / 3)


def test_metrics_registry_to_prometheus_text():
    """Prometheus text format should include HELP/TYPE/metric lines."""
    m = MetricsRegistry()
    m.gauge("vpofa6_equity_usd").set(10_000.0)
    m.counter("vpofa6_orders_submitted_total").inc()
    text = m.to_prometheus_text()
    assert "# HELP vpofa6_equity_usd" in text
    assert "# TYPE vpofa6_equity_usd gauge" in text
    assert "vpofa6_equity_usd 10000.0" in text
    assert "vpofa6_orders_submitted_total 1.0" in text


def test_metrics_registry_to_dict():
    """JSON-friendly dict for the monitor."""
    m = MetricsRegistry()
    m.gauge("vpofa6_equity_usd").set(10_000.0)
    d = m.to_dict()
    assert "gauges" in d
    assert "counters" in d
    assert "histograms" in d
    assert d["gauges"]["vpofa6_equity_usd"]["value"] == 10_000.0


# ─────────────────────────────────────────────────────────────────────────────
# Logging — secret redaction
# ─────────────────────────────────────────────────────────────────────────────

def test_redact_value_redacts_secret_keys():
    """Secret keys should be replaced with <redacted>."""
    out = _redact_value({
        "api_key": "abc123",
        "symbol": "BTC/USDT",
        "nested": {"password": "secret", "ok": "fine"},
    })
    assert out["api_key"] == "<redacted>"
    assert out["symbol"] == "BTC/USDT"
    assert out["nested"]["password"] == "<redacted>"
    assert out["nested"]["ok"] == "fine"


def test_redact_value_handles_lists():
    """Redaction recurses into lists."""
    out = _redact_value([{"api_key": "a"}, {"ok": "b"}])
    assert out[0]["api_key"] == "<redacted>"
    assert out[1]["ok"] == "b"


def test_redact_value_handles_scalars():
    """Scalars pass through unchanged."""
    assert _redact_value(42) == 42
    assert _redact_value("hello") == "hello"
