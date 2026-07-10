"""Tests for vpofa6.alerts — alert construction + dispatch."""
from __future__ import annotations

import os
import asyncio
from datetime import datetime, timezone

import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.alerts.notifier import (
    Alert, AlertSeverity,
    alert_signal_approved, alert_order_rejected, alert_drawdown_breaker,
    alert_kill_switch, alert_stale_data, alert_model_drift,
    alert_exchange_disconnect, alert_reconciliation_mismatch,
    dispatch_alert, AlertDispatcher,
)
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_alert_signal_approved_has_correct_severity():
    a = alert_signal_approved("BTC/USDT", "LONG", 0.7, 0.01)
    assert a.severity == AlertSeverity.INFO
    assert "BTC/USDT" in a.title
    assert "LONG" in a.title


def test_alert_order_rejected_is_warning():
    a = alert_order_rejected("BTC/USDT", "excessive spread")
    assert a.severity == AlertSeverity.WARNING


def test_alert_drawdown_breaker_is_critical():
    a = alert_drawdown_breaker("daily", -0.025, 0.02)
    assert a.severity == AlertSeverity.CRITICAL


def test_alert_kill_switch_is_critical():
    a = alert_kill_switch("manual")
    assert a.severity == AlertSeverity.CRITICAL
    assert "KILL SWITCH" in a.title.upper()


def test_alert_stale_data_is_warning():
    a = alert_stale_data("BTC/USDT", 120.0)
    assert a.severity == AlertSeverity.WARNING


def test_alert_model_drift_is_warning():
    a = alert_model_drift("BTC/USDT", 0.35, "vp_poc")
    assert a.severity == AlertSeverity.WARNING


def test_alert_exchange_disconnect_is_critical():
    a = alert_exchange_disconnect("binance", "NetworkError")
    assert a.severity == AlertSeverity.CRITICAL


def test_alert_reconciliation_mismatch_is_critical():
    a = alert_reconciliation_mismatch("BTC/USDT", 0.5, 0.4)
    assert a.severity == AlertSeverity.CRITICAL


def test_alert_format_text_includes_all_fields():
    a = Alert(event="test", title="Test Title", message="Test message body",
              severity=AlertSeverity.WARNING)
    text = a.format_text()
    assert "WARNING" in text
    assert "Test Title" in text
    assert "Test message body" in text


def test_alert_format_telegram_has_emoji():
    a = Alert(event="test", title="T", message="M", severity=AlertSeverity.CRITICAL)
    tg = a.format_telegram()
    assert "🚨" in tg  # critical emoji


def test_alert_to_dict_round_trip():
    a = alert_signal_approved("BTC/USDT", "LONG", 0.7, 0.01)
    d = a.to_dict()
    assert d["event"] == "signal_approved"
    assert d["details"]["symbol"] == "BTC/USDT"


def test_dispatcher_no_channels_logs_only():
    """When no alert channels are configured, dispatch returns empty dict."""
    d = AlertDispatcher()
    # No credentials set in test env
    assert not d.has_telegram
    assert not d.has_discord
    assert not d.has_slack
    assert not d.has_email
    result = asyncio.run(dispatch_alert(
        alert_signal_approved("BTC/USDT", "LONG", 0.7, 0.01)
    ))
    assert result == {}  # no channels → no sends
