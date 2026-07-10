"""Tests for vpofa6.live.reconciliation — internal vs exchange state matching."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.live.reconciliation import Reconciler, PositionMismatch
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_reconcile_matched_positions():
    """Internal and exchange positions match → ok=True."""
    r = Reconciler()
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 0.5}]
    result = r.reconcile(internal, exchange)
    assert result.ok
    assert "BTC/USDT" in result.matched
    assert not result.halted


def test_reconcile_size_mismatch():
    """Size differs beyond tolerance → mismatch."""
    r = Reconciler(size_tolerance_frac=0.01)
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 0.4}]  # 20% diff
    result = r.reconcile(internal, exchange)
    assert not result.ok
    assert len(result.mismatches) == 1
    assert result.mismatches[0].symbol == "BTC/USDT"
    assert result.halted


def test_reconcile_side_mismatch():
    """Side differs → mismatch."""
    r = Reconciler()
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = [{"symbol": "BTC/USDT", "side": "SHORT", "contracts": 0.5}]
    result = r.reconcile(internal, exchange)
    assert not result.ok
    assert result.mismatches[0].side_mismatch is True


def test_reconcile_internal_only_position():
    """Internal has a position the exchange doesn't → mismatch."""
    r = Reconciler()
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = []
    result = r.reconcile(internal, exchange)
    assert not result.ok
    assert "BTC/USDT" in result.internal_only


def test_reconcile_exchange_only_position():
    """Exchange has a position internal doesn't → mismatch."""
    r = Reconciler()
    internal = []
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 0.5}]
    result = r.reconcile(internal, exchange)
    assert not result.ok
    assert "BTC/USDT" in result.exchange_only


def test_reconcile_no_halt_when_configured_off():
    """halt_on_mismatch=False → result.ok=False but halted=False."""
    r = Reconciler(halt_on_mismatch=False)
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 0.4}]
    result = r.reconcile(internal, exchange)
    assert not result.ok
    assert not result.halted


def test_reconciler_halt_state_persistent():
    """Once halted, the reconciler stays halted until clear_halt()."""
    r = Reconciler()
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 0.5}]
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 0.4}]
    r.reconcile(internal, exchange)
    assert r.is_halted

    # Clear
    r.clear_halt()
    assert not r.is_halted


def test_reconcile_tolerance_within_bound():
    """Size diff within tolerance → matched."""
    r = Reconciler(size_tolerance_frac=0.05)  # 5%
    internal = [{"symbol": "BTC/USDT", "side": "LONG", "amount": 1.0}]
    exchange = [{"symbol": "BTC/USDT", "side": "LONG", "contracts": 1.02}]  # 2% diff
    result = r.reconcile(internal, exchange)
    assert result.ok
    assert "BTC/USDT" in result.matched
