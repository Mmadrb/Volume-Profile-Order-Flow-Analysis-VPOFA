"""Tests for vpofa6.live.paper_broker — simulated execution engine."""
from __future__ import annotations

import os
import asyncio
from datetime import datetime, timezone

import pytest

os.environ["VPOFA6_MODE"] = "paper"

from vpofa6.live.paper_broker import PaperBroker, PaperBalance, PaperPosition
from vpofa6.security.schemas import OrderSide, OrderType, OrderStatus
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_paper_broker_starts_with_default_balance():
    broker = PaperBroker(starting_equity=25_000.0)
    assert broker.balance.initial_equity == 25_000.0
    assert broker.balance.cash == 25_000.0
    assert len(broker.balance.positions) == 0


def test_submit_market_order_fills():
    """A market order should immediately transition to FILLED (sync mode)."""
    broker = PaperBroker(starting_equity=10_000.0)
    order = broker.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        order_type=OrderType.MARKET,
        ticker_price=50000.0, ticker_spread_frac=0.0002,
        atr_estimate=500.0, adv_estimate=1_000_000_000.0,
    )
    assert order.status == OrderStatus.FILLED
    assert order.exchange_order_id.startswith("paper-")
    # Position should exist
    positions = broker.fetch_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "BTC/USDT"
    assert positions[0].side == "LONG"
    assert positions[0].amount == pytest.approx(0.1, rel=1e-6)


def test_submit_limit_order_uses_provided_price():
    """A limit order uses the provided price as the reference."""
    broker = PaperBroker(starting_equity=10_000.0)
    order = broker.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        order_type=OrderType.LIMIT, price=49000.0,
        ticker_price=49000.0,
    )
    assert order.status == OrderStatus.FILLED


def test_close_position_records_realized_pnl():
    """Closing a position should record realized PnL + write to ledger."""
    broker = PaperBroker(starting_equity=10_000.0)
    # Open a LONG
    broker.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.2,
        ticker_price=50000.0,
    )
    # Close at a higher price → profit
    initial_cash = broker.balance.cash
    fill = broker.close_position("BTC/USDT", market_price=51000.0, reason="test_close")
    assert fill is not None
    assert "BTC/USDT" not in broker.balance.positions  # position closed
    # Realized PnL = (51000 - 50000) * 0.2 - fees ≈ 200
    assert broker.balance.realized_pnl > 0


def test_emergency_flatten_all():
    """Emergency flatten closes every open position."""
    broker = PaperBroker(starting_equity=10_000.0)
    broker.submit_order(symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
                         ticker_price=50000.0)
    broker.submit_order(symbol="ETH/USDT", side=OrderSide.BUY, amount=1.0,
                         ticker_price=3000.0)
    assert len(broker.fetch_positions()) == 2
    closed = broker.emergency_flatten_all(
        mark_prices={"BTC/USDT": 50000.0, "ETH/USDT": 3000.0}
    )
    assert set(closed) == {"BTC/USDT", "ETH/USDT"}
    assert len(broker.fetch_positions()) == 0


def test_idempotent_submit_same_client_order_id():
    """Submitting the same client_order_id twice returns the same order."""
    broker = PaperBroker(starting_equity=10_000.0)
    cid = "test-idempotent-1"
    o1 = broker.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id=cid, ticker_price=50000.0,
    )
    o2 = broker.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id=cid, ticker_price=50000.0,
    )
    assert o1.client_order_id == o2.client_order_id
    # Should only have one order tracked
    assert len(broker.fetch_my_trades()) == 1


def test_funding_accrual():
    """Funding accrual charges longs positive rate, shorts negative."""
    broker = PaperBroker(starting_equity=10_000.0)
    broker.submit_order(symbol="BTC/USDT", side=OrderSide.BUY, amount=0.2,
                         ticker_price=50000.0)
    cash_before = broker.balance.cash
    # Long BTC, positive funding rate → longs pay
    total = broker.accrue_funding({"BTC/USDT": 0.0005})
    assert total > 0  # longs paid
    assert broker.balance.cash < cash_before


def test_snapshot_returns_state_dict():
    """Snapshot returns a serializable state dict for the monitor."""
    broker = PaperBroker(starting_equity=10_000.0)
    broker.submit_order(symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
                         ticker_price=50000.0)
    snap = broker.snapshot(mark_prices={"BTC/USDT": 51000.0})
    assert snap["exchange"] == "binance"
    assert snap["initial_equity"] == 10_000.0
    assert snap["n_open_positions"] == 1
    assert snap["positions"][0]["symbol"] == "BTC/USDT"
    # Equity reflects the unrealized gain
    assert snap["equity"] > snap["initial_equity"]
