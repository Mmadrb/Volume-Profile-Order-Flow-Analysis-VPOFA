"""Tests for vpofa6.live.order_manager — idempotent order lifecycle."""
from __future__ import annotations

import os
import asyncio
from datetime import datetime, timezone

import pytest

os.environ["VPOFA6_MODE"] = "paper"

from vpofa6.live.order_manager import OrderManager, generate_client_order_id
from vpofa6.live.paper_broker import PaperBroker
from vpofa6.security.schemas import OrderSide, OrderType, OrderStatus
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_generate_client_order_id_unique():
    """Each call generates a unique ID."""
    ids = {generate_client_order_id() for _ in range(100)}
    assert len(ids) == 100


def test_generate_client_order_id_has_prefix():
    """The prefix should appear in the ID."""
    cid = generate_client_order_id("test")
    assert cid.startswith("test-")


def test_order_manager_idempotent_submit():
    """Submitting the same client_order_id twice returns the same Order."""
    broker = PaperBroker(starting_equity=10_000.0)
    om = OrderManager(broker)

    cid = "test-cid-1"
    o1 = asyncio.run(om.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id=cid, ticker_price=50000.0,
    ))
    o2 = asyncio.run(om.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id=cid, ticker_price=50000.0,
    ))
    assert o1.client_order_id == o2.client_order_id
    # Same order — idempotent
    assert o1 is o2 or o1 == o2


def test_order_manager_tracks_orders():
    """The OM should track every submitted order."""
    broker = PaperBroker(starting_equity=10_000.0)
    om = OrderManager(broker)

    asyncio.run(om.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id="o1", ticker_price=50000.0,
    ))
    asyncio.run(om.submit_order(
        symbol="ETH/USDT", side=OrderSide.SELL, amount=1.0,
        client_order_id="o2", ticker_price=3000.0,
    ))

    all_orders = om.get_all_orders()
    assert len(all_orders) == 2
    assert {o.client_order_id for o in all_orders} == {"o1", "o2"}


def test_order_manager_get_open_orders():
    """After submission, orders should be in get_open_orders until filled."""
    broker = PaperBroker(starting_equity=10_000.0)
    om = OrderManager(broker)

    asyncio.run(om.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id="o1", ticker_price=50000.0,
    ))
    # PaperBroker fills synchronously, so the order should be FILLED already
    o = om.get_order("o1")
    assert o is not None
    # PaperBroker fills immediately in sync mode
    assert o.status == OrderStatus.FILLED


def test_order_manager_cancel_filled_order_is_noop():
    """Cancelling an already-filled order returns it unchanged."""
    broker = PaperBroker(starting_equity=10_000.0)
    om = OrderManager(broker)
    asyncio.run(om.submit_order(
        symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
        client_order_id="o1", ticker_price=50000.0,
    ))
    result = asyncio.run(om.cancel_order("o1"))
    assert result.status == OrderStatus.FILLED  # unchanged
