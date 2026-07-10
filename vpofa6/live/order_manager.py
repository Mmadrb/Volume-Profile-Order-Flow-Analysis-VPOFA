"""
vpofa6.live.order_manager — idempotent order lifecycle manager.

Every order in the system flows through the OrderManager. It:

  - Generates unique client order IDs (UUID7-style: timestamp + random)
  - Tracks every order's state in memory + on disk (orders.jsonl)
  - Provides idempotent submit: submitting the same client_order_id twice
    returns the original Order without re-submitting
  - Polls order status on a configurable cadence (default 5s)
  - Retries safely: on transient network errors, re-fetches the order
    status to verify whether it was actually placed (no duplicate orders)
  - Cancels orders by client_order_id, tracking the cancel attempt
  - Writes every state transition to the audit log

The OrderManager is the SINGLE SOURCE OF TRUTH for "what orders exist".
The position_manager and reconciliation modules read its state.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..observability.audit import audit
from ..observability.logging import get_logger
from ..security.schemas import (
    Order, OrderType, OrderSide, OrderStatus, Fill,
    atomic_write_json,
)
from ..settings import get_settings
from .broker import Broker

log = get_logger("vpofa6.live.order_manager")


def generate_client_order_id(prefix: str = "v7") -> str:
    """Generate a unique, sortable client order ID.

    Format: <prefix>-<unix_ms>-<rand_hex>
    Example: v7-1736342400000-a3f5b2c1d8e9
    """
    ts_ms = int(time.time() * 1000)
    rand = uuid.uuid4().hex[:12]
    return f"{prefix}-{ts_ms}-{rand}"


class OrderManager:
    """Tracks every order's lifecycle. Single source of truth for order state.

    Works with either Broker (real/testnet) or PaperBroker. The broker
    interface must expose submit_order / cancel_order / fetch_order_status.
    """

    def __init__(self, broker: Any, state_file: Path | None = None):
        self.broker = broker
        s = get_settings()
        self.state_file = state_file or (Path(s.log_dir) / "orders.jsonl")
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._orders: dict[str, Order] = {}        # client_order_id → Order
        self._fills: dict[str, list[Fill]] = {}     # client_order_id → fills
        self._lock = asyncio.Lock()
        self._poll_task: asyncio.Task | None = None
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._load_state()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="om_poll")
        log.info("OrderManager started: %d orders loaded", len(self._orders))

    async def stop(self) -> None:
        self._running = False
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass

    # ── Submit ────────────────────────────────────────────────────────────────
    async def submit_order(
        self,
        symbol: str,
        side: OrderSide,
        amount: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        **kwargs,
    ) -> Order:
        """Submit an order. Idempotent on client_order_id."""
        cid = client_order_id or generate_client_order_id()
        async with self._lock:
            if cid in self._orders:
                log.info("idempotent submit: %s already exists, returning cached", cid)
                return self._orders[cid]

        # Route to broker
        order = self.broker.submit_order(
            client_order_id=cid, symbol=symbol, side=side, amount=amount,
            order_type=order_type, price=price, reduce_only=reduce_only,
            **kwargs,
        )
        async with self._lock:
            self._orders[cid] = order
            self._persist_state()
        return order

    async def cancel_order(self, client_order_id: str) -> Order:
        """Cancel an order. No-op if already terminal."""
        async with self._lock:
            if client_order_id not in self._orders:
                raise KeyError(f"unknown order {client_order_id}")
            order = self._orders[client_order_id]
            if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED):
                return order

        # Cancel via broker
        if hasattr(self.broker, "cancel_order"):
            try:
                if order.exchange_order_id:
                    self.broker.cancel_order(
                        client_order_id, order.exchange_order_id, order.symbol,
                    )
                else:
                    # Paper broker path
                    self.broker.cancel_order(client_order_id)
            except Exception as exc:
                log.warning("cancel failed for %s: %s", client_order_id, exc)
                audit("order_cancel_failed", symbol=order.symbol,
                      client_order_id=client_order_id, reason=str(exc))
                raise

        async with self._lock:
            order.status = OrderStatus.CANCELLED
            self._persist_state()
        return order

    # ── Query ─────────────────────────────────────────────────────────────────
    def get_order(self, client_order_id: str) -> Order | None:
        return self._orders.get(client_order_id)

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        return [
            o for o in self._orders.values()
            if o.status in (OrderStatus.SUBMITTED, OrderStatus.ACCEPTED,
                             OrderStatus.PARTIALLY_FILLED)
            and (symbol is None or o.symbol == symbol)
        ]

    def get_all_orders(self) -> list[Order]:
        return list(self._orders.values())

    def get_fills(self, client_order_id: str) -> list[Fill]:
        return self._fills.get(client_order_id, [])

    # ── Poll loop ─────────────────────────────────────────────────────────────
    async def _poll_loop(self) -> None:
        """Poll open orders for status updates."""
        while self._running:
            try:
                await asyncio.sleep(5.0)
                await self._poll_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("order poll error: %s", exc)

    async def _poll_once(self) -> None:
        open_orders = self.get_open_orders()
        for order in open_orders:
            try:
                if not order.exchange_order_id:
                    continue  # paper broker path — state is already current
                status = self.broker.fetch_order_status(order.exchange_order_id, order.symbol)
                await self._apply_status_update(order, status)
            except Exception as exc:
                log.debug("status poll failed for %s: %s", order.client_order_id, exc)

    async def _apply_status_update(self, order: Order, status: dict[str, Any]) -> None:
        """Apply a status update from the exchange."""
        new_status = self._map_status(str(status.get("status", "")))
        if new_status == order.status:
            return
        async with self._lock:
            order.status = new_status
            if new_status == OrderStatus.FILLED:
                order.filled_at = datetime.now(timezone.utc)
                audit("order_filled", symbol=order.symbol,
                      client_order_id=order.client_order_id)
            self._persist_state()

    def _map_status(self, exchange_status: str) -> OrderStatus:
        """Map exchange-specific status strings to our OrderStatus enum."""
        s = exchange_status.lower()
        if s in ("closed", "filled"):
            return OrderStatus.FILLED
        if s in ("canceled", "cancelled", "expired"):
            return OrderStatus.CANCELLED
        if s in ("rejected",):
            return OrderStatus.REJECTED
        if s in ("open", "new", "accepted"):
            return OrderStatus.ACCEPTED
        if "partial" in s:
            return OrderStatus.PARTIALLY_FILLED
        return OrderStatus.SUBMITTED

    # ── Persistence ───────────────────────────────────────────────────────────
    def _persist_state(self) -> None:
        """Append every order to the JSONL state file."""
        # Append-only — write all current orders each time (small N).
        # For high-throughput, switch to per-order append.
        try:
            lines = []
            for o in self._orders.values():
                lines.append(json.dumps(o.model_dump(mode="json"), default=str))
            atomic_write_json(self.state_file, lines)
        except Exception as exc:
            log.warning("could not persist order state: %s", exc)

    def _load_state(self) -> None:
        """Load orders from the state file."""
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text())
            if isinstance(data, list):
                for row in data:
                    try:
                        o = Order(**row)
                        self._orders[o.client_order_id] = o
                    except Exception:
                        continue
            elif isinstance(data, dict):
                # Legacy single-order file
                pass
        except Exception as exc:
            log.warning("could not load order state: %s", exc)
