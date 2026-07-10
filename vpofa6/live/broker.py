"""
vpofa6.live.broker — thin wrapper over ExchangeClient for real / testnet orders.

The Broker is the ONLY module in the system that calls ExchangeClient.create_order
/ cancel_order. The order_manager routes all order actions through the Broker
so there's a single audited chokepoint for exchange interactions.

For paper mode, the order_manager uses PaperBroker instead of this class.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from ..observability.audit import audit
from ..observability.logging import get_logger
from ..observability.metrics import get_metrics
from ..security.schemas import Order, OrderType, OrderSide, OrderStatus, Fill
from .exchange_client import ExchangeClient, ExchangeError

log = get_logger("vpofa6.live.broker")


class Broker:
    """Real-exchange broker. Wraps ExchangeClient for typed order actions.

    NEVER instantiate directly in paper mode — use PaperBroker instead.
    The execution_engine chooses which to construct based on Settings.mode.
    """

    def __init__(self, client: ExchangeClient):
        if not client.allows_real_orders:
            raise ValueError(
                f"Broker requires allows_real_orders=True (mode testnet/live), "
                f"got mode={client.mode.value}"
            )
        self.client = client

    # ── Order actions ─────────────────────────────────────────────────────────
    def submit_order(
        self,
        client_order_id: str,
        symbol: str,
        side: OrderSide,
        amount: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        reduce_only: bool = False,
        time_in_force: str = "GTC",
    ) -> Order:
        """Submit an order. The client_order_id is sent to the exchange as the
        idempotency key (where supported) so retries never duplicate.
        """
        params: dict[str, Any] = {
            "reduceOnly": reduce_only,
            "clientOrderId": client_order_id,
            "timeInForce": time_in_force if order_type == OrderType.LIMIT else "GTC",
        }
        try:
            raw = self.client.create_order(
                symbol=symbol,
                type_=order_type.value,
                side=side.value,
                amount=amount,
                price=price,
                params=params,
            )
        except ExchangeError as exc:
            order = Order(
                client_order_id=client_order_id,
                symbol=symbol, type=order_type, side=side,
                amount=amount, price=price, reduce_only=reduce_only,
                status=OrderStatus.REJECTED,
                rejected_reason=str(exc),
                exchange=self.client.name,
            )
            audit("order_rejected", symbol=symbol, client_order_id=client_order_id,
                  reason=str(exc))
            get_metrics().counter("vpofa6_orders_rejected_total").inc()
            return order

        order = Order(
            client_order_id=client_order_id,
            exchange_order_id=str(raw.get("id", "")),
            symbol=symbol, type=order_type, side=side,
            amount=amount, price=price, reduce_only=reduce_only,
            status=OrderStatus.ACCEPTED if raw.get("status") != "closed" else OrderStatus.FILLED,
            accepted_at=datetime.now(timezone.utc),
            exchange=self.client.name,
        )
        audit("order_accepted", symbol=symbol, client_order_id=client_order_id,
              exchange_order_id=order.exchange_order_id)
        get_metrics().counter("vpofa6_orders_submitted_total").inc()
        return order

    def cancel_order(self, client_order_id: str, exchange_order_id: str,
                     symbol: str) -> Order:
        """Cancel an order. Returns a synthetic Order with status=cancelled."""
        try:
            self.client.cancel_order(exchange_order_id, symbol)
            audit("order_cancelled", symbol=symbol, client_order_id=client_order_id)
            return Order(
                client_order_id=client_order_id,
                exchange_order_id=exchange_order_id,
                symbol=symbol, type=OrderType.MARKET, side=OrderSide.BUY,
                amount=0, status=OrderStatus.CANCELLED,
                exchange=self.client.name,
            )
        except ExchangeError as exc:
            log.warning("cancel failed for %s: %s", client_order_id, exc)
            raise

    def fetch_order_status(self, exchange_order_id: str, symbol: str) -> dict[str, Any]:
        """Poll order status from the exchange."""
        return self.client.fetch_order(exchange_order_id, symbol)

    def fetch_positions(self, symbols: list[str] | None = None) -> list[dict]:
        return self.client.fetch_positions(symbols)

    def fetch_balance(self) -> dict[str, Any]:
        return self.client.fetch_balance()

    def close_position(self, symbol: str, side: str | None = None) -> dict:
        """Reduce-only market close. Returns the exchange response."""
        return self.client.close_position(symbol, side)
