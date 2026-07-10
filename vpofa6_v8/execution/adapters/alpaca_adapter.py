"""
VPOFA6 V8 — Alpaca adapter (US equities + crypto).

Wraps ``alpaca-py`` for both REST and WebSocket streaming. Defaults to
the paper-trading endpoint.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import pandas as pd

from vpofa6_v8.execution.adapters.base_adapter import (
    AccountBalance,
    BrokerAdapter,
    Order,
    OrderBookSnapshot,
    OrderState,
    OrderStatus,
    OrderType,
    Position,
    Side,
    TimeInForce,
)

logger = logging.getLogger(__name__)


_ORDER_TYPE_MAP: dict[OrderType, str] = {
    OrderType.MARKET: "market",
    OrderType.LIMIT: "limit",
    OrderType.STOP: "stop",
    OrderType.STOP_LIMIT: "stop_limit",
}

_TIF_MAP: dict[TimeInForce, str] = {
    TimeInForce.DAY: "day",
    TimeInForce.GTC: "gtc",
    TimeInForce.IOC: "ioc",
    TimeInForce.FOK: "fok",
    TimeInForce.OPG: "opg",
}

_STATE_MAP: dict[str, OrderState] = {
    "new": OrderState.NEW,
    "accepted": OrderState.NEW,
    "pending_new": OrderState.PENDING,
    "pending_replace": OrderState.PENDING,
    "replaced": OrderState.REPLACED,
    "partially_filled": OrderState.PARTIALLY_FILLED,
    "filled": OrderState.FILLED,
    "done_for_day": OrderState.EXPIRED,
    "canceled": OrderState.CANCELLED,
    "cancelled": OrderState.CANCELLED,
    "expired": OrderState.EXPIRED,
    "replaced": OrderState.REPLACED,
    "pending_cancel": OrderState.PENDING,
    "stopped": OrderState.NEW,
    "rejected": OrderState.REJECTED,
    "suspended": OrderState.PENDING,
    "calculated": OrderState.PENDING,
}


def _to_iso(ts: str | datetime) -> str:
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc).isoformat()
    return str(ts)


class AlpacaAdapter(BrokerAdapter):
    """Alpaca adapter wrapping ``alpaca-py``."""

    venue_name: str = "alpaca"
    supports_streaming: bool = True
    supports_l2: bool = False                # Alpaca has L1 trades/quotes, not full L2
    supports_historical_ticks: bool = True

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        self._trading_client: Any = None
        self._historical_client: Any = None
        self._trading_client_cls: Any = None
        self._stock_historical_client_cls: Any = None

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            from alpaca.trading.client import TradingClient  # type: ignore
            from alpaca.data.historical.stock import StockHistoricalDataClient  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "AlpacaAdapter requires the 'alpaca-py' package. Install: pip install alpaca-py"
            ) from exc
        self._trading_client_cls = TradingClient
        self._stock_historical_client_cls = StockHistoricalDataClient
        api_key = credentials.get("api_key", "")
        secret_key = credentials.get("secret_key", "")
        self._trading_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=self.paper,
        )
        self._historical_client = StockHistoricalDataClient(api_key, secret_key)
        try:
            acct = self._trading_client.get_account()
            self._connected = acct is not None
            self._audit("connect", paper=self.paper, account=getattr(acct, "id", ""))
            return self._connected
        except Exception as exc:
            logger.error("Alpaca connect failed: %s", exc)
            self._connected = False
            return False

    def disconnect(self) -> None:
        self._trading_client = None
        self._historical_client = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        return self._connected and self._trading_client is not None

    # ── order management ─────────────────────────────────────────────────
    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        from alpaca.trading.requests import (  # type: ignore
            MarketOrderRequest, LimitOrderRequest, StopOrderRequest, StopLimitOrderRequest,
        )
        side = "buy" if order.side == Side.BUY else "sell"
        tif = _TIF_MAP[order.time_in_force]
        common = dict(
            symbol=order.symbol,
            qty=order.quantity,
            side=side,
            time_in_force=tif,
            client_order_id=order.client_order_id,
        )
        if order.order_type == OrderType.MARKET:
            req = MarketOrderRequest(**common)
        elif order.order_type == OrderType.LIMIT:
            req = LimitOrderRequest(limit_price=order.limit_price, **common)
        elif order.order_type == OrderType.STOP:
            req = StopOrderRequest(stop_price=order.stop_price, **common)
        else:
            req = StopLimitOrderRequest(
                stop_price=order.stop_price, limit_price=order.limit_price, **common
            )
        try:
            resp = self._trading_client.submit_order(req)
            broker_id = str(getattr(resp, "id", order.client_order_id))
            self._audit("place_order", coid=order.client_order_id, broker_id=broker_id)
            return broker_id
        except Exception as exc:
            logger.error("Alpaca place_order failed: %s", exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        try:
            self._trading_client.cancel_order_by_id(broker_order_id)
            self._audit("cancel_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("Alpaca cancel_order failed: %s", exc)
            return False

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        from alpaca.trading.requests import OrderReplaceRequest  # type: ignore
        try:
            req = OrderReplaceRequest(
                qty=modifications.get("quantity"),
                limit_price=modifications.get("limit_price"),
                stop_price=modifications.get("stop_price"),
            )
            self._trading_client.replace_order_by_id(broker_order_id, req)
            self._audit("modify_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("Alpaca modify_order failed: %s", exc)
            return False

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        try:
            info = self._trading_client.get_order_by_id(broker_order_id)
            raw_status = str(getattr(info, "status", "new"))
            state = _STATE_MAP.get(raw_status, OrderState.PENDING)
            return OrderStatus(
                broker_order_id=broker_order_id,
                client_order_id=str(getattr(info, "client_order_id", "") or ""),
                status=state,
                filled_qty=float(getattr(info, "filled_qty", 0.0) or 0.0),
                avg_fill_price=float(getattr(info, "filled_avg_price", 0.0) or 0.0) or None,
                commission=0.0,
                timestamp=str(getattr(info, "updated_at", "")) or _utcnow_iso(),
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("Alpaca get_order_status failed: %s", exc)
            return OrderStatus(
                broker_order_id=broker_order_id,
                status=OrderState.REJECTED,
                error_message=str(exc),
                venue=self.venue_name,
            )

    def get_positions(self) -> list[Position]:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        try:
            positions = []
            for p in self._trading_client.get_all_positions() or []:
                qty = float(getattr(p, "qty", 0.0) or 0.0)
                positions.append(Position(
                    symbol=str(getattr(p, "symbol", "")),
                    qty=qty,
                    avg_price=float(getattr(p, "avg_entry_price", 0.0) or 0.0),
                    market_price=float(getattr(p, "current_price", 0.0) or 0.0),
                    unrealized_pnl=float(getattr(p, "unrealized_pl", 0.0) or 0.0),
                    realized_pnl=float(getattr(p, "realized_pl", 0.0) or 0.0),
                    venue=self.venue_name,
                    currency="USD",
                ))
            return positions
        except Exception as exc:
            logger.error("Alpaca get_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> AccountBalance:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        try:
            acct = self._trading_client.get_account()
            return AccountBalance(
                cash=float(getattr(acct, "cash", 0.0) or 0.0),
                equity=float(getattr(acct, "equity", 0.0) or 0.0),
                margin=float(getattr(acct, "initial_margin", 0.0) or 0.0) +
                        float(getattr(acct, "maintenance_margin", 0.0) or 0.0),
                margin_available=float(getattr(acct, "buying_power", 0.0) or 0.0),
                currency=str(getattr(acct, "currency", "USD")),
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("Alpaca get_account_balance failed: %s", exc)
            return AccountBalance(venue=self.venue_name)

    # ── market data ──────────────────────────────────────────────────────
    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        from alpaca.data.requests import StockBarsRequest  # type: ignore
        from alpaca.data.timeframe import TimeFrame  # type: ignore
        tf_map = {"1Min": TimeFrame.Minute, "5Min": TimeFrame.Minute, "15Min": TimeFrame.Minute,
                  "1Hour": TimeFrame.Hour, "1Day": TimeFrame.Day}
        tf = tf_map.get(timeframe, TimeFrame.Minute)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=_to_iso(start),
            end=_to_iso(end),
        )
        df = self._historical_client.get_stock_bars(req).df
        if df.empty:
            return df
        df = df.reset_index()
        return df[["timestamp", "open", "high", "low", "close", "volume"]].rename(
            columns={"timestamp": "ts"}
        )

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("AlpacaAdapter not connected")
        from alpaca.data.requests import StockTradesRequest  # type: ignore
        req = StockTradesRequest(symbol_or_symbols=symbol, start=_to_iso(start), end=_to_iso(end))
        df = self._historical_client.get_stock_trades(req).df
        if df.empty:
            return df
        df = df.reset_index()
        return df[["timestamp", "price", "size", "taker_side"]].rename(
            columns={"timestamp": "ts", "size": "volume", "taker_side": "side"}
        )


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = ["AlpacaAdapter"]
