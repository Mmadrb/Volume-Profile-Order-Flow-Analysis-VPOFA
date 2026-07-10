"""
VPOFA6 V8 — MetaTrader 5 adapter.

Wraps the official ``MetaTrader5`` Python package (Windows-only at runtime)
for forex + CFD trading. Imports are lazy.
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


_ORDER_TYPE_MAP: dict[OrderType, int] = {
    OrderType.MARKET: 1,           # ORDER_TYPE_BUY / SELL dispatched on side
    OrderType.LIMIT: 2,
    OrderType.STOP: 3,
    OrderType.STOP_LIMIT: 4,
}

_STATE_MAP: dict[int, OrderState] = {
    0: OrderState.PENDING,
    1: OrderState.PENDING,
    2: OrderState.NEW,
    3: OrderState.NEW,
    4: OrderState.PARTIALLY_FILLED,
    5: OrderState.FILLED,
    6: OrderState.CANCELLED,
    7: OrderState.REJECTED,
    8: OrderState.EXPIRED,
}


def _to_dt(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


class MT5Adapter(BrokerAdapter):
    """MetaTrader 5 adapter (forex + CFDs)."""

    venue_name: str = "mt5"
    supports_streaming: bool = True
    supports_l2: bool = True
    supports_historical_ticks: bool = True

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
        terminal_path: Optional[str] = None,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        self.terminal_path = terminal_path
        self.login = login
        self.password = password
        self.server = server

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "MT5Adapter requires the 'MetaTrader5' package. Install: pip install MetaTrader5"
            ) from exc
        self._mt5 = mt5
        kwargs = {}
        if credentials.get("path") or self.terminal_path:
            kwargs["path"] = credentials.get("path", self.terminal_path)
        if credentials.get("login") or self.login:
            kwargs["login"] = int(credentials.get("login", self.login))
        if credentials.get("password") or self.password:
            kwargs["password"] = credentials.get("password", self.password)
        if credentials.get("server") or self.server:
            kwargs["server"] = credentials.get("server", self.server)
        if kwargs:
            ok = mt5.initialize(**kwargs)
        else:
            ok = mt5.initialize()
        if not ok:
            logger.error("MT5 initialize failed: %s", mt5.last_error())
            self._connected = False
            return False
        # Paper mode = use demo server; cannot switch at runtime.
        self._connected = True
        self._client = mt5
        self._audit("connect", paper=self.paper)
        return True

    def disconnect(self) -> None:
        if self._mt5 is not None:
            try:
                self._mt5.shutdown()
            except Exception as exc:  # pragma: no cover
                logger.warning("MT5 shutdown failed: %s", exc)
        self._client = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        if self._mt5 is None:
            return False
        try:
            return bool(self._mt5.terminal_info())
        except Exception:
            return False

    # ── order management ─────────────────────────────────────────────────
    def _build_request(self, order: Order) -> dict[str, Any]:
        req: dict[str, Any] = {
            "action": None,        # set by caller depending on type
            "symbol": order.symbol,
            "volume": float(order.quantity),
            "type": _ORDER_TYPE_MAP[order.order_type],
            "type_filling": 2,     # ORDER_FILLING_IOC
            "type_time": 0,        # ORDER_TIME_GTC
            "comment": order.client_order_id,
        }
        if order.side == Side.BUY:
            req["type"] = 0 if order.order_type == OrderType.MARKET else 2  # BUY / BUY_LIMIT
        else:
            req["type"] = 1 if order.order_type == OrderType.MARKET else 3  # SELL / SELL_LIMIT
        if order.limit_price is not None:
            req["price"] = float(order.limit_price)
        else:
            tick = self._mt5.symbol_info_tick(order.symbol)
            req["price"] = tick.ask if order.side == Side.BUY else tick.bid
        if order.stop_price is not None:
            req["stoplimit"] = float(order.stop_price)
        return req

    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        req = self._build_request(order)
        req["action"] = 1 if order.order_type in (OrderType.MARKET,) else 5  # TRADE_ACTION_DEAL / TRADE_ACTION_PENDING
        result = self._mt5.order_send(req)
        if result is None:
            raise RuntimeError(f"MT5 order_send returned None: {self._mt5.last_error()}")
        if result.retcode != 0 and result.retcode != 10009:  # 10009 = TRADE_RETCODE_DONE
            logger.error("MT5 order failed: %s (retcode=%s)", result.comment, result.retcode)
        broker_id = str(result.order)
        self._audit("place_order", coid=order.client_order_id, broker_id=broker_id, retcode=result.retcode)
        return broker_id

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        req = {
            "action": 3,                        # TRADE_ACTION_REMOVE
            "order": int(broker_order_id),
        }
        result = self._mt5.order_send(req)
        ok = result is not None and result.retcode in (0, 10009)
        self._audit("cancel_order", broker_id=broker_order_id, ok=ok)
        return bool(ok)

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        req: dict[str, Any] = {
            "action": 2,                        # TRADE_ACTION_MODIFY
            "order": int(broker_order_id),
        }
        if "limit_price" in modifications:
            req["price"] = float(modifications["limit_price"])
        if "stop_price" in modifications:
            req["stoplimit"] = float(modifications["stop_price"])
        if "quantity" in modifications:
            req["volume"] = float(modifications["quantity"])
        result = self._mt5.order_send(req)
        ok = result is not None and result.retcode in (0, 10009)
        self._audit("modify_order", broker_id=broker_order_id, ok=ok)
        return bool(ok)

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        info = self._mt5.order_get(int(broker_order_id))
        if info is None:
            return OrderStatus(
                broker_order_id=broker_order_id,
                status=OrderState.REJECTED,
                error_message="order not found",
                venue=self.venue_name,
            )
        state = _STATE_MAP.get(int(info.state), OrderState.PENDING)
        return OrderStatus(
            broker_order_id=broker_order_id,
            client_order_id=str(getattr(info, "comment", "") or ""),
            status=state,
            filled_qty=float(getattr(info, "volume_current", 0.0) or 0.0) -
                       float(getattr(info, "volume_current", 0.0) or 0.0) +
                       float(getattr(info, "volume_initial", 0.0) or 0.0) -
                       float(getattr(info, "volume_current", 0.0) or 0.0),
            avg_fill_price=float(getattr(info, "price_current", 0.0) or 0.0) or None,
            commission=0.0,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            venue=self.venue_name,
        )

    def get_positions(self) -> list[Position]:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        positions = []
        for p in self._mt5.positions_get() or []:
            positions.append(Position(
                symbol=str(p.symbol),
                qty=float(p.volume) * (1 if p.type == 0 else -1),
                avg_price=float(p.price_open),
                market_price=float(p.price_current),
                unrealized_pnl=float(p.profit),
                realized_pnl=float(getattr(p, "swap", 0.0)),
                venue=self.venue_name,
                currency="USD",
            ))
        return positions

    def get_account_balance(self) -> AccountBalance:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        info = self._mt5.account_info()
        if info is None:
            return AccountBalance(venue=self.venue_name)
        return AccountBalance(
            cash=float(info.balance),
            equity=float(info.equity),
            margin=float(info.margin),
            margin_available=float(info.margin_free),
            currency=info.currency,
            venue=self.venue_name,
        )

    # ── market data ──────────────────────────────────────────────────────
    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        # timeframe like "M1", "H1", "D1"
        tf_map = {"M1": 1, "M5": 5, "M15": 15, "M30": 30,
                  "H1": 60, "H4": 240, "D1": 1440, "W1": 10080, "MN1": 43200}
        tf_const = tf_map.get(timeframe.upper(), 1)
        rates = self._mt5.copy_rates_range(symbol, tf_const, _to_dt(start), _to_dt(end))
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df["ts"] = pd.to_datetime(df["time"], unit="s", utc=True)
        return df[["ts", "open", "high", "low", "close", "tick_volume"]].rename(
            columns={"tick_volume": "volume"}
        )

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        ticks = self._mt5.copy_ticks_range(symbol, _to_dt(start), _to_dt(end), 2)  # COPY_TICKS_TRADE
        if ticks is None or len(ticks) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(ticks)
        df["ts"] = pd.to_datetime(df["time_msc"], unit="ms", utc=True)
        df = df.rename(columns={"last": "volume", "flags": "raw_flags"})
        df["side"] = df["raw_flags"].apply(
            lambda f: "buy" if (f & 8) else ("sell" if (f & 16) else "unknown")
        )
        return df[["ts", "price", "volume", "side"]] if "volume" in df else df[["ts", "price"]]

    def get_order_book(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        if not self.is_connected():
            raise RuntimeError("MT5Adapter not connected")
        ob = self._mt5.market_book_get(symbol)
        if not ob:
            return OrderBookSnapshot(symbol=symbol, venue=self.venue_name)
        bids, asks = [], []
        for lvl in ob[:depth * 2]:
            row = (float(lvl.price), float(lvl.volume))
            if lvl.type == 1:    # BOOK_TYPE_SELL
                asks.append(row)
            elif lvl.type == 2:  # BOOK_TYPE_BUY
                bids.append(row)
        return OrderBookSnapshot(
            symbol=symbol,
            bids=bids[:depth],
            asks=asks[:depth],
            venue=self.venue_name,
        )


__all__ = ["MT5Adapter"]
