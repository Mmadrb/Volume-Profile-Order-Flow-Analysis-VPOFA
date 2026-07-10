"""
VPOFA6 V8 — OANDA v20 adapter (forex + CFDs).

Wraps ``oandapyV20`` for REST + streaming. Defaults to the practice
(fxTrade Practice) environment.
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
    OrderType.MARKET: "MARKET",
    OrderType.LIMIT: "LIMIT",
    OrderType.STOP: "STOP",
    OrderType.STOP_LIMIT: "STOP",     # OANDA has no native stop-limit
}

_STATE_MAP: dict[str, OrderState] = {
    "PENDING": OrderState.PENDING,
    "FILLED": OrderState.FILLED,
    "PARTIALLY_FILLED": OrderState.PARTIALLY_FILLED,
    "CANCELLED": OrderState.CANCELLED,
    "REJECTED": OrderState.REJECTED,
    "TRIGGERED": OrderState.NEW,
}


def _to_rfc3339(ts: str | datetime) -> str:
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(ts)


class OANDAAdapter(BrokerAdapter):
    """OANDA v20 REST adapter."""

    venue_name: str = "oanda"
    supports_streaming: bool = True
    supports_l2: bool = False             # OANDA has no native L2
    supports_historical_ticks: bool = True

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        self.account_id: str = ""
        self._client: Any = None
        self._stream_client: Any = None

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            import oandapyV20 as oanda  # type: ignore
            import oandapyV20.endpoints.accounts as accounts  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "OANDAAdapter requires the 'oandapyV20' package. Install: pip install oandapyV20"
            ) from exc
        token = credentials.get("api_token", "")
        # In OANDA, "paper" == practice environment.
        environment = "practice" if self.paper else "live"
        self._client = oanda.API(access_token=token, environment=environment)
        self.account_id = credentials.get("account_id", "")
        if not self.account_id:
            try:
                req = accounts.AccountList()
                self._client.request(req)
                accounts_data = req.response.get("accounts", [])
                if accounts_data:
                    self.account_id = accounts_data[0].get("id", "")
            except Exception as exc:
                logger.error("OANDA account list failed: %s", exc)
        self._connected = bool(self.account_id)
        self._audit("connect", paper=self.paper, account_id=self.account_id)
        return self._connected

    def disconnect(self) -> None:
        self._client = None
        self._stream_client = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    # ── order management ─────────────────────────────────────────────────
    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.orders as orders  # type: ignore
        units = order.quantity if order.side == Side.BUY else -order.quantity
        body: dict[str, Any] = {
            "order": {
                "type": _ORDER_TYPE_MAP[order.order_type],
                "instrument": order.symbol,
                "units": str(units),
                "clientExtensions": {"clientOrderId": order.client_order_id},
            }
        }
        if order.limit_price is not None:
            body["order"]["price"] = str(order.limit_price)
        if order.stop_price is not None:
            body["order"]["price"] = str(order.stop_price)
        if order.time_in_force == TimeInForce.GTC:
            body["order"]["timeInForce"] = "GTC"
        elif order.time_in_force == TimeInForce.FOK:
            body["order"]["timeInForce"] = "FOK"
        elif order.time_in_force == TimeInForce.IOC:
            body["order"]["timeInForce"] = "IOC"
        req = orders.OrderCreate(accountID=self.account_id, data=body)
        try:
            self._client.request(req)
            order_id = str(req.response.get("orderCreateTransaction", {}).get("id", ""))
            self._audit("place_order", coid=order.client_order_id, broker_id=order_id)
            return order_id
        except Exception as exc:
            logger.error("OANDA place_order failed: %s", exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.orders as orders  # type: ignore
        req = orders.OrderCancel(accountID=self.account_id, orderID=broker_order_id)
        try:
            self._client.request(req)
            self._audit("cancel_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("OANDA cancel_order failed: %s", exc)
            return False

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.orders as orders  # type: ignore
        body: dict[str, Any] = {"order": {}}
        if "limit_price" in modifications:
            body["order"]["price"] = str(modifications["limit_price"])
        if "quantity" in modifications:
            body["order"]["units"] = str(modifications["quantity"])
        req = orders.OrderReplace(accountID=self.account_id, orderID=broker_order_id, data=body)
        try:
            self._client.request(req)
            self._audit("modify_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("OANDA modify_order failed: %s", exc)
            return False

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.orders as orders  # type: ignore
        req = orders.OrderDetails(accountID=self.account_id, orderID=broker_order_id)
        try:
            self._client.request(req)
            o = req.response.get("order", {})
            state_str = str(o.get("state", "PENDING"))
            state = _STATE_MAP.get(state_str, OrderState.PENDING)
            filled = float(o.get("filledUnits", 0.0) or 0.0)
            avg_px = float(o.get("averagePrice") or 0.0) or None
            return OrderStatus(
                broker_order_id=broker_order_id,
                client_order_id=str(o.get("clientExtensions", {}).get("clientOrderId", "") or ""),
                status=state,
                filled_qty=abs(filled),
                avg_fill_price=avg_px,
                commission=0.0,
                timestamp=str(o.get("createTime", "")) or _utcnow_iso(),
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("OANDA get_order_status failed: %s", exc)
            return OrderStatus(
                broker_order_id=broker_order_id,
                status=OrderState.REJECTED,
                error_message=str(exc),
                venue=self.venue_name,
            )

    def get_positions(self) -> list[Position]:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.positions as positions  # type: ignore
        req = positions.PositionList(accountID=self.account_id)
        try:
            self._client.request(req)
            out = []
            for p in req.response.get("positions", []):
                long_u = float(p.get("long", {}).get("units", 0.0) or 0.0)
                short_u = float(p.get("short", {}).get("units", 0.0) or 0.0)
                net = long_u + short_u
                if net == 0:
                    continue
                avg = (float(p.get("long", {}).get("averagePrice", 0.0) or 0.0)
                       if long_u > 0 else
                       float(p.get("short", {}).get("averagePrice", 0.0) or 0.0))
                out.append(Position(
                    symbol=str(p.get("instrument", "")),
                    qty=net,
                    avg_price=avg,
                    market_price=float(p.get("price", 0.0) or 0.0),
                    unrealized_pnl=float(p.get("unrealizedPL", 0.0) or 0.0),
                    realized_pnl=float(p.get("pl", 0.0) or 0.0),
                    venue=self.venue_name,
                    currency=str(p.get("units", "")).split("_")[-1] if "_" in str(p.get("units", "")) else "USD",
                ))
            return out
        except Exception as exc:
            logger.error("OANDA get_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> AccountBalance:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.accounts as accounts  # type: ignore
        req = accounts.AccountSummary(accountID=self.account_id)
        try:
            self._client.request(req)
            acct = req.response.get("account", {})
            return AccountBalance(
                cash=float(acct.get("balance", 0.0) or 0.0),
                equity=float(acct.get("NAV", 0.0) or 0.0),
                margin=float(acct.get("marginUsed", 0.0) or 0.0),
                margin_available=float(acct.get("marginAvailable", 0.0) or 0.0),
                currency=str(acct.get("currency", "USD")),
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("OANDA get_account_balance failed: %s", exc)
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
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.instruments as instruments  # type: ignore
        params = {
            "from": _to_rfc3339(start),
            "to": _to_rfc3339(end),
            "granularity": timeframe,
            "price": "M",
        }
        req = instruments.InstrumentsCandles(instrument=symbol, params=params)
        try:
            self._client.request(req)
            candles = req.response.get("candles", [])
            rows = []
            for c in candles:
                m = c.get("mid", {})
                rows.append({
                    "ts": pd.Timestamp(c.get("time")),
                    "open": float(m.get("o", 0.0) or 0.0),
                    "high": float(m.get("h", 0.0) or 0.0),
                    "low": float(m.get("l", 0.0) or 0.0),
                    "close": float(m.get("c", 0.0) or 0.0),
                    "volume": int(c.get("volume", 0) or 0),
                })
            return pd.DataFrame(rows)
        except Exception as exc:
            logger.error("OANDA get_historical_bars failed: %s", exc)
            return pd.DataFrame()

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("OANDAAdapter not connected")
        import oandapyV20.endpoints.instruments as instruments  # type: ignore
        params = {"from": _to_rfc3339(start), "to": _to_rfc3339(end), "price": "BA"}
        req = instruments.InstrumentsPricing(instrument=symbol, params=params)
        try:
            self._client.request(req)
            prices = req.response.get("prices", [])
            rows = []
            for p in prices:
                closeout = p.get("closeoutBid", 0.0)
                rows.append({
                    "ts": pd.Timestamp(p.get("time")),
                    "price": float(closeout),
                    "volume": 0.0,
                    "side": "unknown",
                })
            return pd.DataFrame(rows)
        except Exception as exc:
            logger.error("OANDA get_historical_ticks failed: %s", exc)
            return pd.DataFrame()


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = ["OANDAAdapter"]
