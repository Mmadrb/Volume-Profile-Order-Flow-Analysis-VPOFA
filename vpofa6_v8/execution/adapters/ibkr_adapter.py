"""
VPOFA6 V8 — Interactive Brokers (IBKR) adapter via ``ib_insync``.

Supports TWS and IB Gateway, all asset classes (stocks, futures, options,
forex), real-time L2 order book via ``reqMktDepth`` and historical ticks
via ``reqHistoricalTicks``.

Paper trading: port 7497 (TWS) / 4002 (IB Gateway).
Live trading:  port 7496 (TWS) / 4001 (IB Gateway).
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


# Mapping tables ──────────────────────────────────────────────────────────────
_ORDER_TYPE_MAP: dict[OrderType, str] = {
    OrderType.MARKET: "MKT",
    OrderType.LIMIT: "LMT",
    OrderType.STOP: "STP",
    OrderType.STOP_LIMIT: "STP LMT",
}

_TIF_MAP: dict[TimeInForce, str] = {
    TimeInForce.DAY: "DAY",
    TimeInForce.GTC: "GTC",
    TimeInForce.IOC: "IOC",
    TimeInForce.FOK: "FOK",
    TimeInForce.GTX: "OPG",
    TimeInForce.OPG: "OPG",
}


def _to_dt(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


class IBKRAdapter(BrokerAdapter):
    """IBKR adapter wrapping ``ib_insync.IB``."""

    venue_name: str = "ibkr"
    supports_streaming: bool = True
    supports_l2: bool = True
    supports_historical_ticks: bool = True
    supports_fix: bool = False

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        client_id: int = 1,
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        self.host: str = host
        # Default ports follow IB convention if not provided.
        if port is None:
            self.port: int = 7497 if self.paper else 7496
        else:
            self.port = port
        self.client_id: int = client_id
        self._pending_trades: dict[str, Any] = {}

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            from ib_insync import IB  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "IBKRAdapter requires the 'ib_insync' package. Install: pip install ib_insync"
            ) from exc
        self._client = IB()
        try:
            self._client.connect(
                host=credentials.get("host", self.host),
                port=int(credentials.get("port", self.port)),
                clientId=int(credentials.get("client_id", self.client_id)),
                timeout=credentials.get("timeout", 10),
                readonly=credentials.get("readonly", False),
                account=credentials.get("account", ""),
            )
            self._connected = True
            self._audit("connect", paper=self.paper, port=self.port)
            return True
        except Exception as exc:
            logger.error("IBKR connect failed: %s", exc)
            self._connected = False
            return False

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception as exc:  # pragma: no cover
                logger.warning("IBKR disconnect failed: %s", exc)
        self._client = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        if self._client is None:
            return False
        try:
            return bool(self._client.isConnected())
        except Exception:
            return False

    # ── contract helpers ─────────────────────────────────────────────────
    def _make_contract(self, symbol: str, sec_type: str = "STK",
                       currency: str = "USD", exchange: str = "SMART") -> Any:
        from ib_insync import Contract  # type: ignore
        sec_type = sec_type.upper()
        if sec_type == "STK":
            return Contract(symbol=symbol, secType="STK", exchange=exchange, currency=currency)
        if sec_type == "FUT":
            return Contract(symbol=symbol, secType="FUT", exchange=exchange, currency=currency)
        if sec_type == "CASH":
            return Contract(symbol=symbol, secType="CASH", exchange="IDEALPRO", currency=currency)
        if sec_type == "OPT":
            return Contract(symbol=symbol, secType="OPT", exchange=exchange, currency=currency)
        return Contract(symbol=symbol, secType=sec_type, exchange=exchange, currency=currency)

    def _parse_symbol(self, symbol: str) -> tuple[str, str, str, str]:
        """
        Accept symbols like ``AAPL:STK:USD:SMART`` or ``EURUSD:CASH``.
        Missing parts default to STK/USD/SMART.
        """
        parts = symbol.split(":")
        sym = parts[0]
        sec_type = parts[1] if len(parts) > 1 else "STK"
        ccy = parts[2] if len(parts) > 2 else "USD"
        exch = parts[3] if len(parts) > 3 else "SMART"
        return sym, sec_type, ccy, exch

    # ── order management ─────────────────────────────────────────────────
    def _make_order(self, order: Order) -> Any:
        from ib_insync import Order as IBOrder  # type: ignore
        ib_order = IBOrder(
            clientId=self.client_id,
            orderId=0,
            action="BUY" if order.side == Side.BUY else "SELL",
            orderType=_ORDER_TYPE_MAP[order.order_type],
            totalQuantity=float(order.quantity),
            tif=_TIF_MAP[order.time_in_force],
            outsideRth=order.tags.get("outside_rth", False),
            transmit=True,
        )
        if order.limit_price is not None:
            ib_order.lmtPrice = float(order.limit_price)
        if order.stop_price is not None:
            ib_order.auxPrice = float(order.stop_price)
        if order.reduce_only:
            ib_order.reduceOnly = True
        ib_order.faGroup = order.client_order_id  # not exactly the IB field, used for audit
        return ib_order

    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        try:
            sym, sec_type, ccy, exch = self._parse_symbol(order.symbol)
            contract = self._make_contract(sym, sec_type, ccy, exch)
            ib_order = self._make_order(order)
            trade = self._client.placeOrder(contract, ib_order)
            broker_id = str(trade.order.orderId)
            self._pending_trades[broker_id] = trade
            self._audit("place_order", coid=order.client_order_id, broker_id=broker_id)
            return broker_id
        except Exception as exc:
            logger.error("place_order failed: %s", exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        try:
            trade = self._pending_trades.get(broker_order_id)
            if trade is None:
                logger.warning("cancel_order: unknown broker id %s", broker_order_id)
                return False
            self._client.cancelOrder(trade.order)
            self._audit("cancel_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("cancel_order failed: %s", exc)
            return False

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        try:
            trade = self._pending_trades.get(broker_order_id)
            if trade is None:
                return False
            order = trade.order
            if "quantity" in modifications:
                order.totalQuantity = float(modifications["quantity"])
            if "limit_price" in modifications:
                order.lmtPrice = float(modifications["limit_price"])
            if "stop_price" in modifications:
                order.auxPrice = float(modifications["stop_price"])
            self._client.placeOrder(trade.contract, order)
            self._audit("modify_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("modify_order failed: %s", exc)
            return False

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        trade = self._pending_trades.get(broker_order_id)
        if trade is None:
            return OrderStatus(
                broker_order_id=broker_order_id,
                status=OrderState.REJECTED,
                error_message="unknown broker_order_id",
                venue=self.venue_name,
            )
        status_str = trade.orderStatus.status
        state_map = {
            "PendingSubmit": OrderState.PENDING,
            "PendingCancel": OrderState.PENDING,
            "PreSubmitted": OrderState.NEW,
            "Submitted": OrderState.NEW,
            "ApiPending": OrderState.PENDING,
            "ApiCancelled": OrderState.CANCELLED,
            "Cancelled": OrderState.CANCELLED,
            "Filled": OrderState.FILLED,
            "Inactive": OrderState.REJECTED,
        }
        state = state_map.get(status_str, OrderState.PENDING)
        filled = float(trade.orderStatus.filled)
        remaining = float(trade.orderStatus.remaining)
        if filled > 0 and remaining > 0:
            state = OrderState.PARTIALLY_FILLED
        avg_px = float(trade.orderStatus.avgFillPrice) or None
        commission = float(getattr(trade, "commissionReport", {}).get("commission", 0.0)) \
            if hasattr(trade, "commissionReport") else 0.0
        return OrderStatus(
            broker_order_id=broker_order_id,
            status=state,
            filled_qty=filled,
            avg_fill_price=avg_px,
            commission=commission,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            venue=self.venue_name,
        )

    def get_positions(self) -> list[Position]:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        try:
            positions = []
            for p in self._client.positions():
                positions.append(Position(
                    symbol=p.contract.symbol,
                    qty=float(p.position),
                    avg_price=float(p.avgCost),
                    market_price=0.0,
                    unrealized_pnl=0.0,
                    realized_pnl=0.0,
                    venue=self.venue_name,
                    currency=p.contract.currency,
                ))
            return positions
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> AccountBalance:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        try:
            acct = self._client.accountSummary()
            by_tag = {a.tag: float(a.value) for a in acct}
            return AccountBalance(
                cash=by_tag.get("TotalCashValue", 0.0),
                equity=by_tag.get("NetLiquidation", 0.0),
                margin=by_tag.get("InitMarginReq", 0.0) + by_tag.get("MaintMarginReq", 0.0),
                margin_available=by_tag.get("AvailableFunds", 0.0),
                currency="USD",
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("get_account_balance failed: %s", exc)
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
            raise RuntimeError("IBKRAdapter not connected")
        from ib_insync import util  # type: ignore
        sym, sec_type, ccy, exch = self._parse_symbol(symbol)
        contract = self._make_contract(sym, sec_type, ccy, exch)
        bars = self._client.reqHistoricalData(
            contract,
            endDateTime=_to_dt(end),
            durationStr="1 D",
            barSizeSetting=timeframe,
            whatToShow="TRADES",
            useRTH=False,
            formatDate=2,
        )
        df = util.df(bars) if bars else pd.DataFrame()
        if df.empty:
            return df
        df = df.rename(columns={"date": "ts", "open_": "open"})
        return df[["ts", "open", "high", "low", "close", "volume"]]

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        from ib_insync import util  # type: ignore
        sym, sec_type, ccy, exch = self._parse_symbol(symbol)
        contract = self._make_contract(sym, sec_type, ccy, exch)
        ticks = self._client.reqHistoricalTicks(
            contract,
            startDateTime=_to_dt(start),
            endDateTime=_to_dt(end),
            numberOfTicks=1000,
            whatToShow="TRADES",
            useRth=False,
            ignoreSize=False,
        )
        df = util.df(ticks) if ticks else pd.DataFrame()
        if df.empty:
            return df
        df = df.rename(columns={"price": "price", "size": "volume"})
        return df[["time", "price", "volume"]]

    def get_order_book(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        """Snapshot from the live L2 stream.

        Note: IBKR requires an open ``reqMktDepth`` subscription; this method
        will start one if not already running and read the latest ticker.
        """
        if not self.is_connected():
            raise RuntimeError("IBKRAdapter not connected")
        sym, sec_type, ccy, exch = self._parse_symbol(symbol)
        contract = self._make_contract(sym, sec_type, ccy, exch)
        ticker = self._client.reqMktDepth(contract, numRows=depth)
        self._client.sleep(0.5)  # allow snapshot to populate
        bids = [(float(l.price), float(l.size)) for l in ticker.domBids[:depth] if l.price]
        asks = [(float(l.price), float(l.size)) for l in ticker.domAsks[:depth] if l.price]
        return OrderBookSnapshot(
            symbol=symbol,
            bids=bids,
            asks=asks,
            venue=self.venue_name,
        )


__all__ = ["IBKRAdapter"]
