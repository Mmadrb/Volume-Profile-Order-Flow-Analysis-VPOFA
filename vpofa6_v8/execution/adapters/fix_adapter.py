"""
VPOFA6 V8 — Generic FIX 4.4 adapter.

This adapter exposes the FIX protocol through the same
:class:`BrokerAdapter` interface as the broker-specific adapters, but
delegates session management to :class:`vpofa6_v8.execution.fix.fix_session.FIXSession`
and message construction / parsing to :mod:`simplefix`.

Configuration is read from a YAML file (default ``deploy/fix/fix_settings.yaml``).
Per-venue overrides are supported via the ``venue_config`` section.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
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


# FIX tag constants (FIX 4.4 subset we care about)
TAG_BEGIN_STRING = 8
TAG_BODY_LENGTH = 9
TAG_MSG_TYPE = 35
TAG_SENDER_COMP_ID = 49
TAG_TARGET_COMP_ID = 56
TAG_MSG_SEQ_NUM = 34
TAG_SENDER_SUB_ID = 50
TAG_TARGET_SUB_ID = 57
TAG_POSS_DUP_FLAG = 43

TAG_CLORD_ID = 11
TAG_ORIG_CLORD_ID = 41
TAG_SYMBOL = 55
TAG_SIDE = 54
TAG_ORDER_QTY = 38
TAG_ORD_TYPE = 40
TAG_PRICE = 44
TAG_STOP_PX = 99
TAG_TIME_IN_FORCE = 59
TAG_TRANSACT_TIME = 60
TAG_ORDER_ID = 37
TAG_EXEC_ID = 17
TAG_EXEC_TYPE = 150
TAG_ORD_STATUS = 39
TAG_LEAVES_QTY = 151
TAG_CUM_QTY = 14
TAG_AVG_PX = 6
TAG_TEXT = 58

# MsgType values
MSG_LOGON = "A"
MSG_LOGOUT = "5"
MSG_HEARTBEAT = "0"
MSG_TEST_REQUEST = "1"
MSG_RESEND_REQUEST = "2"
MSG_REJECT = "3"
MSG_SEQUENCE_RESET = "4"
MSG_NEW_ORDER_SINGLE = "D"
MSG_ORDER_CANCEL_REQUEST = "F"
MSG_ORDER_CANCEL_REPLACE_REQUEST = "G"
MSG_ORDER_STATUS_REQUEST = "H"
MSG_EXECUTION_REPORT = "8"
MSG_ORDER_CANCEL_REJECT = "9"
MSG_MARKET_DATA_REQUEST = "V"
MSG_MARKET_DATA_SNAPSHOT = "W"

ORD_TYPE_MAP: dict[OrderType, str] = {
    OrderType.MARKET: "1",
    OrderType.LIMIT: "2",
    OrderType.STOP: "3",
    OrderType.STOP_LIMIT: "4",
}

TIF_MAP: dict[TimeInForce, str] = {
    TimeInForce.DAY: "0",
    TimeInForce.GTC: "1",
    TimeInForce.OPG: "2",
    TimeInForce.IOC: "3",
    TimeInForce.FOK: "4",
    TimeInForce.GTX: "5",
}

ORD_STATUS_MAP: dict[str, OrderState] = {
    "0": OrderState.PENDING,    # New
    "1": OrderState.PARTIALLY_FILLED,
    "2": OrderState.FILLED,
    "3": OrderState.REJECTED,
    "4": OrderState.CANCELLED,
    "5": OrderState.REPLACED,
    "6": OrderState.PENDING,
    "8": OrderState.REJECTED,
    "C": OrderState.EXPIRED,
}


class FIXAdapter(BrokerAdapter):
    """
    Generic FIX 4.4 adapter. Subclassed per venue by providing a YAML
    config block describing the session.

    Default venue_name is ``fix_generic``.
    """

    venue_name: str = "fix_generic"
    supports_streaming: bool = False    # streaming handled at session level
    supports_fix: bool = True
    supports_l2: bool = True
    supports_historical_ticks: bool = False

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
        config_path: Optional[str] = None,
        venue_override: Optional[str] = None,
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        if venue_override:
            self.venue_name = venue_override
        self.config_path = Path(config_path) if config_path else None
        self._session: Any = None
        self._config: dict[str, Any] = {}
        self._clordid_seq: int = 0
        self._orders: dict[str, OrderStatus] = {}        # client_order_id -> status
        self._broker_to_client: dict[str, str] = {}      # broker_order_id -> client_order_id
        self._positions: list[Position] = []
        self._balance = AccountBalance(venue=self.venue_name)
        self._last_md: dict[str, OrderBookSnapshot] = {}

    def _load_config(self) -> None:
        """Read YAML config for this venue, falling back to defaults."""
        self._config = {
            "sender_comp_id": "VPOFA6",
            "target_comp_id": "VENUE",
            "host": "127.0.0.1",
            "port": 9441 if self.paper else 9440,
            "heartbeat_interval": 30,
            "reset_seq_nums": True,
            "begin_string": "FIX.4.4",
        }
        if self.config_path is None or not self.config_path.exists():
            return
        try:
            import yaml
            with self.config_path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            venue_block = data.get(self.venue_name) or data.get("default") or {}
            self._config.update({k: v for k, v in venue_block.items() if v is not None})
        except Exception as exc:
            logger.warning("FIX config load failed (%s); using defaults: %s", self.config_path, exc)

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            import simplefix  # type: ignore   # noqa: F401
        except ImportError:
            if not self.paper:
                raise ImportError(
                    "FIXAdapter requires the 'simplefix' package for live FIX. "
                    "Install: pip install simplefix"
                )
            # Paper mode: the FIXSession has its own stub fallback.
        self._load_config()
        # Lazy-import session to avoid circular dep
        from vpofa6_v8.execution.fix.fix_session import FIXSession
        self._session = FIXSession(
            sender_comp_id=self._config["sender_comp_id"],
            target_comp_id=self._config["target_comp_id"],
            host=credentials.get("host", self._config["host"]),
            port=int(credentials.get("port", self._config["port"])),
            heartbeat_interval=int(self._config["heartbeat_interval"]),
            reset_seq_nums=bool(self._config["reset_seq_nums"]),
            begin_string=self._config["begin_string"],
            paper=self.paper,
        )
        try:
            ok = self._session.logon(
                username=credentials.get("username"),
                password=credentials.get("password"),
            )
            self._connected = ok
            self._audit("connect", paper=self.paper, ok=ok)
            return ok
        except Exception as exc:
            logger.error("FIX logon failed: %s", exc)
            self._connected = False
            return False

    def disconnect(self) -> None:
        if self._session is not None:
            try:
                self._session.logout()
            except Exception as exc:  # pragma: no cover
                logger.warning("FIX logout failed: %s", exc)
        self._session = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        if self._session is None:
            return False
        return bool(getattr(self._session, "is_logged_on", False))

    # ── message builders ─────────────────────────────────────────────────
    def _next_clordid(self) -> str:
        self._clordid_seq += 1
        return f"V8-{self._clordid_seq:010d}"

    def _build_new_order(self, order: Order) -> Any:
        msg = self._session.build_message(MSG_NEW_ORDER_SINGLE)
        msg.append_pair(TAG_CLORD_ID, order.client_order_id)
        msg.append_pair(TAG_SYMBOL, order.symbol)
        msg.append_pair(TAG_SIDE, "1" if order.side == Side.BUY else "2")
        msg.append_pair(TAG_ORDER_QTY, str(order.quantity))
        msg.append_pair(TAG_ORD_TYPE, ORD_TYPE_MAP[order.order_type])
        msg.append_pair(TAG_TIME_IN_FORCE, TIF_MAP[order.time_in_force])
        msg.append_pair(TAG_TRANSACT_TIME, datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S"))
        if order.limit_price is not None:
            msg.append_pair(TAG_PRICE, str(order.limit_price))
        if order.stop_price is not None:
            msg.append_pair(TAG_STOP_PX, str(order.stop_price))
        return msg

    # ── order management ─────────────────────────────────────────────────
    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("FIXAdapter not connected")
        if not order.client_order_id:
            order.client_order_id = self._next_clordid()
        msg = self._build_new_order(order)
        self._session.send(msg)
        # Seed a pending status until ExecutionReport(8) arrives.
        status = OrderStatus(
            broker_order_id=order.client_order_id,
            client_order_id=order.client_order_id,
            status=OrderState.PENDING,
            venue=self.venue_name,
        )
        self._orders[order.client_order_id] = status
        self._audit("place_order", coid=order.client_order_id)
        return order.client_order_id

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("FIXAdapter not connected")
        orig_coid = self._broker_to_client.get(broker_order_id, broker_order_id)
        new_coid = self._next_clordid()
        msg = self._session.build_message(MSG_ORDER_CANCEL_REQUEST)
        msg.append_pair(TAG_ORIG_CLORD_ID, orig_coid)
        msg.append_pair(TAG_CLORD_ID, new_coid)
        msg.append_pair(TAG_SYMBOL, "")
        msg.append_pair(TAG_SIDE, "1")
        msg.append_pair(TAG_TRANSACT_TIME, datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S"))
        self._session.send(msg)
        self._audit("cancel_order", broker_id=broker_order_id, orig_coid=orig_coid, new_coid=new_coid)
        return True

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("FIXAdapter not connected")
        orig_coid = self._broker_to_client.get(broker_order_id, broker_order_id)
        new_coid = self._next_clordid()
        msg = self._session.build_message(MSG_ORDER_CANCEL_REPLACE_REQUEST)
        msg.append_pair(TAG_ORIG_CLORD_ID, orig_coid)
        msg.append_pair(TAG_CLORD_ID, new_coid)
        if "symbol" in modifications:
            msg.append_pair(TAG_SYMBOL, modifications["symbol"])
        if "side" in modifications:
            msg.append_pair(TAG_SIDE, "1" if modifications["side"] == "buy" else "2")
        if "quantity" in modifications:
            msg.append_pair(TAG_ORDER_QTY, str(modifications["quantity"]))
        if "limit_price" in modifications:
            msg.append_pair(TAG_PRICE, str(modifications["limit_price"]))
        msg.append_pair(TAG_TRANSACT_TIME, datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S"))
        self._session.send(msg)
        self._audit("modify_order", broker_id=broker_order_id, orig_coid=orig_coid, new_coid=new_coid)
        return True

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("FIXAdapter not connected")
        # First check our local cache populated by ExecutionReport(8)
        coid = self._broker_to_client.get(broker_order_id, broker_order_id)
        cached = self._orders.get(coid)
        if cached is not None and cached.status != OrderState.PENDING:
            return cached
        # Otherwise send an OrderStatusRequest(H) and synchronously wait for the
        # reply. In production this would be async — here we just send it.
        msg = self._session.build_message(MSG_ORDER_STATUS_REQUEST)
        msg.append_pair(TAG_ORIG_CLORD_ID, coid)
        msg.append_pair(TAG_SYMBOL, "")
        msg.append_pair(TAG_SIDE, "1")
        self._session.send(msg)
        self._audit("order_status_request", broker_id=broker_order_id, coid=coid)
        return cached or OrderStatus(
            broker_order_id=broker_order_id,
            status=OrderState.PENDING,
            venue=self.venue_name,
        )

    def get_positions(self) -> list[Position]:
        return list(self._positions)

    def get_account_balance(self) -> AccountBalance:
        return self._balance

    # ── market data ──────────────────────────────────────────────────────
    def get_order_book(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        if not self.is_connected():
            raise RuntimeError("FIXAdapter not connected")
        # Send MarketDataRequest(V) — full snapshot
        msg = self._session.build_message(MSG_MARKET_DATA_REQUEST)
        msg.append_pair(262, f"MD-{symbol}-{self._next_clordid()}")  # MDReqID
        msg.append_pair(263, "1")                                    # SubscriptionRequestType=Snapshot
        msg.append_pair(264, str(depth))                             # MarketDepth
        msg.append_pair(267, "2")                                    # NoMDEntryTypes
        msg.append_pair(269, "0")                                    # MDEntryType=Bid
        msg.append_pair(269, "1")                                    # MDEntryType=Ask
        msg.append_pair(146, "1")                                    # NoRelatedSym
        msg.append_pair(TAG_SYMBOL, symbol)
        self._session.send(msg)
        # Return last cached snapshot if any
        return self._last_md.get(symbol, OrderBookSnapshot(symbol=symbol, venue=self.venue_name))

    # ── inbound message handler (called by FIXSession) ───────────────────
    @staticmethod
    def _decode(val: Any) -> str:
        """Decode a FIX field value to a plain ``str``.

        ``simplefix`` returns ``bytes``; the paper-mode stub also returns
        ``bytes``. This helper normalises both.
        """
        if val is None:
            return ""
        if isinstance(val, (bytes, bytearray)):
            return val.decode("ascii", errors="replace")
        return str(val)

    def on_execution_report(self, msg: Any) -> None:
        """Hook called by FIXSession when an ExecutionReport(8) arrives."""
        try:
            clordid = self._decode(msg.get(TAG_CLORD_ID))
            order_id = self._decode(msg.get(TAG_ORDER_ID)) or clordid
            status_str = self._decode(msg.get(TAG_ORD_STATUS)) or "0"
            exec_type = self._decode(msg.get(TAG_EXEC_TYPE)) or "0"
            cum_qty_raw = msg.get(TAG_CUM_QTY, None)
            cum_qty = float(self._decode(cum_qty_raw) or 0.0)
            avg_px_raw = msg.get(TAG_AVG_PX, None)
            avg_px_decoded = self._decode(avg_px_raw)
            avg_px = float(avg_px_decoded) if avg_px_decoded not in ("", None) else None
            text = self._decode(msg.get(TAG_TEXT, ""))
            state = ORD_STATUS_MAP.get(str(status_str), OrderState.PENDING)
            if str(exec_type) == "8":   # Rejected
                state = OrderState.REJECTED
            elif str(exec_type) == "4": # Cancelled
                state = OrderState.CANCELLED
            status = OrderStatus(
                broker_order_id=str(order_id),
                client_order_id=str(clordid),
                status=state,
                filled_qty=cum_qty,
                avg_fill_price=avg_px,
                commission=0.0,
                timestamp=datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
                error_message=str(text) or None,
                venue=self.venue_name,
            )
            self._orders[str(clordid)] = status
            self._broker_to_client[str(order_id)] = str(clordid)
            self._audit("exec_report", coid=str(clordid), state=state.value)
        except Exception as exc:
            logger.error("on_execution_report failed: %s", exc)


__all__ = ["FIXAdapter"]
