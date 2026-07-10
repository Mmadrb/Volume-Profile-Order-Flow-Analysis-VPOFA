"""
VPOFA6 V8 — Broker Adapter ABC and core execution dataclasses.

This module defines the contract that every venue-specific broker adapter
(IBKR / Binance / MT5 / Alpaca / OANDA / FIX generic) must implement.

Design principles
-----------------
* **Lazy imports** — no third-party broker SDK is imported at module load time.
  The package imports cleanly even if none of `ccxt`, `ib_insync`,
  `MetaTrader5`, `alpaca-py`, `oandapyV20`, or `simplefix` is installed.
* **Paper-first safety** — every adapter defaults to paper / testnet.
  Live trading requires an explicit ``live=True`` confirmation flag (V7
  safety invariant #1).
* **Idempotency** — orders are routed via ``client_order_id`` so retries
  cannot accidentally duplicate fills.
* **Audit logging** — every state-changing call is logged at INFO level
  with structured fields.

The dataclasses here are deliberately framework-agnostic so they can be
serialised to JSON / parquet and replayed offline.
"""
from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────────────────────────────────────

class Side(str, Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    """Order type."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class TimeInForce(str, Enum):
    """Time-in-force semantics (FIX-compatible)."""
    DAY = "DAY"            # 0
    GTC = "GTC"            # 1
    IOC = "IOC"            # 3
    FOK = "FOK"            # 4
    GTX = "GTX"            # 5 (post-only)
    OPG = "OPG"            # 2


class OrderState(str, Enum):
    """Lifecycle state of an order as reported by the venue."""
    PENDING = "pending"                       # submitted, no ack yet
    NEW = "new"                               # acknowledged, resting
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"
    REPLACED = "replaced"


# ─────────────────────────────────────────────────────────────────────────────
# CORE DATACLASSES
# ─────────────────────────────────────────────────────────────────────────────

def _utcnow_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 with 'Z' suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


@dataclass
class Order:
    """
    Normalised order representation sent to any venue adapter.

    ``client_order_id`` is the idempotency key — adapters MUST deduplicate
    by it.
    """
    client_order_id: str = field(default_factory=lambda: f"v8-{uuid.uuid4().hex[:16]}")
    symbol: str = ""
    side: Side = Side.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = 0.0
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    post_only: bool = False
    # Optional routing metadata
    venue: Optional[str] = None
    account: Optional[str] = None
    tags: dict[str, Any] = field(default_factory=dict)
    created_ts: str = field(default_factory=_utcnow_iso)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["side"] = self.side.value
        d["order_type"] = self.order_type.value
        d["time_in_force"] = self.time_in_force.value
        return d


@dataclass
class OrderStatus:
    """Live status of an order as reported by the venue."""
    broker_order_id: str = ""
    client_order_id: str = ""
    status: OrderState = OrderState.PENDING
    filled_qty: float = 0.0
    avg_fill_price: Optional[float] = None
    commission: float = 0.0
    timestamp: str = field(default_factory=_utcnow_iso)
    error_message: Optional[str] = None
    venue: Optional[str] = None

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            OrderState.FILLED, OrderState.CANCELLED,
            OrderState.REJECTED, OrderState.EXPIRED,
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class Position:
    """A live position held at a venue."""
    symbol: str = ""
    qty: float = 0.0
    avg_price: float = 0.0
    market_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    venue: Optional[str] = None
    currency: str = "USD"
    ts: str = field(default_factory=_utcnow_iso)

    @property
    def is_long(self) -> bool:
        return self.qty > 0

    @property
    def is_short(self) -> bool:
        return self.qty < 0

    @property
    def is_flat(self) -> bool:
        return self.qty == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AccountBalance:
    """Account-level balance snapshot at a venue."""
    cash: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    margin_available: float = 0.0
    currency: str = "USD"
    venue: Optional[str] = None
    ts: str = field(default_factory=_utcnow_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrderBookLevel:
    """A single price level in the L2 order book."""
    price: float
    qty: float
    num_orders: int = 1


@dataclass
class OrderBookSnapshot:
    """Immutable L2 order-book snapshot."""
    symbol: str
    bids: list[tuple[float, float]] = field(default_factory=list)   # [(price, qty), ...] desc
    asks: list[tuple[float, float]] = field(default_factory=list)   # [(price, qty), ...] asc
    ts: str = field(default_factory=_utcnow_iso)
    venue: Optional[str] = None

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0][0] if self.asks else None

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0


@dataclass
class OrderBookUpdate:
    """An incremental L2 update."""
    symbol: str
    side: str                              # "bid" or "ask"
    price: float
    qty: float                             # 0 => delete level
    ts: str = field(default_factory=_utcnow_iso)
    venue: Optional[str] = None


@dataclass
class OrderBookDelta:
    """Result of applying an :class:`OrderBookUpdate` to an :class:`OrderBook`."""
    applied: bool
    side: str
    price: float
    prev_qty: float
    new_qty: float
    is_new_level: bool
    is_delete: bool
    ts: str = field(default_factory=_utcnow_iso)


# ─────────────────────────────────────────────────────────────────────────────
# BROKER ADAPTER ABC
# ─────────────────────────────────────────────────────────────────────────────

class BrokerAdapter(ABC):
    """
    Abstract base class for all venue adapters.

    Concrete subclasses MUST implement every abstract method. The default
    implementations of the L2 / streaming / historical helpers raise
    :class:`NotImplementedError` so that venues which genuinely do not
    support them (e.g. OANDA has no native L2) fail loudly rather than
    silently returning empty data.
    """

    #: Short identifier used in routing decisions and logs.
    venue_name: str = "abstract"

    #: Capability flags — override in concrete adapters.
    supports_streaming: bool = False
    supports_fix: bool = False
    supports_l2: bool = False
    supports_historical_ticks: bool = False

    def __init__(self, *, paper: bool = True, live_confirm: bool = False) -> None:
        """
        Parameters
        ----------
        paper
            If ``True`` (default) the adapter connects to the venue's
            paper-trading / testnet endpoint.
        live_confirm
            Mandatory explicit confirmation when ``paper=False``. Setting
            ``paper=False`` without ``live_confirm=True`` raises
            :class:`RuntimeError` — this enforces V7 safety invariant #1.
        """
        if not paper and not live_confirm:
            raise RuntimeError(
                f"[{self.venue_name}] Live trading requires explicit confirmation "
                f"(pass live_confirm=True). Refusing to enable live mode."
            )
        self.paper: bool = paper
        self.live: bool = not paper
        self._connected: bool = False
        self._client: Any = None
        self._ws_client: Any = None
        self._md_callbacks: dict[str, Callable[[Any], None]] = {}
        logger.info(
            "Adapter initialised",
            extra={"venue": self.venue_name, "paper": self.paper, "live": self.live},
        )

    # ── connection lifecycle ─────────────────────────────────────────────
    @abstractmethod
    def connect(self, credentials: dict) -> bool:
        """Authenticate and open the session. Returns ``True`` on success."""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Cleanly close the session and release resources."""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        """Return ``True`` iff the session is currently usable."""
        ...

    # ── order management ─────────────────────────────────────────────────
    @abstractmethod
    def place_order(self, order: Order) -> str:
        """
        Submit ``order`` to the venue. Returns the broker-assigned order ID.

        Implementations MUST be idempotent w.r.t. ``order.client_order_id``
        so retries do not double-fill.
        """
        ...

    @abstractmethod
    def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel a resting order. Returns ``True`` if the cancel was accepted."""
        ...

    @abstractmethod
    def modify_order(
        self, broker_order_id: str, modifications: dict
    ) -> bool:
        """Modify a resting order (qty / limit_price). Returns ``True`` on success."""
        ...

    @abstractmethod
    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        """Poll the venue for the current state of an order."""
        ...

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Return all open positions at this venue."""
        ...

    @abstractmethod
    def get_account_balance(self) -> AccountBalance:
        """Return the account-level balance snapshot."""
        ...

    # ── market data ──────────────────────────────────────────────────────
    def subscribe_market_data(
        self, symbol: str, callback: Callable[[Any], None]
    ) -> None:
        """Register ``callback`` to be invoked on every market-data event for ``symbol``."""
        if not self.supports_streaming:
            raise NotImplementedError(f"{self.venue_name} does not support streaming")
        self._md_callbacks[symbol] = callback

    def unsubscribe_market_data(self, symbol: str) -> None:
        """Stop receiving market-data events for ``symbol``."""
        self._md_callbacks.pop(symbol, None)

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        """Return OHLCV bars between ``start`` and ``end``."""
        raise NotImplementedError(
            f"{self.venue_name}.get_historical_bars not implemented"
        )

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        """Return tick data between ``start`` and ``end``."""
        raise NotImplementedError(
            f"{self.venue_name}.get_historical_ticks not implemented"
        )

    def get_order_book(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        """Return a Level-II snapshot of depth ``depth``."""
        raise NotImplementedError(
            f"{self.venue_name}.get_order_book not implemented"
        )

    # ── helpers ──────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} venue={self.venue_name} "
            f"paper={self.paper} connected={self._connected}>"
        )

    def _audit(self, action: str, **fields: Any) -> None:
        """Emit a structured audit log line for a state-changing call."""
        payload = {"venue": self.venue_name, "action": action, **fields}
        logger.info("AUDIT %s", payload)


__all__ = [
    "Side",
    "OrderType",
    "TimeInForce",
    "OrderState",
    "Order",
    "OrderStatus",
    "Position",
    "AccountBalance",
    "OrderBookLevel",
    "OrderBookSnapshot",
    "OrderBookUpdate",
    "OrderBookDelta",
    "BrokerAdapter",
]
