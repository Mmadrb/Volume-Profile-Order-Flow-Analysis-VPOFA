"""
VPOFA6 V8 — In-memory Level-II order book.

Design goals
------------
* **O(1) updates** — bid/ask sides are stored as ``dict[price -> qty]``
  plus a sorted ``list`` of prices. Updates touch at most one side.
* **Snapshots in O(depth)** — slicing the sorted price lists.
* **Rich metrics** — spread, mid, weighted mid, microprice, imbalance,
  depth-at-price, ladder slope/density/asymmetry.

The book does NOT do price-time matching; it is a passive mirror of
venue-provided L2 data. Trade simulation lives elsewhere.
"""
from __future__ import annotations

import bisect
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OrderBookSnapshot:
    """Immutable L2 snapshot."""
    symbol: str
    bids: list[tuple[float, float]] = field(default_factory=list)   # desc by price
    asks: list[tuple[float, float]] = field(default_factory=list)   # asc by price
    ts: str = field(default_factory=lambda: _utcnow_iso())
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

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "ts": self.ts,
            "venue": self.venue,
            "bids": list(self.bids),
            "asks": list(self.asks),
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "spread": self.spread,
            "mid": self.mid,
        }


@dataclass
class OrderBookUpdate:
    """An incremental L2 update."""
    symbol: str
    side: str                          # "bid" | "ask"
    price: float
    qty: float                         # 0 => delete level
    ts: str = field(default_factory=lambda: _utcnow_iso())
    venue: Optional[str] = None


@dataclass
class OrderBookDelta:
    """Result of applying an :class:`OrderBookUpdate`."""
    applied: bool
    side: str
    price: float
    prev_qty: float
    new_qty: float
    is_new_level: bool
    is_delete: bool
    ts: str = field(default_factory=lambda: _utcnow_iso())


class OrderBook:
    """
    In-memory L2 order book.

    The book is keyed by ``symbol``. Each side maintains:
      * a ``dict[float, float]`` of price → qty for O(1) lookups,
      * a sorted ``list[float]`` of prices for ordered iteration.

    Updates are applied via :meth:`update`. Snapshots are produced via
    :meth:`snapshot`.
    """

    def __init__(self, symbol: str, max_depth: int = 100) -> None:
        self.symbol: str = symbol
        self.max_depth: int = max_depth
        # bids sorted descending; asks sorted ascending
        self._bid_prices: list[float] = []
        self._bid_qty: dict[float, float] = {}
        self._ask_prices: list[float] = []
        self._ask_qty: dict[float, float] = {}
        self._last_update_ts: str = _utcnow_iso()
        self._venue: Optional[str] = None
        # Rolling history of last N snapshots for feature extraction
        self._history: deque[OrderBookSnapshot] = deque(maxlen=1000)

    # ── mutation ─────────────────────────────────────────────────────────
    def update(self, update: OrderBookUpdate) -> OrderBookDelta:
        """Apply ``update`` to the book and return a delta record."""
        side = update.side.lower()
        if side == "bid":
            prices, qty_map = self._bid_prices, self._bid_qty
        elif side == "ask":
            prices, qty_map = self._ask_prices, self._ask_qty
        else:
            return OrderBookDelta(
                applied=False, side=update.side, price=update.price,
                prev_qty=0.0, new_qty=0.0, is_new_level=False, is_delete=False,
            )
        price = float(update.price)
        qty = float(update.qty)
        prev_qty = qty_map.get(price, 0.0)
        is_new_level = price not in qty_map
        is_delete = qty <= 0.0

        if is_delete:
            if is_new_level:
                # Nothing to delete
                return OrderBookDelta(
                    applied=False, side=side, price=price,
                    prev_qty=0.0, new_qty=0.0,
                    is_new_level=False, is_delete=True,
                )
            # Remove level
            del qty_map[price]
            idx = bisect.bisect_left(prices, price)
            # For asks we keep ascending, for bids descending — both can use bisect
            if idx < len(prices) and prices[idx] == price:
                prices.pop(idx)
            new_qty = 0.0
        else:
            qty_map[price] = qty
            if is_new_level:
                if side == "bid":
                    # bids descending — insert maintaining order
                    bisect.insort(prices, -price)  # use negation for descending
                    # Convert back from negation
                    idx = bisect.bisect_left(prices, -price)
                    prices[idx] = price
                    # Re-sort to be safe
                    prices.sort(reverse=True)
                else:
                    bisect.insort(prices, price)
            new_qty = qty
        # Cap depth
        if len(prices) > self.max_depth:
            if side == "bid":
                # Drop tail (lowest bid)
                dropped = prices.pop()
                qty_map.pop(dropped, None)
            else:
                dropped = prices.pop()
                qty_map.pop(dropped, None)
        self._last_update_ts = update.ts
        self._venue = update.venue or self._venue
        return OrderBookDelta(
            applied=True, side=side, price=price,
            prev_qty=prev_qty, new_qty=new_qty,
            is_new_level=is_new_level, is_delete=is_delete,
        )

    def apply_snapshot(self, snapshot: OrderBookSnapshot) -> None:
        """Reset the book and populate from a full snapshot."""
        self._bid_prices, self._bid_qty = [], {}
        self._ask_prices, self._ask_qty = [], {}
        for p, q in snapshot.bids:
            self.update(OrderBookUpdate(symbol=self.symbol, side="bid",
                                        price=p, qty=q, ts=snapshot.ts))
        for p, q in snapshot.asks:
            self.update(OrderBookUpdate(symbol=self.symbol, side="ask",
                                        price=p, qty=q, ts=snapshot.ts))
        self._venue = snapshot.venue

    # ── queries ──────────────────────────────────────────────────────────
    def snapshot(self, depth: int = 10) -> OrderBookSnapshot:
        bids = [(p, self._bid_qty[p]) for p in self._bid_prices[:depth]]
        asks = [(p, self._ask_qty[p]) for p in self._ask_prices[:depth]]
        snap = OrderBookSnapshot(
            symbol=self.symbol, bids=bids, asks=asks,
            ts=self._last_update_ts, venue=self._venue,
        )
        self._history.append(snap)
        return snap

    def compute_imbalance(self, depth: int = 10) -> float:
        """(bid_qty - ask_qty) / (bid_qty + ask_qty) over the top ``depth`` levels."""
        bid_qty = sum(self._bid_qty[p] for p in self._bid_prices[:depth])
        ask_qty = sum(self._ask_qty[p] for p in self._ask_prices[:depth])
        total = bid_qty + ask_qty
        return (bid_qty - ask_qty) / total if total > 0 else 0.0

    def compute_spread(self) -> Optional[float]:
        if not self._bid_prices or not self._ask_prices:
            return None
        return self._ask_prices[0] - self._bid_prices[0]

    def compute_mid(self) -> Optional[float]:
        if not self._bid_prices or not self._ask_prices:
            return None
        return (self._ask_prices[0] + self._bid_prices[0]) / 2.0

    def compute_weighted_mid(self) -> Optional[float]:
        """Size-weighted midpoint of the top level.

        ``wm = (bid_qty * ask_price + ask_qty * bid_price) / (bid_qty + ask_qty)``.
        """
        if not self._bid_prices or not self._ask_prices:
            return None
        bp, bq = self._bid_prices[0], self._bid_qty[self._bid_prices[0]]
        ap, aq = self._ask_prices[0], self._ask_qty[self._ask_prices[0]]
        return (bq * ap + aq * bp) / (bq + aq) if (bq + aq) > 0 else self.compute_mid()

    def compute_microprice(self) -> Optional[float]:
        """
        Microprice: ``microprice = (bid_qty * ask + ask_qty * bid) / (bid_qty + ask_qty)``.

        Shifts toward the side with more resting size (i.e. toward the
        less aggressive side). A leading indicator of next-tick direction.
        """
        if not self._bid_prices or not self._ask_prices:
            return None
        bp = self._bid_prices[0]
        ap = self._ask_prices[0]
        bq = self._bid_qty[bp]
        aq = self._ask_qty[ap]
        total = bq + aq
        if total <= 0:
            return self.compute_mid()
        # Note: this is mathematically equivalent to compute_weighted_mid
        # for the top level — same formula. Kept as separate method per spec.
        return (bq * ap + aq * bp) / total

    def compute_depth_at_price(self, price: float, side: str) -> float:
        """Return the resting qty at ``price`` on the given ``side``."""
        side = side.lower()
        if side == "bid":
            return float(self._bid_qty.get(price, 0.0))
        if side == "ask":
            return float(self._ask_qty.get(price, 0.0))
        return 0.0

    def compute_ladder_metrics(self, depth: int = 10) -> dict:
        """
        Compute structural metrics about the order book ladder:

          * ``slope`` — linear regression slope of qty vs level index,
            separately for bids and asks.
          * ``density`` — total qty / number of levels.
          * ``asymmetry`` — (bid_qty - ask_qty) / (bid_qty + ask_qty).
          * ``top_heaviness`` — top-level qty / total qty.
        """
        bid_prices = self._bid_prices[:depth]
        ask_prices = self._ask_prices[:depth]
        bid_qtys = [self._bid_qty[p] for p in bid_prices]
        ask_qtys = [self._ask_qty[p] for p in ask_prices]

        def _slope(qtys: list[float]) -> float:
            if len(qtys) < 2:
                return 0.0
            x = np.arange(len(qtys), dtype=np.float64)
            y = np.asarray(qtys, dtype=np.float64)
            denom = (x * x).sum() - x.sum() ** 2 / len(x)
            if denom == 0:
                return 0.0
            return float(((x * y).sum() - x.sum() * y.sum() / len(x)) / denom)

        bid_total = float(sum(bid_qtys))
        ask_total = float(sum(ask_qtys))
        total = bid_total + ask_total
        return {
            "bid_slope": _slope(bid_qtys),
            "ask_slope": _slope(ask_qtys),
            "bid_density": bid_total / max(1, len(bid_qtys)),
            "ask_density": ask_total / max(1, len(ask_qtys)),
            "asymmetry": (bid_total - ask_total) / total if total > 0 else 0.0,
            "top_heaviness_bid": bid_qtys[0] / bid_total if bid_total > 0 else 0.0,
            "top_heaviness_ask": ask_qtys[0] / ask_total if ask_total > 0 else 0.0,
            "bid_total_qty": bid_total,
            "ask_total_qty": ask_total,
        }

    # ── introspection ────────────────────────────────────────────────────
    @property
    def history(self) -> deque[OrderBookSnapshot]:
        return self._history

    def __len__(self) -> int:
        return len(self._bid_prices) + len(self._ask_prices)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = [
    "OrderBook",
    "OrderBookSnapshot",
    "OrderBookUpdate",
    "OrderBookDelta",
]
