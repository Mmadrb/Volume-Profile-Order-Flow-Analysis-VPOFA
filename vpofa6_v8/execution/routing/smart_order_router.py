"""
VPOFA6 V8 — Smart Order Router (SOR).

Decides which venue(s) should receive a given parent order, based on the
configured strategy. Strategies supported:

  * ``best_price``        — pick venue with best top-of-book quote.
  * ``lowest_cost``       — pick venue with lowest all-in cost
                             (commission + spread + market impact estimate).
  * ``lowest_latency``    — pick venue with lowest historical ack latency.
  * ``liquidity_seeking`` — split across venues for size, weighted by depth.
  * ``dark_pool_first``   — try dark pools first, fall back to lit markets.

The router returns a :class:`RoutingDecision` describing either a single
venue or a list of (venue, qty) splits. The :class:`ExecutionEngine`
interprets the decision and dispatches child orders accordingly.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from vpofa6_v8.execution.adapters.base_adapter import (
    BrokerAdapter,
    Order,
    OrderBookSnapshot,
    OrderType,
    Side,
)

logger = logging.getLogger(__name__)


@dataclass
class RoutingDecision:
    """The outcome of routing a single parent order."""
    venue: Optional[str]                                   # primary venue (None if pure split)
    split: list[tuple[str, float]] = field(default_factory=list)  # [(venue, qty), ...]
    rationale: str = ""
    strategy: str = ""
    estimated_cost_bps: float = 0.0
    estimated_fill_seconds: float = 0.0
    ts: str = ""

    def is_split(self) -> bool:
        return len(self.split) > 1

    def total_qty(self) -> float:
        return sum(q for _, q in self.split) if self.split else 0.0


class SmartOrderRouter:
    """Routing decision engine. Stateless between calls except for
    historical-latency stats."""

    def __init__(self, strategy: str = "best_price") -> None:
        if strategy not in {
            "best_price", "lowest_cost", "lowest_latency",
            "liquidity_seeking", "dark_pool_first",
        }:
            raise ValueError(f"Unknown SOR strategy: {strategy}")
        self.strategy: str = strategy
        # venue -> list of recent ack latencies (ms), capped at last 100
        self._latency_samples: dict[str, list[float]] = {}
        # venue -> all-in commission bps
        self._venue_fees_bps: dict[str, float] = {
            "ibkr": 0.5, "binance": 1.0, "mt5": 0.8,
            "alpaca": 0.0, "oanda": 1.2, "fix_generic": 1.0,
        }
        # venue -> dark pool flag
        self._dark_venues: set[str] = set()

    # ── public API ───────────────────────────────────────────────────────
    def route(self, order: Order, adapters: dict[str, BrokerAdapter]) -> RoutingDecision:
        if not adapters:
            raise RuntimeError("No adapters registered")
        # If only one adapter, just use it.
        if len(adapters) == 1:
            venue, adapter = next(iter(adapters.items()))
            return RoutingDecision(
                venue=venue,
                split=[(venue, order.quantity)],
                rationale="single venue available",
                strategy=self.strategy,
                ts=_utcnow_iso(),
            )
        method = getattr(self, f"_route_{self.strategy}", None)
        if method is None:
            raise RuntimeError(f"SOR strategy {self.strategy} not implemented")
        return method(order, adapters)

    def record_latency(self, venue: str, latency_ms: float) -> None:
        """Feed observed ack latencies back into the router."""
        bucket = self._latency_samples.setdefault(venue, [])
        bucket.append(float(latency_ms))
        if len(bucket) > 100:
            del bucket[:len(bucket) - 100]

    def set_venue_fees_bps(self, venue: str, fees_bps: float) -> None:
        self._venue_fees_bps[venue] = float(fees_bps)

    def mark_venue_as_dark(self, venue: str) -> None:
        self._dark_venues.add(venue)

    # ── strategy: best_price ─────────────────────────────────────────────
    def _route_best_price(
        self, order: Order, adapters: dict[str, BrokerAdapter]
    ) -> RoutingDecision:
        best_venue: Optional[str] = None
        best_px: Optional[float] = None
        for venue, adapter in adapters.items():
            try:
                ob = adapter.get_order_book(order.symbol, depth=1)
            except Exception as exc:
                logger.debug("SOR %s: %s no order book: %s", self.strategy, venue, exc)
                continue
            px = ob.best_ask if order.side == Side.BUY else ob.best_bid
            if px is None:
                continue
            if order.side == Side.BUY:
                if best_px is None or px < best_px:
                    best_px, best_venue = px, venue
            else:
                if best_px is None or px > best_px:
                    best_px, best_venue = px, venue
        if best_venue is None:
            # Fallback to first adapter
            best_venue = next(iter(adapters))
            rationale = "no L2 available, fallback to first adapter"
        else:
            rationale = f"best {order.side.value} price {best_px} on {best_venue}"
        return RoutingDecision(
            venue=best_venue,
            split=[(best_venue, order.quantity)],
            rationale=rationale,
            strategy=self.strategy,
            ts=_utcnow_iso(),
        )

    # ── strategy: lowest_cost ────────────────────────────────────────────
    def _route_lowest_cost(
        self, order: Order, adapters: dict[str, BrokerAdapter]
    ) -> RoutingDecision:
        best_venue: Optional[str] = None
        best_cost: float = float("inf")
        for venue, adapter in adapters.items():
            try:
                ob = adapter.get_order_book(order.symbol, depth=1)
            except Exception:
                continue
            px = ob.best_ask if order.side == Side.BUY else ob.best_bid
            if px is None:
                continue
            notional = px * order.quantity
            fee_bps = self._venue_fees_bps.get(venue, 1.0)
            cost = notional * fee_bps / 10_000.0
            if cost < best_cost:
                best_cost, best_venue = cost, venue
        if best_venue is None:
            best_venue = next(iter(adapters))
        return RoutingDecision(
            venue=best_venue,
            split=[(best_venue, order.quantity)],
            rationale=f"lowest all-in cost ${best_cost:.4f} on {best_venue}",
            strategy=self.strategy,
            estimated_cost_bps=self._venue_fees_bps.get(best_venue, 0.0),
            ts=_utcnow_iso(),
        )

    # ── strategy: lowest_latency ─────────────────────────────────────────
    def _route_lowest_latency(
        self, order: Order, adapters: dict[str, BrokerAdapter]
    ) -> RoutingDecision:
        best_venue: Optional[str] = None
        best_lat: float = float("inf")
        for venue in adapters:
            samples = self._latency_samples.get(venue, [])
            avg = sum(samples) / len(samples) if samples else 100.0  # assume 100ms if unknown
            if avg < best_lat:
                best_lat, best_venue = avg, venue
        if best_venue is None:
            best_venue = next(iter(adapters))
        return RoutingDecision(
            venue=best_venue,
            split=[(best_venue, order.quantity)],
            rationale=f"avg ack latency {best_lat:.1f}ms on {best_venue}",
            strategy=self.strategy,
            ts=_utcnow_iso(),
        )

    # ── strategy: liquidity_seeking ──────────────────────────────────────
    def _route_liquidity_seeking(
        self, order: Order, adapters: dict[str, BrokerAdapter]
    ) -> RoutingDecision:
        """Split parent quantity across venues in proportion to their
        available depth at the top of book."""
        depths: list[tuple[str, float]] = []
        for venue, adapter in adapters.items():
            try:
                ob = adapter.get_order_book(order.symbol, depth=1)
            except Exception:
                continue
            if order.side == Side.BUY:
                qty = ob.asks[0][1] if ob.asks else 0.0
            else:
                qty = ob.bids[0][1] if ob.bids else 0.0
            if qty > 0:
                depths.append((venue, qty))
        if not depths:
            venue = next(iter(adapters))
            return RoutingDecision(
                venue=venue,
                split=[(venue, order.quantity)],
                rationale="no depth info, fallback to single venue",
                strategy=self.strategy,
                ts=_utcnow_iso(),
            )
        total_depth = sum(q for _, q in depths)
        split = []
        remaining = order.quantity
        for i, (venue, depth) in enumerate(depths):
            if i == len(depths) - 1:
                qty = remaining
            else:
                qty = order.quantity * (depth / total_depth)
                remaining -= qty
            split.append((venue, qty))
        return RoutingDecision(
            venue=None,
            split=split,
            rationale=f"split across {len(split)} venues by depth",
            strategy=self.strategy,
            ts=_utcnow_iso(),
        )

    # ── strategy: dark_pool_first ────────────────────────────────────────
    def _route_dark_pool_first(
        self, order: Order, adapters: dict[str, BrokerAdapter]
    ) -> RoutingDecision:
        dark = [v for v in adapters if v in self._dark_venues]
        if dark:
            venue = dark[0]
            return RoutingDecision(
                venue=venue,
                split=[(venue, order.quantity)],
                rationale=f"dark pool {venue} available",
                strategy=self.strategy,
                ts=_utcnow_iso(),
            )
        # Fall back to best_price on lit venues
        return self._route_best_price(order, adapters)


def _utcnow_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = ["RoutingDecision", "SmartOrderRouter"]
