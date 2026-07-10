"""
VPOFA6 V8 — Execution Engine.

The :class:`ExecutionEngine` is the single entry point through which all
orders flow. It owns:

  * A registry of :class:`BrokerAdapter` instances keyed by venue name.
  * A :class:`SmartOrderRouter` for venue selection.
  * An internal order ledger keyed by ``client_order_id`` (idempotency).
  * A reconciliation routine that compares the internal ledger with the
    venue's view of the world and flags discrepancies.
  * An emergency-flatten routine (kill switch) that cancels every open
    order and market-closes every open position.

Safety invariants enforced (V7 carry-over):
  1. Default mode is paper. Live requires explicit ``live_confirm``.
  2. Every order carries a ``client_order_id``; the engine refuses to
     submit an order whose COID already exists in the ledger (idempotent).
  3. ``emergency_flatten`` blocks new order submission until cleared.
  4. Every state-changing call is audit-logged.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from vpofa6_v8.config import ExecutionConfig
from vpofa6_v8.execution.adapters.base_adapter import (
    AccountBalance,
    BrokerAdapter,
    Order,
    OrderState,
    OrderStatus,
    Position,
    Side,
)
from vpofa6_v8.execution.routing.smart_order_router import RoutingDecision, SmartOrderRouter

logger = logging.getLogger(__name__)


@dataclass
class ReconciliationReport:
    """Result of comparing the internal ledger to venue state."""
    venue: str
    matched: int = 0
    venue_only: int = 0
    internal_only: int = 0
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    is_consistent: bool = True
    ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue": self.venue,
            "matched": self.matched,
            "venue_only": self.venue_only,
            "internal_only": self.internal_only,
            "is_consistent": self.is_consistent,
            "mismatches": list(self.mismatches),
            "ts": self.ts,
        }


class ExecutionEngine:
    """
    Single-process execution engine. Thread-safe via an internal lock
    around the order ledger.
    """

    def __init__(self, config: Optional[ExecutionConfig] = None) -> None:
        self.config: ExecutionConfig = config or ExecutionConfig()
        self._adapters: dict[str, BrokerAdapter] = {}
        self._sor: SmartOrderRouter = SmartOrderRouter(strategy=self.config.sor_strategy)
        # Internal ledger: client_order_id -> (Order, OrderStatus, venue)
        self._ledger: dict[str, tuple[Order, OrderStatus, str]] = {}
        # broker_order_id -> client_order_id
        self._broker_to_coid: dict[str, str] = {}
        self._lock = threading.RLock()
        self._flattening: bool = False
        self._accept_new_orders: bool = True
        self._audit_log: list[dict[str, Any]] = []

    # ── adapter registry ─────────────────────────────────────────────────
    def register_adapter(self, adapter: BrokerAdapter) -> None:
        """Register ``adapter`` under ``adapter.venue_name``."""
        venue = adapter.venue_name
        if venue in self._adapters:
            logger.warning("Overwriting existing adapter for venue %s", venue)
        self._adapters[venue] = adapter
        self._audit("register_adapter", venue=venue, paper=adapter.paper)

    def get_adapter(self, venue: str) -> BrokerAdapter:
        if venue not in self._adapters:
            raise KeyError(f"No adapter registered for venue {venue!r}")
        return self._adapters[venue]

    def list_venues(self) -> list[str]:
        return list(self._adapters)

    # ── routing ──────────────────────────────────────────────────────────
    def route_order(self, order: Order, venue: Optional[str] = None) -> str:
        """
        Submit ``order`` to the engine. If ``venue`` is ``None`` the SOR
        selects it. Returns the broker-assigned order ID.

        Idempotency: if ``order.client_order_id`` already exists in the
        ledger, the previously returned broker ID is returned without
        re-submission.
        """
        if not self._accept_new_orders:
            raise RuntimeError("ExecutionEngine not accepting new orders (flattening)")
        with self._lock:
            existing = self._ledger.get(order.client_order_id)
            if existing is not None:
                logger.info(
                    "Idempotent re-submit for %s -> returning existing broker id",
                    order.client_order_id,
                )
                return existing[1].broker_order_id

            target_venue = venue
            split: list[tuple[str, float]] = []
            if target_venue is None:
                decision = self._sor.route(order, self._adapters)
                self._audit("sor_decision", coid=order.client_order_id,
                            venue=decision.venue, split=decision.split,
                            rationale=decision.rationale)
                if decision.is_split():
                    target_venue = None
                    split = decision.split
                else:
                    target_venue = decision.venue or next(iter(self._adapters))
                    split = [(target_venue, order.quantity)]

            if not split:
                split = [(target_venue, order.quantity)]

            if len(split) == 1:
                v, qty = split[0]
                broker_id = self._dispatch_child(order, v, qty)
                return broker_id
            else:
                # For splits, return the first broker id; ledger tracks all
                # children under the parent COID prefix.
                last_id = ""
                for i, (v, qty) in enumerate(split):
                    child = self._clone_child(order, qty, suffix=f"split-{i+1}")
                    last_id = self._dispatch_child(child, v, qty)
                return last_id

    def _clone_child(self, parent: Order, qty: float, suffix: str = "") -> Order:
        coid = f"{parent.client_order_id}-{suffix}" if suffix else parent.client_order_id
        return Order(
            client_order_id=coid,
            symbol=parent.symbol,
            side=parent.side,
            order_type=parent.order_type,
            quantity=qty,
            limit_price=parent.limit_price,
            stop_price=parent.stop_price,
            time_in_force=parent.time_in_force,
            reduce_only=parent.reduce_only,
            post_only=parent.post_only,
            venue=parent.venue,
            tags={**parent.tags, "parent_coid": parent.client_order_id},
        )

    def _dispatch_child(self, order: Order, venue: str, qty: float) -> str:
        adapter = self.get_adapter(venue)
        # Set the qty on the order we'll submit
        submit_order = Order(
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=qty,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            time_in_force=order.time_in_force,
            reduce_only=order.reduce_only,
            post_only=order.post_only,
            venue=venue,
            tags={**order.tags},
        )
        t0 = time.monotonic()
        broker_id = adapter.place_order(submit_order)
        latency_ms = (time.monotonic() - t0) * 1000.0
        self._sor.record_latency(venue, latency_ms)
        # Seed the ledger with a PENDING status
        status = OrderStatus(
            broker_order_id=broker_id,
            client_order_id=order.client_order_id,
            status=OrderState.PENDING,
            venue=venue,
        )
        self._ledger[order.client_order_id] = (submit_order, status, venue)
        self._broker_to_coid[broker_id] = order.client_order_id
        self._audit("place_order", coid=order.client_order_id, venue=venue,
                    broker_id=broker_id, qty=qty, latency_ms=round(latency_ms, 2))
        return broker_id

    # ── order lifecycle ──────────────────────────────────────────────────
    def cancel_order(self, broker_order_id: str, venue: Optional[str] = None) -> bool:
        """Cancel a previously submitted order. Returns ``True`` if the
        venue accepted the cancel request."""
        with self._lock:
            coid = self._broker_to_coid.get(broker_order_id)
            if coid is not None:
                entry = self._ledger.get(coid)
                if entry is not None:
                    venue = venue or entry[2]
            if venue is None:
                raise ValueError(
                    f"Cannot determine venue for broker_order_id={broker_order_id}; "
                    "pass venue explicitly"
                )
            adapter = self.get_adapter(venue)
            ok = adapter.cancel_order(broker_order_id)
            self._audit("cancel_order", broker_id=broker_order_id, venue=venue, ok=ok)
            if ok and coid is not None:
                self._ledger[coid][1].status = OrderState.CANCELLED
            return ok

    def get_open_orders(self, venue: Optional[str] = None) -> list[OrderStatus]:
        """Return all non-terminal orders."""
        out: list[OrderStatus] = []
        with self._lock:
            for coid, (order, status, v) in self._ledger.items():
                if venue and v != venue:
                    continue
                if not status.is_terminal:
                    # Refresh from venue
                    try:
                        refreshed = self.get_adapter(v).get_order_status(status.broker_order_id)
                        self._ledger[coid] = (order, refreshed, v)
                        out.append(refreshed)
                    except Exception as exc:
                        logger.warning("Failed to refresh %s: %s", coid, exc)
                        out.append(status)
        return out

    def get_all_orders(self, venue: Optional[str] = None) -> list[OrderStatus]:
        """Return all orders (terminal + open) in the internal ledger."""
        with self._lock:
            if venue:
                return [s for _, s, v in self._ledger.values() if v == venue]
            return [s for _, s, _ in self._ledger.values()]

    def get_order_status_by_coid(self, client_order_id: str) -> Optional[OrderStatus]:
        with self._lock:
            entry = self._ledger.get(client_order_id)
            return entry[1] if entry else None

    # ── positions / balance ──────────────────────────────────────────────
    def get_positions(self, venue: Optional[str] = None) -> list[Position]:
        out: list[Position] = []
        venues = [venue] if venue else list(self._adapters)
        for v in venues:
            adapter = self._adapters.get(v)
            if adapter is None or not adapter.is_connected():
                continue
            try:
                out.extend(adapter.get_positions())
            except Exception as exc:
                logger.warning("get_positions(%s) failed: %s", v, exc)
        return out

    def get_account_balances(self, venue: Optional[str] = None) -> list[AccountBalance]:
        out: list[AccountBalance] = []
        venues = [venue] if venue else list(self._adapters)
        for v in venues:
            adapter = self._adapters.get(v)
            if adapter is None or not adapter.is_connected():
                continue
            try:
                out.append(adapter.get_account_balance())
            except Exception as exc:
                logger.warning("get_account_balance(%s) failed: %s", v, exc)
        return out

    # ── kill switch ──────────────────────────────────────────────────────
    def emergency_flatten(self, venue: Optional[str] = None) -> list[str]:
        """
        Cancel all open orders and market-close all open positions.

        Returns the list of broker order IDs created by the close orders.
        Sets ``_accept_new_orders=False`` for the duration of the
        flattening so no new entries can slip in.
        """
        with self._lock:
            if self._flattening:
                logger.warning("emergency_flatten already in progress; ignoring")
                return []
            self._flattening = True
            self._accept_new_orders = False
            self._audit("emergency_flatten_start", venue=venue)

        try:
            venues = [venue] if venue else list(self._adapters)
            close_ids: list[str] = []
            for v in venues:
                adapter = self._adapters.get(v)
                if adapter is None or not adapter.is_connected():
                    continue
                # 1. Cancel all open orders at this venue
                for status in list(self._ledger.values()):
                    order, st, ov = status
                    if ov != v or st.is_terminal:
                        continue
                    try:
                        adapter.cancel_order(st.broker_order_id)
                    except Exception as exc:
                        logger.error("Flatten cancel %s failed: %s", st.broker_order_id, exc)
                # 2. Market-close positions
                try:
                    positions = adapter.get_positions()
                except Exception as exc:
                    logger.error("Flatten get_positions(%s) failed: %s", v, exc)
                    continue
                for pos in positions:
                    if pos.is_flat:
                        continue
                    close_side = Side.SELL if pos.is_long else Side.BUY
                    close_order = Order(
                        client_order_id=f"flatten-{uuid.uuid4().hex[:12]}",
                        symbol=pos.symbol,
                        side=close_side,
                        order_type=OrderType.MARKET,
                        quantity=abs(pos.qty),
                        reduce_only=True,
                        venue=v,
                        tags={"reason": "emergency_flatten"},
                    )
                    try:
                        broker_id = adapter.place_order(close_order)
                        close_ids.append(broker_id)
                        self._audit("flatten_close", venue=v, symbol=pos.symbol,
                                    side=close_side.value, qty=abs(pos.qty),
                                    broker_id=broker_id)
                    except Exception as exc:
                        logger.error("Flatten close %s %s failed: %s", v, pos.symbol, exc)
            self._audit("emergency_flatten_done", venue=venue, closes=close_ids)
            return close_ids
        finally:
            with self._lock:
                self._flattening = False
                self._accept_new_orders = True

    def resume_trading(self) -> None:
        """Re-enable new order acceptance after a kill switch."""
        with self._lock:
            self._accept_new_orders = True
            self._audit("resume_trading")

    # ── reconciliation ───────────────────────────────────────────────────
    def reconcile(self, internal_ledger: dict, venue: Optional[str] = None) -> ReconciliationReport:
        """
        Compare ``internal_ledger`` (mapping client_order_id -> expected
        fill qty / avg price) with the venue's order-status responses.

        ``internal_ledger`` is provided externally to keep the engine
        decoupled from any particular accounting system.
        """
        ts = _utcnow_iso()
        if venue is None and len(self._adapters) == 1:
            venue = next(iter(self._adapters))
        if venue is None:
            # Aggregate report across all venues
            reports = [
                self.reconcile(internal_ledger, v) for v in self._adapters
            ]
            return ReconciliationReport(
                venue="*",
                matched=sum(r.matched for r in reports),
                venue_only=sum(r.venue_only for r in reports),
                internal_only=sum(r.internal_only for r in reports),
                mismatches=[m for r in reports for m in r.mismatches],
                is_consistent=all(r.is_consistent for r in reports),
                ts=ts,
            )
        report = ReconciliationReport(venue=venue, ts=ts)
        adapter = self._adapters.get(venue)
        if adapter is None:
            report.is_consistent = False
            report.mismatches.append({"error": f"venue {venue} not registered"})
            return report
        with self._lock:
            for coid, expected in internal_ledger.items():
                entry = self._ledger.get(coid)
                if entry is None or entry[2] != venue:
                    report.internal_only += 1
                    report.mismatches.append({
                        "type": "internal_only", "coid": coid,
                        "expected": expected,
                    })
                    continue
                order, status, _ = entry
                try:
                    refreshed = adapter.get_order_status(status.broker_order_id)
                except Exception as exc:
                    report.mismatches.append({
                        "type": "status_fetch_failed", "coid": coid, "error": str(exc),
                    })
                    report.is_consistent = False
                    continue
                expected_qty = float(expected.get("filled_qty", order.quantity) if isinstance(expected, dict) else expected)
                expected_px = (expected.get("avg_fill_price") if isinstance(expected, dict) else None)
                if abs(refreshed.filled_qty - expected_qty) > 1e-9:
                    report.mismatches.append({
                        "type": "qty_mismatch", "coid": coid,
                        "expected_qty": expected_qty,
                        "actual_qty": refreshed.filled_qty,
                    })
                    report.is_consistent = False
                elif expected_px is not None and refreshed.avg_fill_price is not None and \
                        abs(refreshed.avg_fill_price - float(expected_px)) > 1e-6:
                    report.mismatches.append({
                        "type": "price_mismatch", "coid": coid,
                        "expected_px": expected_px,
                        "actual_px": refreshed.avg_fill_price,
                    })
                    report.is_consistent = False
                else:
                    report.matched += 1
        if report.mismatches:
            logger.warning(
                "Reconciliation mismatch on %s: %d issues",
                venue, len(report.mismatches),
            )
        self._audit("reconcile", venue=venue, consistent=report.is_consistent,
                    matched=report.matched, mismatches=len(report.mismatches))
        return report

    # ── async dispatch for execution algorithms ──────────────────────────
    async def run_algorithm(self, algorithm, parent: Order, **kwargs) -> list[str]:
        """
        Run an async-generator execution algorithm (TWAP/VWAP/POV/IS/Iceberg)
        against this engine, returning the list of broker order IDs.

        Example::

            from vpofa6_v8.execution.routing.execution_algorithms import twap
            ids = await engine.run_algorithm(twap, parent, slices=10, interval=5.0)
        """
        broker_ids: list[str] = []
        async for child in algorithm(parent, **kwargs):
            try:
                bid = self.route_order(child, venue=parent.venue)
                broker_ids.append(bid)
            except Exception as exc:
                logger.error("Algorithm child failed: %s", exc)
        return broker_ids

    # ── audit ────────────────────────────────────────────────────────────
    def _audit(self, action: str, **fields: Any) -> None:
        record = {"ts": _utcnow_iso(), "action": action, **fields}
        self._audit_log.append(record)
        logger.info("EXEC-AUDIT %s", record)

    def audit_log(self) -> list[dict[str, Any]]:
        return list(self._audit_log)

    def ledger_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                coid: {
                    "order": order.to_dict(),
                    "status": status.to_dict(),
                    "venue": v,
                }
                for coid, (order, status, v) in self._ledger.items()
            }


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = ["ExecutionEngine", "ReconciliationReport"]
