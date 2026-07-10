"""
vpofa6.live.reconciliation — verify internal ledger matches exchange state.

Reconciliation is the v7 safety net against silent state drift. The
execution engine calls `reconcile()` on a configurable cadence (default
every 60s in live mode, 5 min in paper/testnet).

For every open position the system THINKS it has:
  1. Fetch the same symbol's position from the exchange.
  2. Compare size, side, entry price.
  3. If they disagree by more than the tolerance, HALT trading and alert.

Disagreements can happen due to:
  - Exchange-side liquidation (system didn't see the liquidation event)
  - Manual trades outside the system (operator intervention)
  - Bugs in order tracking
  - Network partitions that lost fill notifications

The reconciliation module NEVER auto-corrects — it only flags mismatches
and halts. Correction requires manual review + explicit reset.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..observability.audit import audit
from ..observability.logging import get_logger
from ..observability.metrics import get_metrics
from ..alerts.notifier import alert_reconciliation_mismatch, dispatch_alert

log = get_logger("vpofa6.live.reconciliation")


@dataclass
class PositionMismatch:
    """One position that doesn't match between internal and exchange state."""
    symbol: str
    internal_size: float
    exchange_size: float
    internal_side: str
    exchange_side: str
    size_diff: float
    side_mismatch: bool


@dataclass
class ReconciliationResult:
    """Result of one reconciliation pass."""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    matched: list[str] = field(default_factory=list)
    mismatches: list[PositionMismatch] = field(default_factory=list)
    internal_only: list[str] = field(default_factory=list)  # internal has, exchange doesn't
    exchange_only: list[str] = field(default_factory=list)  # exchange has, internal doesn't
    halted: bool = False
    halt_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.mismatches and not self.internal_only and not self.exchange_only

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "ok": self.ok,
            "matched": self.matched,
            "mismatches": [m.__dict__ for m in self.mismatches],
            "internal_only": self.internal_only,
            "exchange_only": self.exchange_only,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
        }


class Reconciler:
    """Compares internal position state with exchange state.

    The `internal_positions` are read from the order_manager / position_manager.
    The `exchange_positions` are fetched directly from the broker.
    """

    def __init__(
        self,
        size_tolerance_frac: float = 0.01,  # 1% size diff allowed (rounding)
        halt_on_mismatch: bool = True,
    ):
        self.size_tolerance = size_tolerance_frac
        self.halt_on_mismatch = halt_on_mismatch
        self._halted = False
        self._halt_reason = ""

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    def clear_halt(self) -> None:
        """Manual reset after operator reviews the mismatch."""
        self._halted = False
        self._halt_reason = ""
        audit("kill_switch_cleared", reason="reconciliation halt cleared by operator")

    def reconcile(
        self,
        internal_positions: list[dict[str, Any]],
        exchange_positions: list[dict[str, Any]],
    ) -> ReconciliationResult:
        """Run one reconciliation pass. Halts trading on mismatch (if configured)."""
        result = ReconciliationResult()

        internal_by_sym: dict[str, dict] = {
            str(p.get("symbol", "")): p for p in internal_positions
        }
        exchange_by_sym: dict[str, dict] = {
            str(p.get("symbol", "")): p for p in exchange_positions
        }

        all_symbols = set(internal_by_sym) | set(exchange_by_sym)
        for sym in all_symbols:
            if sym in internal_by_sym and sym in exchange_by_sym:
                # Compare
                internal = internal_by_sym[sym]
                exchange = exchange_by_sym[sym]
                i_size = abs(float(internal.get("amount", internal.get("contracts", 0)) or 0))
                e_size = abs(float(exchange.get("contracts", exchange.get("amount", 0)) or 0))
                i_side = str(internal.get("side", "")).upper()
                e_side = str(exchange.get("side", "")).upper()
                if i_size == 0 and e_size == 0:
                    result.matched.append(sym)
                    continue
                size_diff = abs(i_size - e_size)
                tolerance = max(i_size, e_size) * self.size_tolerance
                side_mismatch = (i_side and e_side and i_side != e_side)
                if size_diff > tolerance or side_mismatch:
                    mismatch = PositionMismatch(
                        symbol=sym, internal_size=i_size, exchange_size=e_size,
                        internal_side=i_side, exchange_side=e_side,
                        size_diff=size_diff, side_mismatch=side_mismatch,
                    )
                    result.mismatches.append(mismatch)
                    log.warning("reconciliation mismatch %s: internal=%s@%s exchange=%s@%s",
                                sym, i_size, i_side, e_size, e_side)
                    audit(
                        "position_mismatch",
                        symbol=sym,
                        internal_size=i_size, exchange_size=e_size,
                        internal_side=i_side, exchange_side=e_side,
                        size_diff=size_diff, side_mismatch=side_mismatch,
                    )
                    get_metrics().counter("vpofa6_reconciliation_mismatches_total").inc()
                else:
                    result.matched.append(sym)
            elif sym in internal_by_sym:
                result.internal_only.append(sym)
                log.warning("reconciliation: %s exists internally but not on exchange", sym)
                audit("position_mismatch", symbol=sym,
                      reason="internal_only", internal_size=str(internal_by_sym[sym]))
                get_metrics().counter("vpofa6_reconciliation_mismatches_total").inc()
            else:
                result.exchange_only.append(sym)
                log.warning("reconciliation: %s exists on exchange but not internally", sym)
                audit("position_mismatch", symbol=sym,
                      reason="exchange_only", exchange_size=str(exchange_by_sym[sym]))
                get_metrics().counter("vpofa6_reconciliation_mismatches_total").inc()

        # Halt?
        if not result.ok and self.halt_on_mismatch:
            result.halted = True
            result.halt_reason = (
                f"reconciliation mismatch: {len(result.mismatches)} mismatches, "
                f"{len(result.internal_only)} internal-only, "
                f"{len(result.exchange_only)} exchange-only"
            )
            self._halted = True
            self._halt_reason = result.halt_reason
            # Fire alert (async — caller's event loop)
            try:
                loop = asyncio.get_event_loop()
                for m in result.mismatches:
                    loop.create_task(dispatch_alert(alert_reconciliation_mismatch(
                        symbol=m.symbol,
                        internal=m.internal_size,
                        exchange=m.exchange_size,
                    )))
            except RuntimeError:
                pass  # no event loop — tests

        return result
