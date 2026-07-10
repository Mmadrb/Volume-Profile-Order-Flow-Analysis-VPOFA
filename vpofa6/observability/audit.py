"""
vpofa6.observability.audit — append-only audit log for every trade-related event.

The audit log is the legal record of "what did the system decide and why".
Every state-changing decision writes a row here:

  - signal_generated   : model emitted a candidate signal
  - risk_check_passed  : pre-trade risk gate passed
  - risk_check_failed  : pre-trade risk gate failed (with reason)
  - order_submitted    : order sent to exchange (paper or live)
  - order_accepted     : exchange acknowledged
  - order_partially_filled
  - order_filled
  - order_cancelled
  - order_rejected     : exchange or internal rejection
  - position_reconciled
  - position_mismatch  : internal ledger disagrees with exchange
  - kill_switch_activated
  - drawdown_breaker_triggered
  - stale_data_detected
  - stale_model_detected
  - model_drift_detected
  - exchange_disconnect
  - emergency_flatten

Format: JSON Lines (one event per line, newline-delimited). This is the
easiest format to ingest into ELK / Loki / Splunk / BigQuery.

v7 design choices:
  - Append-only (no in-place updates). Use atomic_append_jsonl().
  - One file per day, in VPOFA6_LOG_DIR, named audit_YYYYMMDD.jsonl.
  - Every event carries a monotonic sequence number per process.
  - Every event carries the VPOFA6_MODE so audit trail can't be confused
    across modes.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..settings import get_settings
from .logging import get_logger

log = get_logger("vpofa6.observability.audit")

# ─────────────────────────────────────────────────────────────────────────────
# Audit event types — exhaustive list (so we can detect typos at write time)
# ─────────────────────────────────────────────────────────────────────────────

AUDIT_EVENTS: frozenset[str] = frozenset({
    "signal_generated",
    "signal_approved",
    "signal_rejected",
    "risk_check_passed",
    "risk_check_failed",
    "order_submitted",
    "order_accepted",
    "order_partially_filled",
    "order_filled",
    "order_cancelled",
    "order_cancel_failed",
    "order_rejected",
    "position_opened",
    "position_closed",
    "position_reconciled",
    "position_mismatch",
    "kill_switch_activated",
    "kill_switch_cleared",
    "drawdown_breaker_triggered",
    "stale_data_detected",
    "stale_model_detected",
    "model_drift_detected",
    "exchange_disconnect",
    "exchange_reconnected",
    "emergency_flatten",
    "manual_close",
    "config_loaded",
    "mode_changed",
    "funding_accrued",
    "reconciliation_passed",
    "reconciliation_failed",
})


@dataclass
class AuditEntry:
    """One audit log entry."""
    event: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sequence: int = 0
    mode: str = ""
    symbol: str = ""
    exchange: str = ""
    client_order_id: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "timestamp": self.timestamp.isoformat(),
            "sequence": self.sequence,
            "mode": self.mode,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "client_order_id": self.client_order_id,
            "detail": self.detail,
        }


class AuditLog:
    """Thread-safe append-only JSON Lines audit log."""

    def __init__(self, log_dir: Path | None = None):
        s = get_settings()
        self.log_dir = Path(log_dir or s.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sequence = 0

    def _file_path(self) -> Path:
        """One file per UTC day."""
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        return self.log_dir / f"audit_{today}.jsonl"

    def _next_sequence(self) -> int:
        with self._lock:
            self._sequence += 1
            return self._sequence

    def write(self, event: str, **detail: Any) -> AuditEntry:
        """Write an audit entry. `event` must be in AUDIT_EVENTS."""
        if event not in AUDIT_EVENTS:
            raise ValueError(
                f"unknown audit event {event!r}; valid: {sorted(AUDIT_EVENTS)}"
            )
        s = get_settings()
        entry = AuditEntry(
            event=event,
            sequence=self._next_sequence(),
            mode=s.mode.value,
            symbol=str(detail.pop("symbol", "")),
            exchange=str(detail.pop("exchange", s.exchange)),
            client_order_id=str(detail.pop("client_order_id", "")),
            detail=detail,
        )
        self._append(entry)
        # Use a non-conflicting log call (structlog reserves `event` kwarg)
        log.debug("audit_event_written", audit_event=entry.event,
                  audit_symbol=entry.symbol, audit_seq=entry.sequence)
        return entry

    def _append(self, entry: AuditEntry) -> None:
        """Atomic append to today's file."""
        path = self._file_path()
        line = json.dumps(entry.to_dict(), default=str) + "\n"
        # Atomic append: O_APPEND mode is atomic for writes < PIPE_BUF (4KB on Linux).
        # Our lines are well under that. fsync for durability.
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def read_today(self) -> list[dict[str, Any]]:
        """Read all of today's audit entries (for the monitor)."""
        path = self._file_path()
        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Singleton access
# ─────────────────────────────────────────────────────────────────────────────

_audit: AuditLog | None = None


def get_audit_log() -> AuditLog:
    """Get the singleton AuditLog instance."""
    global _audit
    if _audit is None:
        _audit = AuditLog()
    return _audit


def audit(event: str, **detail: Any) -> AuditEntry:
    """Convenience: write to the singleton audit log."""
    return get_audit_log().write(event, **detail)
