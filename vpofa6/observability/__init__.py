"""vpofa6.observability — structured logging + audit trail + metrics (v7 NEW)."""

from .logging import configure_logging, get_logger, bind_context, clear_context
from .audit import (
    AuditLog, AuditEntry, get_audit_log, audit, AUDIT_EVENTS,
)
from .metrics import (
    MetricsRegistry, Counter, Gauge, Histogram,
    get_metrics, reset_metrics,
)

__all__ = [
    "configure_logging", "get_logger", "bind_context", "clear_context",
    "AuditLog", "AuditEntry", "get_audit_log", "audit", "AUDIT_EVENTS",
    "MetricsRegistry", "Counter", "Gauge", "Histogram",
    "get_metrics", "reset_metrics",
]
