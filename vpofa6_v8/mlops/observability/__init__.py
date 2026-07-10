"""
V8 Observability subsystem — structured logging, metrics, tracing, alerting.

Public API:
    StructuredLogger — JSON logging with correlation IDs + secret redaction.
    MetricsCollector — Prometheus-compatible trade/risk/model/latency metrics.
    Tracer            — OpenTelemetry-backed distributed tracing.
    AlertManager      — Multi-channel alerting with dedup + rate limiting.
"""
from __future__ import annotations

from vpofa6_v8.mlops.observability.alerting import (
    Alert,
    AlertLevel,
    AlertManager,
    PREDEFINED_RULES,
)
from vpofa6_v8.mlops.observability.metrics import (
    DEFAULT_LATENCY_BUCKETS,
    MetricsCollector,
)
from vpofa6_v8.mlops.observability.structured_logging import (
    REDACTED,
    StructuredLogger,
    default_logger,
    get_logger,
)
from vpofa6_v8.mlops.observability.tracing import SpanContext, Tracer

__all__ = [
    "Alert",
    "AlertLevel",
    "AlertManager",
    "DEFAULT_LATENCY_BUCKETS",
    "MetricsCollector",
    "PREDEFINED_RULES",
    "REDACTED",
    "SpanContext",
    "StructuredLogger",
    "Tracer",
    "default_logger",
    "get_logger",
]
