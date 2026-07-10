"""
Structured logging — JSON output with trace/span correlation.

This module provides a single class, :class:`StructuredLogger`, that wraps
Python's stdlib :mod:`logging` and (optionally) :mod:`structlog` for
machine-parseable, audit-friendly log output.

Design goals:
  * JSON output with stable keys (timestamp, level, logger, message,
    trace_id, span_id, plus arbitrary user fields).
  * Lazy-import structlog — falls back to stdlib if absent (zero hard deps).
  * Semantic event helpers: ``log_event``, ``log_trade``,
    ``log_model_decision``, ``log_risk_event``.
  * Automatic secret redaction — API keys, passwords, tokens, private keys
    never enter the log stream.
  * Auto-truncation of large field values to keep log lines manageable.
  * Correlation IDs (trace_id, span_id) propagate via ``contextvars`` so
    they survive async hops.

Usage::

    from vpofa6_v8.mlops.observability import StructuredLogger

    log = StructuredLogger("trading")
    log.set_trace_ids(trace_id="abc", span_id="def")
    log.log_event("order_submitted", symbol="BTCUSDT", qty=0.5, venue="binance")
    log.log_trade(signal={...}, order={...}, fill={...})
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Correlation-ID context (survives asyncio hops via contextvars).
# ─────────────────────────────────────────────────────────────────────────────
_trace_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "vpofa6_trace_id", default=None
)
_span_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "vpofa6_span_id", default=None
)
_correlation_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "vpofa6_correlation_id", default=None
)

# ─────────────────────────────────────────────────────────────────────────────
# Secret-redaction patterns.  Keys or values matching these are replaced
# with ``"***REDACTED***"`` before being serialised.
# ─────────────────────────────────────────────────────────────────────────────
_SECRET_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token|auth|bearer|"
               r"private[_-]?key|client[_-]?secret|access[_-]?key|"
               r"secret[_-]?access[_-]?key|session[_-]?key|refresh[_-]?token)"),
)

# Match typical secret-looking values: long hex / base64 strings, JWTs, etc.
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # JWT (header.payload.signature)
    re.compile(r"^eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}$"),
    # AWS access key
    re.compile(r"^AKIA[0-9A-Z]{16}$"),
    # Private key blocks
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----"),
    # Long hex strings (>=32) typical of API secrets
    re.compile(r"^[a-f0-9]{32,}$", re.IGNORECASE),
)

REDACTED: str = "***REDACTED***"

# Truncation limit for any single field value (characters).
_MAX_FIELD_LEN: int = 4096
_MAX_LIST_LEN: int = 256


def _is_secret_key(key: str) -> bool:
    """Return True if *key* looks like a secret-bearing name."""
    return any(p.search(key) for p in _SECRET_KEY_PATTERNS)


def _is_secret_value(value: Any) -> bool:
    """Return True if *value* looks like a secret token."""
    if not isinstance(value, str):
        return False
    return any(p.search(value) for p in _SECRET_VALUE_PATTERNS)


def _redact(obj: Any) -> Any:
    """Recursively redact secret-bearing keys/values in *obj*."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and _is_secret_key(k):
                out[k] = REDACTED
            else:
                out[k] = _redact(v)
        return out
    if isinstance(obj, list):
        return [_redact(x) for x in obj[:_MAX_LIST_LEN]]
    if isinstance(obj, tuple):
        return tuple(_redact(x) for x in obj[:_MAX_LIST_LEN])
    if isinstance(obj, str):
        if _is_secret_value(obj):
            return REDACTED
        if len(obj) > _MAX_FIELD_LEN:
            return obj[:_MAX_FIELD_LEN] + f"...<truncated {len(obj) - _MAX_FIELD_LEN} chars>"
        return obj
    if isinstance(obj, (bytes, bytearray)):
        if len(obj) > _MAX_FIELD_LEN:
            return (
                obj[:_MAX_FIELD_LEN].decode("utf-8", errors="replace")
                + f"...<truncated {len(obj) - _MAX_FIELD_LEN} bytes>"
            )
        return obj.decode("utf-8", errors="replace")
    return obj


def _json_default(o: Any) -> Any:
    """Fallback JSON serialiser for unusual types (datetime, Path, set...)."""
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, set):
        return list(o)
    if hasattr(o, "isoformat"):
        try:
            return o.isoformat()
        except Exception:  # pragma: no cover — defensive
            pass
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


class _JsonFormatter(logging.Formatter):
    """Stdlib logging formatter that emits one JSON object per record."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": _trace_id_var.get(),
            "span_id": _span_id_var.get(),
            "correlation_id": _correlation_id_var.get(),
        }
        # Merge extra fields (everything LogRecord adds beyond std attrs).
        std = set(vars(logging.LogRecord(
            name="", level=0, pathname="", lineno=0,
            msg="", args=None, exc_info=None,
        )).keys())
        for key, value in vars(record).items():
            if key not in std and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        payload = _redact(payload)
        try:
            return json.dumps(payload, default=_json_default, ensure_ascii=False)
        except (TypeError, ValueError):
            # Last-resort: drop unserialisable values
            return json.dumps(
                {k: str(v) for k, v in payload.items()}, ensure_ascii=False
            )


class StructuredLogger:
    """
    JSON-structured logger with correlation IDs + semantic event helpers.

    Parameters
    ----------
    name
        Logger name (typically module / component name).
    level
        Minimum log level (default ``INFO``).
    stream
        Output stream — defaults to ``stdout`` (container-friendly).
    use_structlog
        If True and ``structlog`` is importable, delegate rendering to it
        (richer processors, async-safe context). Falls back to stdlib JSON
        formatter otherwise.
    """

    _configured: set[str] = set()
    _config_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        name: str,
        level: str | int = "INFO",
        stream: Any = None,
        use_structlog: bool = False,
    ) -> None:
        self.name: str = name
        self._logger = logging.getLogger(name)
        if isinstance(level, str):
            level = getattr(logging, level.upper(), logging.INFO)
        self._logger.setLevel(level)
        # Avoid double-handlers when the same name is reused.
        with self._config_lock:
            if name not in self._configured:
                handler = logging.StreamHandler(stream or sys.stdout)
                handler.setFormatter(_JsonFormatter())
                self._logger.addHandler(handler)
                self._logger.propagate = False
                self._configured.add(name)

        # structlog is optional; if available, wire contextvars.
        self._structlog: Any = None
        if use_structlog:
            try:
                import structlog  # type: ignore[import-not-found]

                structlog.configure(
                    processors=[
                        structlog.contextvars.merge_contextvars,
                        structlog.processors.add_log_level,
                        structlog.processors.TimeStamper(fmt="iso"),
                        structlog.processors.JSONRenderer(),
                    ],
                    wrapper_class=structlog.make_filtering_bound_logger(level),
                    cache_logger_on_first_use=True,
                )
                self._structlog = structlog.get_logger(name)
            except ImportError:
                self._structlog = None

    # ── correlation IDs ────────────────────────────────────────────────────
    def set_trace_ids(
        self,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> None:
        """Bind trace/span/correlation IDs to the current context."""
        if trace_id is not None:
            _trace_id_var.set(trace_id)
        if span_id is not None:
            _span_id_var.set(span_id)
        if correlation_id is not None:
            _correlation_id_var.set(correlation_id)

    def clear_trace_ids(self) -> None:
        """Reset all correlation IDs in the current context."""
        _trace_id_var.set(None)
        _span_id_var.set(None)
        _correlation_id_var.set(None)

    @property
    def trace_id(self) -> Optional[str]:
        return _trace_id_var.get()

    @property
    def span_id(self) -> Optional[str]:
        return _span_id_var.get()

    # ── generic emission ───────────────────────────────────────────────────
    def log_event(self, event_name: str, **fields: Any) -> None:
        """
        Emit a semantic event.

        The ``event`` field is the canonical name; everything else is
        arbitrary structured context.  Example::

            log.log_event("order_submitted", symbol="BTCUSDT", qty=0.5)
        """
        payload = {"event": event_name, **_redact(fields)}
        if self._structlog is not None:
            self._structlog.info(event_name, **payload)
        else:
            self._logger.info(event_name, extra=payload)

    def debug(self, msg: str, **fields: Any) -> None:
        self._logger.debug(msg, extra=_redact(fields) or None)

    def info(self, msg: str, **fields: Any) -> None:
        self._logger.info(msg, extra=_redact(fields) or None)

    def warning(self, msg: str, **fields: Any) -> None:
        self._logger.warning(msg, extra=_redact(fields) or None)

    def error(self, msg: str, **fields: Any) -> None:
        self._logger.error(msg, extra=_redact(fields) or None)

    def critical(self, msg: str, **fields: Any) -> None:
        self._logger.critical(msg, extra=_redact(fields) or None)

    def exception(self, msg: str, **fields: Any) -> None:
        self._logger.exception(msg, extra=_redact(fields) or None)

    # ── domain-specific helpers ────────────────────────────────────────────
    def log_trade(
        self,
        signal: Any,
        order: Any,
        fill: Any = None,
        **extra: Any,
    ) -> None:
        """
        Log a trade lifecycle event.

        ``signal``, ``order``, ``fill`` may be dicts or arbitrary objects —
        they're serialised via :func:`_json_default`.
        """
        self.log_event(
            "trade",
            signal=_to_dict(signal),
            order=_to_dict(order),
            fill=_to_dict(fill) if fill is not None else None,
            **extra,
        )

    def log_model_decision(
        self,
        model_id: str,
        prediction: Any,
        explanation: Any = None,
        **extra: Any,
    ) -> None:
        """Log an ML model decision (prediction + optional XAI payload)."""
        self.log_event(
            "model_decision",
            model_id=model_id,
            prediction=_to_dict(prediction),
            explanation=_to_dict(explanation)
            if explanation is not None
            else None,
            **extra,
        )

    def log_risk_event(
        self,
        breaker: str,
        signal: Any = None,
        reason: str = "",
        **extra: Any,
    ) -> None:
        """Log a risk / circuit-breaker event."""
        self.log_event(
            "risk_event",
            breaker=breaker,
            signal=_to_dict(signal) if signal is not None else None,
            reason=reason,
            **extra,
        )

    # ── context manager for scoped correlation IDs ─────────────────────────
    class _ScopeContext:
        """Context manager that resets correlation IDs on exit."""

        def __init__(
            self,
            outer: "StructuredLogger",
            trace_id: Optional[str],
            span_id: Optional[str],
            correlation_id: Optional[str],
        ) -> None:
            self._outer = outer
            self._t = trace_id
            self._s = span_id
            self._c = correlation_id
            self._tokens: list[tuple[Any, Any]] = []

        def __enter__(self) -> "StructuredLogger._ScopeContext":
            if self._t is not None:
                self._tokens.append((_trace_id_var, _trace_id_var.set(self._t)))
            if self._s is not None:
                self._tokens.append((_span_id_var, _span_id_var.set(self._s)))
            if self._c is not None:
                self._tokens.append((_correlation_id_var, _correlation_id_var.set(self._c)))
            return self

        def __exit__(self, *_exc: Any) -> None:
            for var, token in reversed(self._tokens):
                var.reset(token)

    def scope(
        self,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> "StructuredLogger._ScopeContext":
        """Return a context manager that scopes correlation IDs."""
        return self._ScopeContext(self, trace_id, span_id, correlation_id)


def _to_dict(obj: Any) -> Any:
    """Best-effort conversion of an object to a JSON-safe dict."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return _redact(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _redact(obj.to_dict())
        except Exception:  # pragma: no cover — defensive
            pass
    if hasattr(obj, "__dict__"):
        return _redact({k: v for k, v in vars(obj).items() if not k.startswith("_")})
    return _redact(obj)


# Module-level default logger for convenience.
default_logger: StructuredLogger = StructuredLogger("vpofa6_v8")


def get_logger(name: str = "vpofa6_v8") -> StructuredLogger:
    """Return a :class:`StructuredLogger` for *name*."""
    return StructuredLogger(name)


__all__ = ["StructuredLogger", "get_logger", "default_logger", "REDACTED"]
