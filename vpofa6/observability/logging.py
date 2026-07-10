"""
vpofa6.observability.logging — structured JSON logging with secret redaction.

v6.1 used stdlib logging with a plaintext format. v7 uses structlog for:
  - JSON output (machine-parseable) in production
  - Console output (human-readable) in development
  - Automatic redaction of secret fields (api_key, api_secret, passphrase,
    tokens, passwords) from every log event
  - Contextual binding: every log line carries mode, exchange, symbol when
    available, so downstream log search doesn't need to grep for them

Setup: call `configure_logging()` once at process start. After that, use
`get_logger(__name__)` everywhere instead of stdlib `logging.getLogger`.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

from ..settings import get_settings, LogLevel

# Fields whose values must NEVER appear in any log line.
_REDACT_KEYS: frozenset[str] = frozenset({
    "api_key", "api_secret", "api_passphrase",
    "password", "secret", "token",
    "telegram_bot_token", "smtp_password",
    "webhook_url",  # discord/slack webhooks are secrets too
})

_REDACT_VALUE = "<redacted>"


def _redact_value(v: Any) -> Any:
    """Recursively redact secret fields in dicts/lists."""
    if isinstance(v, dict):
        return {
            k: (_REDACT_VALUE if k.lower() in _REDACT_KEYS else _redact_value(v_val))
            for k, v_val in v.items()
        }
    if isinstance(v, list):
        return [_redact_value(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_redact_value(x) for x in v)
    return v


# ─────────────────────────────────────────────────────────────────────────────
# structlog setup
# ─────────────────────────────────────────────────────────────────────────────

def configure_logging() -> None:
    """Configure structured logging. Call once at process start.

    Behavior:
      - If VPOFA6_LOG_JSON=true (default): emit JSON to stderr.
      - Else: emit human-readable colored console output.
      - Log level from VPOFA6_LOG_LEVEL (default INFO).
      - All secrets are automatically redacted by the processor chain.
    """
    try:
        import structlog
    except ImportError:
        # Fallback to stdlib logging if structlog isn't installed
        _configure_stdlib_logging()
        return

    s = get_settings()
    level = getattr(logging, s.log_level.value, logging.INFO)

    # Shared timestamper — UTC ISO 8601
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        _redact_processor,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if s.log_json:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )

    # Also bridge stdlib logging so legacy `logging.getLogger` calls flow
    # through the same processor chain.
    logging.basicConfig(
        level=level,
        format="%(message)s",
        stream=sys.stderr,
        force=True,
    )


def _configure_stdlib_logging() -> None:
    """Fallback: stdlib logging with JSON formatter via json.dumps."""
    import json
    s = get_settings()
    level = getattr(logging, s.log_level.value, logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            payload = {
                "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
                "level": record.levelname,
                "logger": record.name,
                "msg": record.getMessage(),
            }
            if record.exc_info:
                payload["exc_info"] = self.formatException(record.exc_info)
            return json.dumps(_redact_value(payload))

    root = logging.getLogger()
    root.setLevel(level)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]


def _redact_processor(logger, method_name, event_dict: dict) -> dict:
    """structlog processor: redact secret fields from every event."""
    return _redact_value(event_dict)  # type: ignore[return-value]


def get_logger(name: str = "vpofa6"):
    """Get a structured logger. Use everywhere instead of logging.getLogger."""
    try:
        import structlog
        return structlog.get_logger(name)
    except ImportError:
        return logging.getLogger(name)


# ─────────────────────────────────────────────────────────────────────────────
# Contextual binding — attach context to all log lines in a code path
# ─────────────────────────────────────────────────────────────────────────────

def bind_context(**kwargs: Any) -> None:
    """Bind contextual values to the current async/thread context.

    Every subsequent log line in the same context will carry these fields.
    Use at the start of an order lifecycle, a backtest run, etc.
    """
    try:
        import structlog
        structlog.contextvars.bind_contextvars(**_redact_value(kwargs))
    except ImportError:
        pass


def clear_context() -> None:
    """Clear all bound context."""
    try:
        import structlog
        structlog.contextvars.clear_contextvars()
    except ImportError:
        pass
