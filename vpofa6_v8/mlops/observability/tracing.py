"""
Distributed tracing via OpenTelemetry (lazy-imported).

Provides a lightweight ``Tracer`` abstraction with context propagation
via correlation IDs.  When ``opentelemetry`` is not installed, spans
become no-op context managers that still set ``trace_id``/``span_id`` in
the :mod:`contextvars` used by :mod:`structured_logging` — so structured
logs continue to be correlated even without a real tracing backend.

Usage::

    from vpofa6_v8.mlops.observability import Tracer

    tracer = Tracer("vpofa6.trading")
    with tracer.start_span("place_order", symbol="BTCUSDT") as span:
        span.set_attribute("venue", "binance")
        span.add_event("submitted", latency_ms=12)
        # ... do work ...
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import secrets
import threading
import time
import uuid
from typing import Any, Iterator, Optional

from vpofa6_v8.mlops.observability.structured_logging import (
    _correlation_id_var,
    _span_id_var,
    _trace_id_var,
)

logger = logging.getLogger(__name__)


def _new_id(prefix: str = "") -> str:
    """Generate a short hex ID suitable for trace/span correlation."""
    return prefix + secrets.token_hex(8)


# ─────────────────────────────────────────────────────────────────────────────
# Span context — works whether or not OpenTelemetry is installed.
# ─────────────────────────────────────────────────────────────────────────────

class SpanContext:
    """
    Lightweight span context that doubles as a context manager.

    When OpenTelemetry is available, attributes / events / exceptions are
    forwarded to the real OTel span.  Otherwise they're accumulated in a
    local dict (useful for tests + still written to logs via trace_id).
    """

    def __init__(
        self,
        name: str,
        trace_id: str,
        span_id: str,
        otel_span: Any = None,
        parent_correlation_id: Optional[str] = None,
    ) -> None:
        self.name: str = name
        self.trace_id: str = trace_id
        self.span_id: str = span_id
        self.otel_span: Any = otel_span
        self.parent_correlation_id: Optional[str] = parent_correlation_id
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.exceptions: list[BaseException] = []
        self.start_time: float = time.perf_counter()
        self.end_time: Optional[float] = None
        self._tokens: list[tuple[Any, Any]] = []
        self._ended: bool = False

    # ── OTel passthroughs ──────────────────────────────────────────────────
    def set_attribute(self, key: str, value: Any) -> None:
        """Set an attribute on the span."""
        self.attributes[key] = value
        if self.otel_span is not None:
            try:
                self.otel_span.set_attribute(key, value)
            except Exception:  # pragma: no cover — defensive
                logger.debug("failed to set OTel attribute %s", key, exc_info=True)

    def add_event(self, name: str, **attributes: Any) -> None:
        """Record an event (timestamped) on the span."""
        event = {
            "name": name,
            "timestamp": time.time(),
            "attributes": attributes,
        }
        self.events.append(event)
        if self.otel_span is not None:
            try:
                self.otel_span.add_event(name, attributes=attributes)
            except Exception:  # pragma: no cover — defensive
                logger.debug("failed to add OTel event %s", name, exc_info=True)

    def record_exception(self, exc: BaseException) -> None:
        """Record an exception on the span."""
        self.exceptions.append(exc)
        if self.otel_span is not None:
            try:
                self.otel_span.record_exception(exc)
                self.otel_span.set_status(
                    self.otel_span.__class__.__module__.startswith("opentelemetry")
                    and _otel_status_error()
                    or None
                )
            except Exception:  # pragma: no cover — defensive
                logger.debug("failed to record OTel exception", exc_info=True)

    def end(self) -> None:
        """End the span and reset correlation-ID contextvars."""
        if self._ended:
            return
        self._ended = True
        self.end_time = time.perf_counter()
        if self.otel_span is not None:
            try:
                self.otel_span.end()
            except Exception:  # pragma: no cover
                pass
        # Restore previous contextvar values
        for var, token in reversed(self._tokens):
            try:
                var.reset(token)
            except Exception:  # pragma: no cover
                pass
        self._tokens.clear()

    # ── context-manager protocol ───────────────────────────────────────────
    def __enter__(self) -> "SpanContext":
        self._tokens.append((_trace_id_var, _trace_id_var.set(self.trace_id)))
        self._tokens.append((_span_id_var, _span_id_var.set(self.span_id)))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_val is not None and isinstance(exc_val, BaseException):
            self.record_exception(exc_val)
        self.end()
        return None  # do not suppress

    @property
    def duration_seconds(self) -> float:
        """Span duration in seconds (0 if not yet ended)."""
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "correlation_id": self.parent_correlation_id,
            "attributes": self.attributes,
            "events": self.events,
            "duration_seconds": self.duration_seconds,
            "exception_count": len(self.exceptions),
        }


def _otel_status_error() -> Any:
    """Best-effort import of OTel Status.error code."""
    try:
        from opentelemetry.trace import Status, StatusCode  # type: ignore[import-not-found]
        return Status(StatusCode.ERROR)
    except ImportError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Tracer
# ─────────────────────────────────────────────────────────────────────────────

class Tracer:
    """
    Distributed tracer with OpenTelemetry backend (optional).

    Parameters
    ----------
    service_name
        Logical service name reported to the tracing backend.
    endpoint
        OTLP exporter endpoint (e.g. ``http://jaeger:4317``). If None,
    auto_trace
        When True, several V8 hot paths are auto-instrumented (see
        :meth:`auto_trace`).  Default False — instrumentation is opt-in.
    """

    def __init__(
        self,
        service_name: str = "vpofa6-v8",
        endpoint: Optional[str] = None,
        auto_trace: bool = False,
    ) -> None:
        self.service_name: str = service_name
        self.endpoint: Optional[str] = endpoint
        self._otel_tracer: Any = None
        self._otel_provider: Any = None
        self._lock: threading.Lock = threading.Lock()
        self._init_otel()
        if auto_trace:
            self.auto_trace()

    def _init_otel(self) -> None:
        """Lazy-init OpenTelemetry tracer + OTLP exporter."""
        try:
            from opentelemetry import trace  # type: ignore[import-not-found]
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
            from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
            from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore[import-not-found]
        except ImportError:
            logger.debug(
                "opentelemetry not installed — using no-op tracer. "
                "Install 'opentelemetry-sdk' + 'opentelemetry-exporter-otlp' "
                "to enable distributed tracing."
            )
            return

        resource = Resource.create({"service.name": self.service_name})
        provider = TracerProvider(resource=resource)
        if self.endpoint:
            exporter = OTLPSpanExporter(endpoint=self.endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        self._otel_provider = provider
        self._otel_tracer = trace.get_tracer(self.service_name)
        logger.info("OpenTelemetry tracer initialised (service=%s, endpoint=%s)",
                    self.service_name, self.endpoint or "<disabled>")

    # ── span factory ───────────────────────────────────────────────────────
    def start_span(self, name: str, **attributes: Any) -> SpanContext:
        """
        Start a new span.

        Returns a :class:`SpanContext` that can be used as a context
        manager::

            with tracer.start_span("place_order", venue="binance") as span:
                span.add_event("ack_received", latency_ms=12)
        """
        trace_id = _trace_id_var.get() or _new_id()
        span_id = _new_id()
        parent_correlation_id = _correlation_id_var.get()

        otel_span = None
        otel_cm = None
        if self._otel_tracer is not None:
            try:
                otel_cm = self._otel_tracer.start_as_current_span(name)
                otel_span = otel_cm.__enter__()
            except Exception:  # pragma: no cover — defensive
                otel_span = None
                otel_cm = None

        ctx = SpanContext(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            otel_span=otel_span,
            parent_correlation_id=parent_correlation_id,
        )
        if attributes:
            for k, v in attributes.items():
                ctx.set_attribute(k, v)

        # If we have an OTel context manager, we need to wrap the user's
        # span exit to also exit the OTel CM. We do this by patching end().
        if otel_cm is not None:
            original_end = ctx.end

            def patched_end() -> None:
                try:
                    otel_cm.__exit__(None, None, None)
                except Exception:  # pragma: no cover
                    pass
                original_end()

            ctx.end = patched_end  # type: ignore[method-assign]

        return ctx

    # ── convenience: scoped spans without `with` ───────────────────────────
    @contextlib.contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[SpanContext]:
        """Context-manager form of :meth:`start_span`."""
        ctx = self.start_span(name, **attributes)
        try:
            with ctx:
                yield ctx
        finally:
            if not ctx._ended:
                ctx.end()

    # ── correlation-ID propagation ─────────────────────────────────────────
    def set_correlation_id(self, correlation_id: str) -> None:
        """Set the correlation ID for the current context."""
        _correlation_id_var.set(correlation_id)

    def new_correlation_id(self) -> str:
        """Generate + set a fresh correlation ID."""
        cid = str(uuid.uuid4())
        self.set_correlation_id(cid)
        return cid

    @property
    def correlation_id(self) -> Optional[str]:
        return _correlation_id_var.get()

    # ── auto-instrumentation of V8 hot paths ────────────────────────────────
    def auto_trace(self) -> None:
        """
        Auto-wrap V8 hot-path callables (best-effort, opt-in).

        Specifically wraps:
          * ``vpofa6_v8.execution.engine.execution_engine.ExecutionEngine.place_order``
          * ``vpofa6_v8.ml.models.base.TimeSeriesModel.predict``
          * ``vpofa6_v8.feature_store.store.FeatureStore.get_features``
          * ``vpofa6_v8.risk.engine.RiskEngine.check_pre_trade``

        Wrapping is idempotent and silently skipped if the target module
        is not importable.
        """
        targets = [
            ("vpofa6_v8.execution.engine.execution_engine", "ExecutionEngine", "place_order"),
            ("vpofa6_v8.ml.models.base", "TimeSeriesModel", "predict"),
            ("vpofa6_v8.feature_store.store", "FeatureStore", "get_features"),
            ("vpofa6_v8.risk.engine", "RiskEngine", "check_pre_trade"),
        ]
        wrapped = 0
        for mod_path, cls_name, method_name in targets:
            try:
                import importlib

                mod = importlib.import_module(mod_path)
                cls = getattr(mod, cls_name, None)
                if cls is None or not hasattr(cls, method_name):
                    continue
                original = getattr(cls, method_name)
                if getattr(original, "__vpofa6_traced__", False):
                    continue  # idempotent

                tracer = self

                def make_wrapper(fn: Any, name: str) -> Any:
                    def wrapper(self_inner: Any, *args: Any, **kwargs: Any) -> Any:
                        with tracer.span(name, **_extract_trace_attrs(args, kwargs)):
                            return fn(self_inner, *args, **kwargs)
                    wrapper.__vpofa6_traced__ = True  # type: ignore[attr-defined]
                    wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
                    return wrapper

                setattr(cls, method_name, make_wrapper(original, f"{cls_name}.{method_name}"))
                wrapped += 1
            except Exception:  # pragma: no cover — auto-instrumentation is best-effort
                logger.debug("auto-trace failed for %s.%s", cls_name, method_name, exc_info=True)
        logger.info("auto-trace: wrapped %d/%d hot-path methods", wrapped, len(targets))


def _extract_trace_attrs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pull a few safe kwargs into span attributes (no secrets)."""
    safe = ("symbol", "venue", "model_id", "side", "qty", "order_type")
    return {k: kwargs[k] for k in safe if k in kwargs}


__all__ = ["Tracer", "SpanContext"]
