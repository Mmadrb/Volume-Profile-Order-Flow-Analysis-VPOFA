"""
Prometheus-compatible metrics collector.

Wraps :mod:`prometheus_client` (lazy-imported) and provides a typed,
trading-domain API: counters, gauges, histograms, summaries — pre-wired
for trade, risk, model, latency, and feature-store metrics.

If ``prometheus_client`` is not installed, the collector falls back to
in-process counters that can still be queried programmatically — useful
for tests and local dev.  Either way, ``start_http_server(port)``
exposes ``/metrics`` (real Prometheus exposition when available).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback in-process metric registry (used when prometheus_client is absent).
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _FallbackCounter:
    name: str
    description: str
    labelnames: tuple[str, ...] = ()
    values: dict[tuple[str, ...], float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labelnames)
        with self._lock:
            self.values[key] = self.values.get(key, 0.0) + amount

    def collect(self) -> list[tuple[dict[str, str], float]]:
        with self._lock:
            return [
                ({n: v for n, v in zip(self.labelnames, k)}, val)
                for k, val in self.values.items()
            ]


@dataclass
class _FallbackGauge:
    name: str
    description: str
    labelnames: tuple[str, ...] = ()
    values: dict[tuple[str, ...], float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set(self, value: float, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labelnames)
        with self._lock:
            self.values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labelnames)
        with self._lock:
            self.values[key] = self.values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels: Any) -> None:
        self.inc(-amount, **labels)

    def collect(self) -> list[tuple[dict[str, str], float]]:
        with self._lock:
            return [
                ({n: v for n, v in zip(self.labelnames, k)}, val)
                for k, val in self.values.items()
            ]


@dataclass
class _Bucket:
    """In-process histogram approximation."""

    upper_bounds: tuple[float, ...] = ()
    counts: list[int] = field(default_factory=list)
    sum_: float = 0.0
    count_: int = 0

    def observe(self, value: float) -> None:
        self.sum_ += value
        self.count_ += 1
        for i, ub in enumerate(self.upper_bounds):
            if value <= ub:
                while len(self.counts) < len(self.upper_bounds):
                    self.counts.append(0)
                self.counts[i] += 1
                return
        # Above all buckets -> implicit +Inf bucket


@dataclass
class _FallbackHistogram:
    name: str
    description: str
    labelnames: tuple[str, ...] = ()
    buckets: tuple[float, ...] = ()
    _bucket_sets: dict[tuple[str, ...], _Bucket] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def observe(self, value: float, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labelnames)
        with self._lock:
            b = self._bucket_sets.get(key)
            if b is None:
                b = _Bucket(upper_bounds=self.buckets)
                self._bucket_sets[key] = b
            b.observe(value)

    def collect(self) -> list[tuple[dict[str, str], dict[str, Any]]]:
        with self._lock:
            out: list[tuple[dict[str, str], dict[str, Any]]] = []
            for k, b in self._bucket_sets.items():
                labels = {n: v for n, v in zip(self.labelnames, k)}
                out.append((labels, {
                    "buckets": list(zip(self.buckets, b.counts)),
                    "sum": b.sum_,
                    "count": b.count_,
                }))
            return out


# ─────────────────────────────────────────────────────────────────────────────
# Default latency histogram buckets (seconds).
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
)


class MetricsCollector:
    """
    Centralised metrics collector for VPOFA6 V8.

    All metric accessors are idempotent — repeated calls return the
    same underlying metric object (Prometheus requires this).

    Parameters
    ----------
    namespace
        Prefix applied to every metric name (default ``vpofa6``).
    use_prometheus
        If True (default), lazy-import ``prometheus_client``; if missing,
        fall back to the in-process registry.
    """

    def __init__(
        self,
        namespace: str = "vpofa6",
        use_prometheus: bool = True,
    ) -> None:
        self.namespace: str = namespace
        self._lock: threading.Lock = threading.Lock()
        self._counters: dict[str, Any] = {}
        self._gauges: dict[str, Any] = {}
        self._histograms: dict[str, Any] = {}
        self._summaries: dict[str, Any] = {}
        self._prom: Any = None
        self._http_server: Any = None
        self._http_port: Optional[int] = None
        if use_prometheus:
            try:
                import prometheus_client  # type: ignore[import-not-found]
                self._prom = prometheus_client
            except ImportError:
                logger.info(
                    "prometheus_client not installed — using fallback "
                    "in-process metrics registry."
                )
                self._prom = None

    # ── metric factories ───────────────────────────────────────────────────
    def _counter(self, name: str, description: str, labels: tuple[str, ...] = ()) -> Any:
        with self._lock:
            if name not in self._counters:
                if self._prom is not None:
                    self._counters[name] = self._prom.Counter(
                        f"{self.namespace}_{name}", description, list(labels)
                    )
                else:
                    self._counters[name] = _FallbackCounter(name, description, labels)
            return self._counters[name]

    def _gauge(self, name: str, description: str, labels: tuple[str, ...] = ()) -> Any:
        with self._lock:
            if name not in self._gauges:
                if self._prom is not None:
                    self._gauges[name] = self._prom.Gauge(
                        f"{self.namespace}_{name}", description, list(labels)
                    )
                else:
                    self._gauges[name] = _FallbackGauge(name, description, labels)
            return self._gauges[name]

    def _histogram(
        self,
        name: str,
        description: str,
        labels: tuple[str, ...] = (),
        buckets: Optional[tuple[float, ...]] = None,
    ) -> Any:
        with self._lock:
            if name not in self._histograms:
                if self._prom is not None:
                    self._histograms[name] = self._prom.Histogram(
                        f"{self.namespace}_{name}",
                        description,
                        list(labels),
                        buckets=list(buckets) if buckets else None,
                    )
                else:
                    self._histograms[name] = _FallbackHistogram(
                        name, description, labels,
                        buckets=buckets or DEFAULT_LATENCY_BUCKETS,
                    )
            return self._histograms[name]

    def _summary(self, name: str, description: str, labels: tuple[str, ...] = ()) -> Any:
        with self._lock:
            if name not in self._summaries:
                if self._prom is not None:
                    self._summaries[name] = self._prom.Summary(
                        f"{self.namespace}_{name}", description, list(labels)
                    )
                else:
                    # Summary ≈ histogram in fallback mode
                    self._summaries[name] = _FallbackHistogram(
                        name, description, labels,
                        buckets=DEFAULT_LATENCY_BUCKETS,
                    )
            return self._summaries[name]

    # ── trade metrics ──────────────────────────────────────────────────────
    def record_trade(self, symbol: str, side: str, outcome: str) -> None:
        """Increment ``trades_total`` for the given symbol/side/outcome."""
        c = self._counter("trades_total", "Total trades", ("symbol", "side", "outcome"))
        c.inc(symbol=symbol, side=side, outcome=outcome)

    def record_pnl(self, symbol: str, pnl: float) -> None:
        """Add ``pnl`` to ``pnl_total{symbol}`` (can be negative)."""
        c = self._counter("pnl_total", "Cumulative realised P&L", ("symbol",))
        c.inc(float(pnl), symbol=symbol)

    def record_commission(self, venue: str, commission: float) -> None:
        """Track commission paid per venue."""
        c = self._counter("commission_paid_total", "Commission paid", ("venue",))
        c.inc(float(commission), venue=venue)

    # ── risk metrics ───────────────────────────────────────────────────────
    def set_var(self, portfolio: str, confidence: float, value: float) -> None:
        """Set VaR gauge. ``confidence`` ∈ {0.95, 0.99} picks the metric."""
        if confidence >= 0.99:
            g = self._gauge("var_99", "99% Value at Risk", ("portfolio",))
        else:
            g = self._gauge("var_95", "95% Value at Risk", ("portfolio",))
        g.set(float(value), portfolio=portfolio)

    def set_exposure(self, gross: float, net: float) -> None:
        """Update gross + net exposure gauges."""
        self._gauge("exposure_gross", "Gross exposure").set(float(gross))
        self._gauge("exposure_net", "Net exposure").set(float(net))

    def set_drawdown(self, drawdown: float) -> None:
        """Update current drawdown gauge."""
        self._gauge("drawdown_current", "Current drawdown").set(float(drawdown))

    def record_breaker(self, name: str) -> None:
        """Increment circuit-breaker trigger counter."""
        c = self._counter("breaker_triggered_total", "Circuit breakers triggered", ("name",))
        c.inc(name=name)

    # ── model metrics ──────────────────────────────────────────────────────
    def set_model_ic(self, model_id: str, ic: float) -> None:
        self._gauge("model_ic", "Model information coefficient", ("model_id",)).set(
            float(ic), model_id=model_id
        )

    def set_model_sharpe(self, model_id: str, sharpe: float) -> None:
        self._gauge("model_sharpe", "Model OOS Sharpe", ("model_id",)).set(
            float(sharpe), model_id=model_id
        )

    def record_model_prediction(self, model_id: str) -> None:
        c = self._counter("model_predictions_total", "Model predictions", ("model_id",))
        c.inc(model_id=model_id)

    def set_model_drift_score(self, model_id: str, drift: float) -> None:
        self._gauge("model_drift_score", "Model drift score (PSI)", ("model_id",)).set(
            float(drift), model_id=model_id
        )

    def set_model_age(self, model_id: str, age_hours: float) -> None:
        self._gauge("model_age_hours", "Model age in hours", ("model_id",)).set(
            float(age_hours), model_id=model_id
        )

    # ── latency metrics ────────────────────────────────────────────────────
    def observe_order_ack_latency(self, venue: str, seconds: float) -> None:
        h = self._histogram(
            "order_ack_latency_seconds", "Order acknowledgement latency",
            ("venue",), DEFAULT_LATENCY_BUCKETS,
        )
        h.observe(float(seconds), venue=venue)

    def observe_market_data_latency(self, venue: str, seconds: float) -> None:
        h = self._histogram(
            "market_data_latency_seconds", "Market-data end-to-end latency",
            ("venue",), DEFAULT_LATENCY_BUCKETS,
        )
        h.observe(float(seconds), venue=venue)

    def observe_inference_latency(self, model_id: str, seconds: float) -> None:
        h = self._histogram(
            "inference_latency_seconds", "Model inference latency",
            ("model_id",), DEFAULT_LATENCY_BUCKETS,
        )
        h.observe(float(seconds), model_id=model_id)

    # ── resource / feature-store metrics ───────────────────────────────────
    def observe_feature_store_read(self, seconds: float) -> None:
        h = self._histogram(
            "feature_store_read_seconds", "Feature-store read latency",
            buckets=DEFAULT_LATENCY_BUCKETS,
        )
        h.observe(float(seconds))

    def observe_online_store_get(self, seconds: float) -> None:
        h = self._histogram(
            "online_store_get_seconds", "Online feature-store GET latency",
            buckets=DEFAULT_LATENCY_BUCKETS,
        )
        h.observe(float(seconds))

    # ── HTTP exposition ────────────────────────────────────────────────────
    def start_http_server(self, port: int = 9091) -> None:
        """
        Expose ``/metrics`` on *port* via a background HTTP server.

        No-op (with a debug log) when ``prometheus_client`` is unavailable.
        """
        if self._http_server is not None:
            logger.warning("metrics HTTP server already started on port %s", self._http_port)
            return
        if self._prom is None:
            logger.debug(
                "prometheus_client not installed — metrics HTTP server disabled."
            )
            return
        try:
            self._http_server = self._prom.start_http_server(port)
            self._http_port = port
            logger.info("Prometheus metrics exposed on :%d/metrics", port)
        except OSError as exc:
            logger.error("failed to start metrics HTTP server on port %d: %s", port, exc)

    # ── timeit context manager ─────────────────────────────────────────────
    class _Timer:
        def __init__(self, collector: "MetricsCollector", observer: Any) -> None:
            self._collector = collector
            self._observer = observer
            self._start: float = 0.0

        def __enter__(self) -> "MetricsCollector._Timer":
            self._start = time.perf_counter()
            return self

        def __exit__(self, *_exc: Any) -> None:
            elapsed = time.perf_counter() - self._start
            try:
                self._observer(elapsed)
            except Exception:  # pragma: no cover — defensive
                logger.exception("failed to record latency metric")

    def time_order_ack(self, venue: str) -> "MetricsCollector._Timer":
        return self._Timer(self, lambda s: self.observe_order_ack_latency(venue, s))

    def time_inference(self, model_id: str) -> "MetricsCollector._Timer":
        return self._Timer(self, lambda s: self.observe_inference_latency(model_id, s))

    def time_feature_store_read(self) -> "MetricsCollector._Timer":
        return self._Timer(self, self.observe_feature_store_read)

    # ── snapshot for tests / fallback ──────────────────────────────────────
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot of all current metric values."""
        snap: dict[str, Any] = {"counters": {}, "gauges": {}, "histograms": {}}
        for name, c in self._counters.items():
            snap["counters"][name] = c.collect() if hasattr(c, "collect") else []
        for name, g in self._gauges.items():
            snap["gauges"][name] = g.collect() if hasattr(g, "collect") else []
        for name, h in self._histograms.items():
            snap["histograms"][name] = h.collect() if hasattr(h, "collect") else []
        return snap


__all__ = ["MetricsCollector", "DEFAULT_LATENCY_BUCKETS"]
