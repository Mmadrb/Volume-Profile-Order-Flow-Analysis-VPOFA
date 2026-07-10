"""
vpofa6.observability.metrics — Prometheus-style metrics (counter/gauge/histogram).

This module defines the metric primitives the rest of the system updates.
The actual Prometheus exporter is intentionally NOT a hard dependency —
the metrics live in process memory and are exposed via `/metrics` only
when VPOFA6_METRICS_ENABLED=true.

Metrics tracked:
  - vpofa6_equity_usd               (gauge)     current account equity
  - vpofa6_open_exposure_frac       (gauge)     gross exposure / equity
  - vpofa6_net_bias                 (gauge)     (longs - shorts) / gross
  - vpofa6_daily_pnl_frac           (gauge)     today's realized PnL / equity
  - vpofa6_drawdown_pct             (gauge)     current drawdown from peak
  - vpofa6_signals_rejected_total   (counter)   rejected by risk gates
  - vpofa6_signals_approved_total   (counter)   approved by risk gates
  - vpofa6_orders_submitted_total   (counter)   submitted to exchange
  - vpofa6_orders_filled_total      (counter)   filled (paper or live)
  - vpofa6_orders_rejected_total    (counter)   rejected by exchange
  - vpofa6_stale_data_events_total  (counter)
  - vpofa6_exchange_errors_total    (counter)   per-exchange
  - vpofa6_reconciliation_mismatches_total (counter)
  - vpofa6_kill_switch_active       (gauge)     0 or 1
  - vpofa6_order_latency_seconds    (histogram) submit → accept
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Counter:
    """Monotonically increasing counter."""
    name: str
    help: str
    _value: float = 0.0
    _labels: dict[tuple, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        with self._lock:
            if labels:
                key = tuple(sorted(labels.items()))
                self._labels[key] = self._labels.get(key, 0.0) + amount
            else:
                self._value += amount

    @property
    def value(self) -> float:
        return self._value

    def labeled_values(self) -> dict[tuple, float]:
        return dict(self._labels)


@dataclass
class Gauge:
    """Point-in-time gauge."""
    name: str
    help: str
    _value: float = 0.0
    _labels: dict[tuple, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set(self, value: float, **labels: Any) -> None:
        with self._lock:
            if labels:
                key = tuple(sorted(labels.items()))
                self._labels[key] = value
            else:
                self._value = value

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        with self._lock:
            if labels:
                key = tuple(sorted(labels.items()))
                self._labels[key] = self._labels.get(key, 0.0) + amount
            else:
                self._value += amount

    def dec(self, amount: float = 1.0, **labels: Any) -> None:
        self.inc(-amount, **labels)

    @property
    def value(self) -> float:
        return self._value


@dataclass
class Histogram:
    """Latency histogram with fixed buckets."""
    name: str
    help: str
    buckets: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
    _counts: list[int] = field(default_factory=list)
    _sum: float = 0.0
    _n: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        with self._lock:
            self._sum += value
            self._n += 1
            for i, b in enumerate(self.buckets):
                if value <= b:
                    self._counts[i] += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "count": self._n,
                "sum": self._sum,
                "buckets": dict(zip(self.buckets, self._counts)),
                "avg": self._sum / self._n if self._n else 0.0,
            }


# ─────────────────────────────────────────────────────────────────────────────
# Registry — all metrics
# ─────────────────────────────────────────────────────────────────────────────

class MetricsRegistry:
    """In-memory metrics registry. Exports Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}

        # Pre-register the standard vpofa6 metrics
        self._register_standard()

    def _register_standard(self) -> None:
        # Gauges
        self._gauges["vpofa6_equity_usd"] = Gauge(
            "vpofa6_equity_usd", "Current account equity in USD")
        self._gauges["vpofa6_open_exposure_frac"] = Gauge(
            "vpofa6_open_exposure_frac", "Gross exposure / equity")
        self._gauges["vpofa6_net_bias"] = Gauge(
            "vpofa6_net_bias", "(longs - shorts) / gross")
        self._gauges["vpofa6_daily_pnl_frac"] = Gauge(
            "vpofa6_daily_pnl_frac", "Today's realized PnL / equity")
        self._gauges["vpofa6_drawdown_pct"] = Gauge(
            "vpofa6_drawdown_pct", "Current drawdown from peak %")
        self._gauges["vpofa6_kill_switch_active"] = Gauge(
            "vpofa6_kill_switch_active", "1 if kill switch is active, else 0")
        self._gauges["vpofa6_open_positions"] = Gauge(
            "vpofa6_open_positions", "Number of open positions")
        self._gauges["vpofa6_unhealthy_symbols"] = Gauge(
            "vpofa6_unhealthy_symbols", "Symbols with stale market data")

        # Counters
        self._counters["vpofa6_signals_rejected_total"] = Counter(
            "vpofa6_signals_rejected_total", "Signals rejected by risk gates")
        self._counters["vpofa6_signals_approved_total"] = Counter(
            "vpofa6_signals_approved_total", "Signals approved by risk gates")
        self._counters["vpofa6_orders_submitted_total"] = Counter(
            "vpofa6_orders_submitted_total", "Orders submitted to exchange")
        self._counters["vpofa6_orders_filled_total"] = Counter(
            "vpofa6_orders_filled_total", "Orders filled (paper or live)")
        self._counters["vpofa6_orders_rejected_total"] = Counter(
            "vpofa6_orders_rejected_total", "Orders rejected by exchange")
        self._counters["vpofa6_stale_data_events_total"] = Counter(
            "vpofa6_stale_data_events_total", "Stale data events detected")
        self._counters["vpofa6_exchange_errors_total"] = Counter(
            "vpofa6_exchange_errors_total", "Exchange API errors", )
        self._counters["vpofa6_reconciliation_mismatches_total"] = Counter(
            "vpofa6_reconciliation_mismatches_total", "Ledger-exchange reconciliation mismatches")

        # Histograms
        self._histograms["vpofa6_order_latency_seconds"] = Histogram(
            "vpofa6_order_latency_seconds", "Order submit → accept latency")

    @property
    def counters(self) -> dict[str, Counter]:
        return self._counters

    @property
    def gauges(self) -> dict[str, Gauge]:
        return self._gauges

    @property
    def histograms(self) -> dict[str, Histogram]:
        return self._histograms

    def counter(self, name: str) -> Counter:
        return self._counters[name]

    def gauge(self, name: str) -> Gauge:
        return self._gauges[name]

    def histogram(self, name: str) -> Histogram:
        return self._histograms[name]

    def to_prometheus_text(self) -> str:
        """Export all metrics in Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            for g in self._gauges.values():
                lines.append(f"# HELP {g.name} {g.help}")
                lines.append(f"# TYPE {g.name} gauge")
                lines.append(f"{g.name} {g.value}")
                for labels, val in g._labels.items():
                    label_str = ",".join(f'{k}="{v}"' for k, v in labels)
                    lines.append(f"{g.name}{{{label_str}}} {val}")
            for c in self._counters.values():
                lines.append(f"# HELP {c.name} {c.help}")
                lines.append(f"# TYPE {c.name} counter")
                lines.append(f"{c.name} {c.value}")
                for labels, val in c._labels.items():
                    label_str = ",".join(f'{k}="{v}"' for k, v in labels)
                    lines.append(f"{c.name}{{{label_str}}} {val}")
            for h in self._histograms.values():
                lines.append(f"# HELP {h.name} {h.help}")
                lines.append(f"# TYPE {h.name} histogram")
                s = h.summary()
                for b, n in s["buckets"].items():
                    lines.append(f'{h.name}_bucket{{le="{b}"}} {n}')
                lines.append(f"{h.name}_sum {s['sum']}")
                lines.append(f"{h.name}_count {s['count']}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict (for the monitor --json output)."""
        out: dict[str, Any] = {"gauges": {}, "counters": {}, "histograms": {}}
        with self._lock:
            for name, g in self._gauges.items():
                out["gauges"][name] = {"value": g.value, "help": g.help}
            for name, c in self._counters.items():
                out["counters"][name] = {"value": c.value, "help": c.help}
            for name, h in self._histograms.items():
                out["histograms"][name] = h.summary()
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Singleton access
# ─────────────────────────────────────────────────────────────────────────────

_registry: MetricsRegistry | None = None


def get_metrics() -> MetricsRegistry:
    global _registry
    if _registry is None:
        _registry = MetricsRegistry()
    return _registry


def reset_metrics() -> None:
    """Reset the registry (test helper)."""
    global _registry
    _registry = MetricsRegistry()
