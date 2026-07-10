"""
Grafana dashboard JSON generator — five pre-provisioned dashboards.

Each ``build_*_dashboard`` returns a complete Grafana dashboard JSON
(dict).  The dashboards are written under
``deploy/docker/grafana/provisioning/dashboards/`` and loaded
automatically on container startup — no manual import required.

Dashboards:
  - trading        — P&L, drawdown, exposure, VaR/ES, breakers, latency.
  - model          — IC, drift, prediction latency, model age.
  - infrastructure — CPU/mem/net/disk per container, request + error rates.
  - data           — feature freshness, missing features, drift per feature.
  - risk           — VaR/ES over time, stress tests, concentration, correlation.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


def _panel(
    panel_id: int,
    title: str,
    expr: str,
    panel_type: str = "timeseries",
    x: int = 0,
    y: int = 0,
    w: int = 12,
    h: int = 8,
    unit: str = "short",
    legend: str = "{{instance}}",
    description: str = "",
) -> dict[str, Any]:
    """Build a single Grafana panel dict (Prometheus data source)."""
    return {
        "id": panel_id,
        "type": panel_type,
        "title": title,
        "description": description,
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [
            {
                "refId": "A",
                "expr": expr,
                "legendFormat": legend,
                "datasource": {"type": "prometheus", "uid": "prometheus"},
            }
        ],
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {"drawStyle": "line", "lineInterpolation": "linear"},
            },
            "overrides": [],
        },
        "options": {
            "legend": {"displayMode": "table", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "none"},
        },
    }


def _base_dashboard(
    uid: str, title: str, tags: list[str], panels: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build the dashboard envelope shared by every dashboard."""
    return {
        "uid": uid,
        "title": title,
        "tags": ["VPOFA6", "V8", *tags],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "30s",
        "time": {"from": "now-6h", "to": "now"},
        "timepicker": {"refresh_intervals": ["5s", "10s", "30s", "1m", "5m"]},
        "panels": panels,
        "templating": {
            "list": [
                {
                    "name": "datasource",
                    "type": "datasource",
                    "query": "prometheus",
                    "current": {"text": "Prometheus", "value": "prometheus"},
                }
            ]
        },
        "annotations": {
            "list": [
                {
                    "builtIn": 1,
                    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                    "enable": True,
                    "hide": True,
                    "iconColor": "rgba(0, 211, 255, 1)",
                    "name": "Annotations & Alerts",
                    "type": "dashboard",
                }
            ]
        },
    }


class DashboardBuilder:
    """Generate the five pre-provisioned Grafana dashboards."""

    # ── trading dashboard ──────────────────────────────────────────────────
    def build_trading_dashboard(self) -> dict[str, Any]:
        panels: list[dict[str, Any]] = [
            _panel(1, "Cumulative P&L (USD)", "sum(vpofa6_pnl_total)",
                   x=0, y=0, w=12, h=8, unit="currencyusd",
                   legend="{{symbol}}", description="Realised P&L per symbol"),
            _panel(2, "Trade Count by Outcome",
                   'sum by (outcome) (rate(vpofa6_trades_total[5m]))',
                   panel_type="bargauge", x=12, y=0, w=12, h=8,
                   legend="{{outcome}}", description="Win/loss/break-even counts"),
            _panel(3, "Daily P&L", "sum by (day) (vpofa6_pnl_total)",
                   panel_type="barchart", x=0, y=8, w=12, h=8, unit="currencyusd",
                   description="P&L bucketed by day"),
            _panel(4, "Current Drawdown",
                   "vpofa6_drawdown_current", x=12, y=8, w=6, h=8, unit="percentunit",
                   description="Peak-to-trough drawdown"),
            _panel(5, "Exposure (Gross + Net)",
                   "vpofa6_exposure_gross\nvpofa6_exposure_net",
                   x=18, y=8, w=6, h=8, unit="short",
                   description="Portfolio gross + net exposure"),
            _panel(6, "VaR 95% / 99%",
                   "vpofa6_var_95\nvpofa6_var_99", x=0, y=16, w=12, h=6,
                   unit="percentunit", legend="{{portfolio}}",
                   description="Value at Risk"),
            _panel(7, "Circuit Breaker Triggers (1h)",
                   'sum by (name) (increase(vpofa6_breaker_triggered_total[1h]))',
                   panel_type="stat", x=12, y=16, w=12, h=6,
                   legend="{{name}}", description="Breakers triggered in last hour"),
            _panel(8, "Order Ack Latency p99",
                   'histogram_quantile(0.99, sum by (le, venue) (rate(vpofa6_order_ack_latency_seconds_bucket[5m])))',
                   x=0, y=22, w=24, h=8, unit="s",
                   legend="{{venue}} p99",
                   description="Per-venue order acknowledgement latency"),
        ]
        return _base_dashboard(
            "vpofa6-trading", "VPOFA6 V8 — Trading Operations",
            ["trading"], panels,
        )

    # ── model dashboard ────────────────────────────────────────────────────
    def build_model_dashboard(self) -> dict[str, Any]:
        panels: list[dict[str, Any]] = [
            _panel(1, "Model Information Coefficient",
                   "vpofa6_model_ic", x=0, y=0, w=12, h=8,
                   legend="{{model_id}}", description="Live IC per model"),
            _panel(2, "Model Drift Score (PSI)",
                   "vpofa6_model_drift_score", x=12, y=0, w=12, h=8,
                   legend="{{model_id}}", description="PSI > 0.20 triggers retrain"),
            _panel(3, "Model OOS Sharpe",
                   "vpofa6_model_sharpe", x=0, y=8, w=12, h=8,
                   legend="{{model_id}}"),
            _panel(4, "Model Age (hours)",
                   "vpofa6_model_age_hours", x=12, y=8, w=12, h=8,
                   legend="{{model_id}}", description="Models > 168h are stale"),
            _panel(5, "Predictions per Minute",
                   'sum by (model_id) (rate(vpofa6_model_predictions_total[1m]))',
                   x=0, y=16, w=12, h=8, legend="{{model_id}}"),
            _panel(6, "Inference Latency p95",
                   'histogram_quantile(0.95, sum by (le, model_id) (rate(vpofa6_inference_latency_seconds_bucket[5m])))',
                   x=12, y=16, w=12, h=8, unit="s", legend="{{model_id}} p95"),
        ]
        return _base_dashboard(
            "vpofa6-models", "VPOFA6 V8 — Model Health",
            ["models", "ml"], panels,
        )

    # ── infrastructure dashboard ───────────────────────────────────────────
    def build_infrastructure_dashboard(self) -> dict[str, Any]:
        panels: list[dict[str, Any]] = [
            _panel(1, "Container CPU Usage",
                   'sum by (container) (rate(container_cpu_usage_seconds_total[5m]))',
                   x=0, y=0, w=12, h=8, unit="s", legend="{{container}}"),
            _panel(2, "Container Memory Usage",
                   "container_memory_usage_bytes",
                   x=12, y=0, w=12, h=8, unit="bytes", legend="{{container}}"),
            _panel(3, "Network I/O (RX)",
                   'sum by (container) (rate(container_network_receive_bytes_total[5m]))',
                   x=0, y=8, w=12, h=8, unit="Bps", legend="{{container}}"),
            _panel(4, "Network I/O (TX)",
                   'sum by (container) (rate(container_network_transmit_bytes_total[5m]))',
                   x=12, y=8, w=12, h=8, unit="Bps", legend="{{container}}"),
            _panel(5, "Disk Usage",
                   'sum by (device) (1 - node_filesystem_avail_bytes / node_filesystem_size_bytes)',
                   panel_type="gauge", x=0, y=16, w=8, h=8, unit="percentunit",
                   legend="{{device}}"),
            _panel(6, "API Request Rate",
                   'sum by (status) (rate(http_requests_total[5m]))',
                   x=8, y=16, w=8, h=8, unit="reqps", legend="{{status}}"),
            _panel(7, "API Error Rate (5xx)",
                   'sum(rate(http_requests_total{status=~"5.."}[5m]))',
                   x=16, y=16, w=8, h=8, unit="reqps",
                   legend="5xx errors",
                   description="Should be near zero — investigate spikes"),
        ]
        return _base_dashboard(
            "vpofa6-infra", "VPOFA6 V8 — Infrastructure",
            ["infrastructure", "ops"], panels,
        )

    # ── data dashboard ─────────────────────────────────────────────────────
    def build_data_dashboard(self) -> dict[str, Any]:
        panels: list[dict[str, Any]] = [
            _panel(1, "Feature Freshness (age seconds)",
                   "vpofa6_feature_age_seconds", x=0, y=0, w=12, h=8,
                   unit="s", legend="{{feature}}",
                   description="Age of last feature write per feature"),
            _panel(2, "Missing Features Count",
                   "vpofa6_missing_features_total", x=12, y=0, w=12, h=8,
                   legend="{{feature_group}}"),
            _panel(3, "Per-Feature Drift Score",
                   "vpofa6_feature_drift_score", x=0, y=8, w=24, h=8,
                   legend="{{feature}}", description="PSI per feature"),
            _panel(4, "Online Store GET Latency p99",
                   'histogram_quantile(0.99, sum by (le) (rate(vpofa6_online_store_get_seconds_bucket[5m])))',
                   x=0, y=16, w=12, h=8, unit="s"),
            _panel(5, "Feature-Store Read Latency p99",
                   'histogram_quantile(0.99, sum by (le) (rate(vpofa6_feature_store_read_seconds_bucket[5m])))',
                   x=12, y=16, w=12, h=8, unit="s"),
            _panel(6, "Materialization Lag (seconds)",
                   "vpofa6_materialization_lag_seconds", x=0, y=24, w=24, h=6,
                   unit="s", description="How far behind materializer is"),
        ]
        return _base_dashboard(
            "vpofa6-data", "VPOFA6 V8 — Data Quality",
            ["data", "features"], panels,
        )

    # ── risk dashboard ─────────────────────────────────────────────────────
    def build_risk_dashboard(self) -> dict[str, Any]:
        panels: list[dict[str, Any]] = [
            _panel(1, "VaR Over Time",
                   "vpofa6_var_95\nvpofa6_var_99",
                   x=0, y=0, w=24, h=8, unit="percentunit",
                   legend="{{portfolio}}"),
            _panel(2, "Expected Shortfall",
                   "vpofa6_es_95\nvpofa6_es_99",
                   x=0, y=8, w=12, h=8, unit="percentunit",
                   legend="{{portfolio}}"),
            _panel(3, "Stress Test Results",
                   "vpofa6_stress_test_loss",
                   panel_type="barchart", x=12, y=8, w=12, h=8, unit="currencyusd",
                   legend="{{scenario}}",
                   description="Loss per stress scenario"),
            _panel(4, "Position Concentration",
                   "vpofa6_position_concentration_pct",
                   panel_type="piechart", x=0, y=16, w=12, h=8, unit="percentunit",
                   legend="{{symbol}}"),
            _panel(5, "Correlation Matrix",
                   "vpofa6_correlation",
                   panel_type="heatmap", x=12, y=16, w=12, h=8,
                   legend="{{pair}}"),
            _panel(6, "Circuit Breakers Active",
                   'sum by (name) (vpofa6_breaker_triggered_total > 0)',
                   panel_type="stat", x=0, y=24, w=24, h=6,
                   legend="{{name}}"),
        ]
        return _base_dashboard(
            "vpofa6-risk", "VPOFA6 V8 — Risk Monitoring",
            ["risk", "var"], panels,
        )

    # ── write all dashboards ───────────────────────────────────────────────
    def build_all(self) -> dict[str, dict[str, Any]]:
        """Return all five dashboards keyed by filename (without extension)."""
        return {
            "trading": self.build_trading_dashboard(),
            "models": self.build_model_dashboard(),
            "infrastructure": self.build_infrastructure_dashboard(),
            "data": self.build_data_dashboard(),
            "risk": self.build_risk_dashboard(),
        }


__all__ = ["DashboardBuilder"]
