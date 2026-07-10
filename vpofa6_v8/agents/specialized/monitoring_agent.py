"""
Monitoring Agent.

Responsibilities:
  - Receive fills + market state.
  - Watch for: data drift, concept drift, performance degradation, latency
    spikes, broker issues.
  - Emit alerts + drift signals (consumed by the DriftEngine for retraining
    decisions).

This agent is the orchestrator's "eyes": it closes the feedback loop from
post-trade outcomes back to feature engineering / model selection.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class MonitoringReport:
    """Output of the Monitoring agent."""

    alerts: list[dict[str, Any]] = field(default_factory=list)
    drift_signals: list[dict[str, Any]] = field(default_factory=list)
    latency_metrics: dict[str, float] = field(default_factory=dict)
    performance_metrics: dict[str, float] = field(default_factory=dict)
    broker_status: dict[str, str] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "alerts": self.alerts,
            "drift_signals": self.drift_signals,
            "latency_metrics": self.latency_metrics,
            "performance_metrics": self.performance_metrics,
            "broker_status": self.broker_status,
            "rationale": self.rationale,
        }


class MonitoringAgent(BaseAgent):
    """
    Watches fills + market state, emits alerts + drift signals.

    Inputs:
        - message_type="fills", content={"fills": [{"symbol","qty","price","ts"}, ...]}
        - message_type="market_state", content={"prices","volumes","venues","latency_ms"}
        - message_type="model_predictions", content={"predictions": [...], "labels": [...]}
        - message_type="performance", content={"rolling_ic","rolling_sharpe",...}
    Outputs:
        - message_type="monitoring_report", content=report.to_dict()
    """

    def __init__(self, name: str = "monitoring", config: Any = None,
                 latency_warn_ms: float = 200.0,
                 latency_critical_ms: float = 500.0,
                 rolling_ic_window: int = 100,
                 rolling_sharpe_window: int = 252,
                 ic_drift_threshold: float = 0.5,
                 sharpe_drift_threshold: float = 0.5,
                 max_consecutive_losses: int = 8) -> None:
        super().__init__(name=name, config=config)
        self.latency_warn_ms = latency_warn_ms
        self.latency_critical_ms = latency_critical_ms
        self.rolling_ic_window = rolling_ic_window
        self.rolling_sharpe_window = rolling_sharpe_window
        self.ic_drift_threshold = ic_drift_threshold
        self.sharpe_drift_threshold = sharpe_drift_threshold
        self.max_consecutive_losses = max_consecutive_losses

        self._recent_returns: deque[float] = deque(maxlen=self.rolling_sharpe_window)
        self._recent_ic: deque[float] = deque(maxlen=self.rolling_ic_window)
        self._recent_latencies: deque[float] = deque(maxlen=200)
        self._consecutive_losses: int = 0
        self._baseline_ic: Optional[float] = None
        self._baseline_sharpe: Optional[float] = None

    def _check_latency(self, latencies: list[float]) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        if not latencies:
            return alerts
        p50 = sorted(latencies)[len(latencies) // 2]
        p99 = sorted(latencies)[int(len(latencies) * 0.99)] if len(latencies) > 1 else latencies[0]
        if p99 > self.latency_critical_ms:
            alerts.append({
                "severity": "critical",
                "type": "latency",
                "msg": f"p99 latency {p99:.1f}ms > {self.latency_critical_ms}ms",
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        elif p50 > self.latency_warn_ms:
            alerts.append({
                "severity": "warning",
                "type": "latency",
                "msg": f"p50 latency {p50:.1f}ms > {self.latency_warn_ms}ms",
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        return alerts

    def _check_performance(self, perf: dict[str, Any]) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        rolling_ic = float(perf.get("rolling_ic", 0.0))
        rolling_sharpe = float(perf.get("rolling_sharpe", 0.0))
        train_ic = float(perf.get("train_ic", self._baseline_ic or 0.0))
        train_sharpe = float(perf.get("train_sharpe", self._baseline_sharpe or 0.0))

        if train_ic > 0 and rolling_ic < self.ic_drift_threshold * train_ic:
            alerts.append({
                "severity": "warning",
                "type": "concept_drift",
                "msg": f"IC decay: rolling={rolling_ic:.4f} < {self.ic_drift_threshold}*train={train_ic:.4f}",
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        if train_sharpe > 0 and rolling_sharpe < self.sharpe_drift_threshold * train_sharpe:
            alerts.append({
                "severity": "warning",
                "type": "performance_drift",
                "msg": f"Sharpe decay: rolling={rolling_sharpe:.2f} < {self.sharpe_drift_threshold}*train={train_sharpe:.2f}",
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        if self._consecutive_losses >= self.max_consecutive_losses:
            alerts.append({
                "severity": "critical",
                "type": "drawdown",
                "msg": f"{self._consecutive_losses} consecutive losing trades",
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        return alerts

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        fills: list[dict[str, Any]] = []
        latencies: list[float] = []
        perf: dict[str, Any] = {}
        broker_status: dict[str, str] = {}

        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "fills":
                fills = msg.content.get("fills", [])
            elif msg.message_type == "market_state":
                latencies = msg.content.get("latencies_ms", [])
                broker_status = msg.content.get("broker_status", {})
            elif msg.message_type == "performance":
                perf = msg.content.get("performance", perf)

        # Track P&L streak from fills
        for fill in fills:
            pnl = float(fill.get("pnl", 0.0))
            self._recent_returns.append(pnl)
            if pnl < 0:
                self._consecutive_losses += 1
            else:
                self._consecutive_losses = 0

        alerts: list[dict[str, Any]] = []
        alerts.extend(self._check_latency(latencies))
        alerts.extend(self._check_performance(perf))

        # Drift signal — consumed by DriftEngine
        drift_signals: list[dict[str, Any]] = []
        if any(a["type"] == "concept_drift" for a in alerts):
            drift_signals.append({
                "kind": "concept",
                "source": "monitoring_agent",
                "evidence": [a for a in alerts if a["type"] == "concept_drift"],
            })
        if any(a["type"] == "performance_drift" for a in alerts):
            drift_signals.append({
                "kind": "performance",
                "source": "monitoring_agent",
                "evidence": [a for a in alerts if a["type"] == "performance_drift"],
            })

        report = MonitoringReport(
            alerts=alerts,
            drift_signals=drift_signals,
            latency_metrics={"p50": (sorted(latencies)[len(latencies) // 2] if latencies else 0.0),
                              "p99": (sorted(latencies)[int(len(latencies) * 0.99)] if len(latencies) > 1 else 0.0)},
            performance_metrics={"rolling_ic": float(perf.get("rolling_ic", 0.0)),
                                 "rolling_sharpe": float(perf.get("rolling_sharpe", 0.0)),
                                 "consecutive_losses": self._consecutive_losses},
            broker_status=broker_status,
            rationale=f"{len(alerts)} alerts; {len(drift_signals)} drift signals",
        )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="orchestrator",
            message_type="monitoring_report",
            content=report.to_dict(),
        )
        self.outbox.put_nowait(out)
        return out
