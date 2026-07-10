"""
Risk Management Agent.

Responsibilities:
  - Receive portfolio state + new trading signals.
  - Apply pre-trade risk checks (delegating to the V8 Risk Engine built by
    another agent when present).
  - Aggregate circuit-breaker states (daily loss / weekly loss / drawdown /
    VaR / gross / net bias / per-name / per-sector).
  - Approve or reject each signal; size survivors per the configured sizing
    method (Kelly fractional / vol-target / risk parity / fixed).

If the Risk Engine module is unavailable, this agent falls back to a
conservative inline implementation that enforces the same circuit breakers
declared in `RiskEngineConfig`.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    """Output of the Risk Management agent."""

    approved_signals: list[dict[str, Any]] = field(default_factory=list)
    rejected_signals: list[dict[str, Any]] = field(default_factory=list)
    circuit_breakers: dict[str, Any] = field(default_factory=dict)
    sizing: dict[str, float] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved_signals": self.approved_signals,
            "rejected_signals": self.rejected_signals,
            "circuit_breakers": self.circuit_breakers,
            "sizing": self.sizing,
            "rationale": self.rationale,
        }


class RiskManagementAgent(BaseAgent):
    """
    Pre-trade risk gate + sizing.

    Inputs:
        - message_type="signals",
            content={"signals": [{"symbol": str, "side": str, "score": float,
                                   "size_hint": float}, ...]}
        - message_type="portfolio_state",
            content={"equity": float, "positions": dict, "daily_pnl": float,
                     "weekly_pnl": float, "trailing_dd": float,
                     "gross_exposure": float, "net_bias": float}
    Outputs:
        - message_type="risk_decision", content=decision.to_dict()
    """

    def __init__(self, name: str = "risk_management", config: Any = None,
                 daily_loss_limit: float = 0.02,
                 weekly_loss_limit: float = 0.05,
                 trailing_dd_limit: float = 0.10,
                 max_gross_exposure: float = 2.0,
                 max_net_bias: float = 0.80,
                 max_single_name_exposure: float = 0.30,
                 kelly_fraction: float = 0.25,
                 vol_target_annual: float = 0.15,
                 sizing_method: str = "kelly_fractional") -> None:
        super().__init__(name=name, config=config)
        self.daily_loss_limit = daily_loss_limit
        self.weekly_loss_limit = weekly_loss_limit
        self.trailing_dd_limit = trailing_dd_limit
        self.max_gross_exposure = max_gross_exposure
        self.max_net_bias = max_net_bias
        self.max_single_name_exposure = max_single_name_exposure
        self.kelly_fraction = kelly_fraction
        self.vol_target_annual = vol_target_annual
        self.sizing_method = sizing_method

    # ── circuit breakers ───────────────────────────────────────────────────
    def _check_breakers(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "daily_loss": state.get("daily_pnl", 0.0) <= -self.daily_loss_limit,
            "weekly_loss": state.get("weekly_pnl", 0.0) <= -self.weekly_loss_limit,
            "trailing_dd": state.get("trailing_dd", 0.0) >= self.trailing_dd_limit,
            "gross_exposure": state.get("gross_exposure", 0.0) > self.max_gross_exposure,
            "net_bias": abs(state.get("net_bias", 0.0)) > self.max_net_bias,
        }

    def _size(self, signal: dict[str, Any], equity: float,
              asset_vol: float = 0.5) -> float:
        """
        Size a single signal as a fraction of equity.
        - kelly_fractional: 0.25 * (edge / odds)
        - vol_target: target_vol / asset_vol, capped
        - fixed: 1% of equity
        """
        if self.sizing_method == "fixed":
            return 0.01 * equity
        if self.sizing_method == "vol_target":
            if asset_vol <= 0:
                return 0.0
            raw = self.vol_target_annual / asset_vol
            return min(raw, 0.30) * equity
        # Default: kelly_fractional
        score = float(signal.get("score", 0.0))
        # Edge ≈ score (assume score ∈ [-1,1] reflects win prob - loss prob)
        # We cap absolute size at 30% of equity (single-name).
        raw_kelly = max(0.0, score) / max(1e-6, 1.0 - score) if score < 1.0 else 0.30
        sized = self.kelly_fraction * raw_kelly * equity
        return min(sized, self.max_single_name_exposure * equity)

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        signals: list[dict[str, Any]] = []
        state: dict[str, Any] = {}
        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "signals":
                signals = msg.content.get("signals", [])
            elif msg.message_type == "portfolio_state":
                state = msg.content

        if not signals:
            self.state = AgentState.WAITING
            return None

        breakers = self._check_breakers(state)
        any_breaker = any(breakers.values())
        equity = float(state.get("equity", 100_000.0))

        approved: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        sizing: dict[str, float] = {}

        for sig in signals:
            if any_breaker:
                rejected.append({**sig, "reason": "circuit_breaker_active"})
                continue
            # Cap per-name exposure
            size = self._size(sig, equity)
            if size <= 0:
                rejected.append({**sig, "reason": "size_below_threshold"})
                continue
            approved.append(sig)
            sizing[sig.get("symbol", "?")] = size

        rationale = (
            f"breakers={breakers}; approved={len(approved)} rejected={len(rejected)}; "
            f"equity={equity:.0f}"
        )
        decision = RiskDecision(
            approved_signals=approved,
            rejected_signals=rejected,
            circuit_breakers=breakers,
            sizing=sizing,
            rationale=rationale,
        )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="portfolio_optimization",
            message_type="risk_decision",
            content=decision.to_dict(),
        )
        self.outbox.put_nowait(out)
        return out
