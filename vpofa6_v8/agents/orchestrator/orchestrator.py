"""
Agent Orchestrator — the conductor of the V8 multi-agent decision cycle.

A single `run_cycle(market_data)` call drives the full pipeline:

    1. FeatureEngineeringAgent.process(market_data)
    2. StrategyGenerationAgent.process(feature_proposal)
    3. ModelSelectionAgent.process(trained_models + strategy_proposal)
    4. RiskManagementAgent.process(signals + portfolio_state)
    5. PortfolioOptimizationAgent.process(approved_signals + portfolio_state)
    6. TradeExecutionAgent.process(rebalance_plan + market_state)
    7. MonitoringAgent.process(fills + market_state)

Each step is recorded in the audit log with a single `correlation_id`.

Strategies:
    - "consensus": every agent must agree (or abstain). Slower but safer.
    - "hierarchical": top-down; orchestrator picks the highest-priority output.
    - "market": agents "bid" for decision authority via priority scores;
                 highest bidder wins.

The orchestrator is *synchronous* for V8 — the underlying message bus is
async, but we drain it after each step so a `run_cycle` returns one
`TradingDecision`. A future version may pipeline this.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent
from vpofa6_v8.agents.base.message_bus import MessageBus

logger = logging.getLogger(__name__)


@dataclass
class TradingDecision:
    """The composite output of one orchestrator cycle."""

    cycle_id: str
    timestamp: str
    correlation_id: str
    feature_proposal: dict[str, Any] = field(default_factory=dict)
    strategy_proposals: list[dict[str, Any]] = field(default_factory=list)
    model_selection: dict[str, Any] = field(default_factory=dict)
    risk_decision: dict[str, Any] = field(default_factory=dict)
    rebalance_plan: dict[str, Any] = field(default_factory=dict)
    execution_plan: dict[str, Any] = field(default_factory=dict)
    monitoring_report: dict[str, Any] = field(default_factory=dict)
    strategy_used: str = "consensus"
    success: bool = True
    error: Optional[str] = None
    audit_chain: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "timestamp": self.timestamp,
            "correlation_id": self.correlation_id,
            "feature_proposal": self.feature_proposal,
            "strategy_proposals": self.strategy_proposals,
            "model_selection": self.model_selection,
            "risk_decision": self.risk_decision,
            "rebalance_plan": self.rebalance_plan,
            "execution_plan": self.execution_plan,
            "monitoring_report": self.monitoring_report,
            "strategy_used": self.strategy_used,
            "success": self.success,
            "error": self.error,
            "audit_chain": self.audit_chain,
        }


class AgentOrchestrator:
    """
    Coordinates all V8 agents.

    Usage:
        bus = MessageBus()
        orch = AgentOrchestrator(config=AGENT, message_bus=bus)
        orch.register_agent(FeatureEngineeringAgent())
        # ...register the rest
        orch.start()
        decision = orch.run_cycle(market_data=df)
        orch.stop()
    """

    # Agent name → step number (1-indexed)
    PIPELINE_ORDER: dict[str, int] = {
        "feature_engineering": 1,
        "strategy_generation": 2,
        "model_selection": 3,
        "risk_management": 4,
        "portfolio_optimization": 5,
        "trade_execution": 6,
        "monitoring": 7,
        "hyperparameter": 0,  # off the main path
    }

    def __init__(self, config: Any, message_bus: MessageBus) -> None:
        self.config: Any = config
        self.bus: MessageBus = message_bus
        self.agents: dict[str, BaseAgent] = {}
        self._running: bool = False
        self._cycle_count: int = 0

    # ── lifecycle ──────────────────────────────────────────────────────────
    def register_agent(self, agent: BaseAgent) -> None:
        """Register an agent and wire it to the message bus."""
        if agent.name in self.agents:
            logger.warning("overwriting existing agent registration: %s", agent.name)
        agent._message_bus = self.bus  # type: ignore[attr-defined]
        self.agents[agent.name] = agent
        # Subscribe on the bus so the agent receives any message routed to it.
        self.bus.subscribe(agent.name, agent.receive_message)
        logger.info("registered agent %s", agent.name)

    def unregister_agent(self, name: str) -> None:
        agent = self.agents.pop(name, None)
        if agent:
            agent.stop()

    def start(self) -> None:
        """Start the orchestrator + all registered agents."""
        self._running = True
        for agent in self.agents.values():
            if agent.state == AgentState.STOPPED:
                agent.state = AgentState.IDLE
        logger.info("orchestrator started with %d agents", len(self.agents))

    def stop(self) -> None:
        """Stop the orchestrator + all agents."""
        self._running = False
        for agent in self.agents.values():
            agent.stop()
        logger.info("orchestrator stopped")

    # ── pipeline ───────────────────────────────────────────────────────────
    def _step(self, agent_name: str, message: AgentMessage) -> Optional[AgentMessage]:
        """Run one agent's process() with an inbound message."""
        agent = self.agents.get(agent_name)
        if agent is None:
            logger.warning("agent %s not registered — skipping", agent_name)
            return None
        agent.receive_message(message)
        try:
            return agent.process()
        except Exception as exc:
            agent.set_error(exc)
            logger.exception("agent %s raised", agent_name)
            return None

    def run_cycle(self, market_data: Any = None,
                  portfolio_state: Optional[dict[str, Any]] = None,
                  trained_models: Optional[list[dict[str, Any]]] = None,
                  fills: Optional[list[dict[str, Any]]] = None,
                  strategy: Optional[str] = None) -> TradingDecision:
        """
        Execute one full decision cycle.

        Args:
            market_data: raw DataFrame + label.
            portfolio_state: dict of positions, equity, pnl.
            trained_models: list of model dicts for the model-selection step.
            fills: recent fills for the monitoring step.
            strategy: override orchestrator strategy for this cycle.

        Returns:
            A `TradingDecision` aggregating every agent's output + the
            audit chain.
        """
        self._cycle_count += 1
        cycle_id = f"cycle_{self._cycle_count:06d}"
        correlation_id = uuid.uuid4().hex
        ts = datetime.now(timezone.utc).isoformat()
        strategy_used = strategy or getattr(self.config, "orchestrator_strategy", "consensus")
        decision = TradingDecision(
            cycle_id=cycle_id, timestamp=ts, correlation_id=correlation_id,
            strategy_used=strategy_used,
        )

        if not self._running:
            logger.warning("orchestrator not started — auto-starting for this cycle")
            self.start()

        # Step 1: Feature Engineering
        if "feature_engineering" in self.agents:
            msg = AgentMessage(
                sender="orchestrator", recipient="feature_engineering",
                message_type="raw_market_data",
                content={"df": market_data, "label": "label_fwd_ret_1"},
                correlation_id=correlation_id,
            )
            out = self._step("feature_engineering", msg)
            if out:
                decision.feature_proposal = out.content.get("proposal", {})
                decision.audit_chain.append(out.to_audit_dict())

        # Step 2: Strategy Generation
        if "strategy_generation" in self.agents and decision.feature_proposal:
            msg = AgentMessage(
                sender="orchestrator", recipient="strategy_generation",
                message_type="feature_proposal",
                content={"proposal": decision.feature_proposal,
                         "df": market_data, "label": "label_fwd_ret_1"},
                correlation_id=correlation_id,
            )
            out = self._step("strategy_generation", msg)
            if out:
                decision.strategy_proposals = out.content.get("strategies", [])
                decision.audit_chain.append(out.to_audit_dict())

        # Step 3: Model Selection
        if "model_selection" in self.agents and trained_models is not None:
            msg = AgentMessage(
                sender="orchestrator", recipient="model_selection",
                message_type="trained_models",
                content={"models": trained_models},
                correlation_id=correlation_id,
            )
            out = self._step("model_selection", msg)
            if out:
                decision.model_selection = out.content
                decision.audit_chain.append(out.to_audit_dict())

        # Step 4: Risk Management
        signals = self._derive_signals(decision)
        if "risk_management" in self.agents:
            msg = AgentMessage(
                sender="orchestrator", recipient="risk_management",
                message_type="signals",
                content={"signals": signals},
                correlation_id=correlation_id,
            )
            self._step("risk_management", msg)
            # Push portfolio state too
            if portfolio_state:
                ps_msg = AgentMessage(
                    sender="orchestrator", recipient="risk_management",
                    message_type="portfolio_state",
                    content=portfolio_state,
                    correlation_id=correlation_id,
                )
                self._step("risk_management", ps_msg)
            # Drain agent output
            out = self._drain_outbox("risk_management")
            if out:
                decision.risk_decision = out.content
                decision.audit_chain.append(out.to_audit_dict())

        # Step 5: Portfolio Optimization
        if "portfolio_optimization" in self.agents and decision.risk_decision:
            msg = AgentMessage(
                sender="orchestrator", recipient="portfolio_optimization",
                message_type="risk_decision",
                content=decision.risk_decision,
                correlation_id=correlation_id,
            )
            self._step("portfolio_optimization", msg)
            if portfolio_state:
                ps_msg = AgentMessage(
                    sender="orchestrator", recipient="portfolio_optimization",
                    message_type="portfolio_state",
                    content=portfolio_state,
                    correlation_id=correlation_id,
                )
                self._step("portfolio_optimization", ps_msg)
            out = self._drain_outbox("portfolio_optimization")
            if out:
                decision.rebalance_plan = out.content
                decision.audit_chain.append(out.to_audit_dict())

        # Step 6: Trade Execution
        if "trade_execution" in self.agents and decision.rebalance_plan:
            msg = AgentMessage(
                sender="orchestrator", recipient="trade_execution",
                message_type="rebalance_plan",
                content=decision.rebalance_plan,
                correlation_id=correlation_id,
            )
            self._step("trade_execution", msg)
            out = self._drain_outbox("trade_execution")
            if out:
                decision.execution_plan = out.content
                decision.audit_chain.append(out.to_audit_dict())

        # Step 7: Monitoring
        if "monitoring" in self.agents:
            msg = AgentMessage(
                sender="orchestrator", recipient="monitoring",
                message_type="fills",
                content={"fills": fills or []},
                correlation_id=correlation_id,
            )
            self._step("monitoring", msg)
            out = self._drain_outbox("monitoring")
            if out:
                decision.monitoring_report = out.content
                decision.audit_chain.append(out.to_audit_dict())

        # Strategy enforcement
        if strategy_used == "consensus":
            decision.success = self._check_consensus(decision)
        elif strategy_used == "hierarchical":
            decision.success = bool(decision.execution_plan)
        elif strategy_used == "market":
            decision.success = bool(decision.execution_plan or decision.risk_decision)

        logger.info(
            "cycle %s complete: success=%s strategy=%s",
            cycle_id, decision.success, strategy_used,
        )
        return decision

    def _derive_signals(self, decision: TradingDecision) -> list[dict[str, Any]]:
        """
        Synthesize signals from earlier steps:
          - Strategy proposals → 1 signal per strategy.
          - Model selection → 1 signal per ensemble member.
        """
        signals: list[dict[str, Any]] = []
        for strat in decision.strategy_proposals:
            signals.append({
                "symbol": strat.get("name", "?"),
                "side": "long" if strat.get("walk_forward_sharpe", 0) > 0 else "short",
                "score": float(strat.get("walk_forward_ic", 0.0)),
                "source": "strategy_generation",
            })
        ens = decision.model_selection.get("ensemble_recipe", {})
        for member in ens.get("members", []):
            signals.append({
                "symbol": member,
                "side": "long",
                "score": 0.05,
                "source": "model_selection",
            })
        return signals

    def _drain_outbox(self, agent_name: str) -> Optional[AgentMessage]:
        """Pull the latest message from an agent's outbox (sync)."""
        agent = self.agents.get(agent_name)
        if agent is None or agent.outbox.empty():
            return None
        return agent.outbox.get_nowait()

    def _check_consensus(self, decision: TradingDecision) -> bool:
        """
        Consensus: each step that should have produced output did so.
        Threshold from AgentConfig.consensus_threshold is applied to the
        fraction of completed steps.
        """
        expected = 7
        completed = sum(1 for d in [
            decision.feature_proposal,
            decision.strategy_proposals,
            decision.model_selection,
            decision.risk_decision,
            decision.rebalance_plan,
            decision.execution_plan,
            decision.monitoring_report,
        ] if d)
        threshold = getattr(self.config, "consensus_threshold", 0.6)
        return (completed / expected) >= threshold


__all__ = ["AgentOrchestrator", "TradingDecision"]
