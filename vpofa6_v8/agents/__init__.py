"""
V8 Multi-Agent Architecture.

Public API:
    BaseAgent, AgentMessage, AgentState, MessageBus
    AgentOrchestrator, TradingDecision
    + 8 specialized agents:
        FeatureEngineeringAgent, StrategyGenerationAgent, HyperparameterAgent,
        ModelSelectionAgent, RiskManagementAgent, PortfolioOptimizationAgent,
        TradeExecutionAgent, MonitoringAgent
"""
from __future__ import annotations

from vpofa6_v8.agents.base.base_agent import (
    AgentMessage,
    AgentState,
    BaseAgent,
)
from vpofa6_v8.agents.base.message_bus import MessageBus
from vpofa6_v8.agents.orchestrator.orchestrator import (
    AgentOrchestrator,
    TradingDecision,
)
from vpofa6_v8.agents.specialized.feature_engineering_agent import (
    FeatureEngineeringAgent,
    FeatureEngineeringProposal,
)
from vpofa6_v8.agents.specialized.hyperparameter_agent import (
    HyperparameterAgent,
    HyperparameterProposal,
)
from vpofa6_v8.agents.specialized.model_selection_agent import (
    ModelSelectionAgent,
    ModelSelectionDecision,
)
from vpofa6_v8.agents.specialized.monitoring_agent import (
    MonitoringAgent,
    MonitoringReport,
)
from vpofa6_v8.agents.specialized.portfolio_optimization_agent import (
    PortfolioOptimizationAgent,
    RebalancePlan,
)
from vpofa6_v8.agents.specialized.risk_management_agent import (
    RiskDecision,
    RiskManagementAgent,
)
from vpofa6_v8.agents.specialized.strategy_generation_agent import (
    StrategyGenerationAgent,
    StrategyProposal,
)
from vpofa6_v8.agents.specialized.trade_execution_agent import (
    ChildOrder,
    ExecutionSchedule,
    TradeExecutionAgent,
)

__all__ = [
    "AgentMessage",
    "AgentOrchestrator",
    "AgentState",
    "BaseAgent",
    "ChildOrder",
    "ExecutionSchedule",
    "FeatureEngineeringAgent",
    "FeatureEngineeringProposal",
    "HyperparameterAgent",
    "HyperparameterProposal",
    "MessageBus",
    "ModelSelectionAgent",
    "ModelSelectionDecision",
    "MonitoringAgent",
    "MonitoringReport",
    "PortfolioOptimizationAgent",
    "RebalancePlan",
    "RiskDecision",
    "RiskManagementAgent",
    "StrategyGenerationAgent",
    "StrategyProposal",
    "TradeExecutionAgent",
    "TradingDecision",
]
