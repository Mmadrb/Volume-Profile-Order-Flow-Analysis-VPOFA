"""Specialized V8 agents — one per trading-system concern."""
from __future__ import annotations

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
    RiskManagementAgent,
    RiskDecision,
)
from vpofa6_v8.agents.specialized.strategy_generation_agent import (
    StrategyGenerationAgent,
    StrategyProposal,
)
from vpofa6_v8.agents.specialized.trade_execution_agent import (
    ChildOrder,
    TradeExecutionAgent,
    ExecutionSchedule,
)

__all__ = [
    "ChildOrder",
    "ExecutionSchedule",
    "FeatureEngineeringAgent",
    "FeatureEngineeringProposal",
    "HyperparameterAgent",
    "HyperparameterProposal",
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
]
