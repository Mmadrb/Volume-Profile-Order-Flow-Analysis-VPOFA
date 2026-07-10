"""
V8 Queries — read-side requests that return data without changing state.

Queries are interrogative ("GetPortfolio", "GetRiskMetrics"). They never
mutate state. Each query is a frozen dataclass with the query parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from ..domain.value_objects import (
    Symbol, Venue, Timeframe, AssetClass, CorrelationId, TimeRange,
)


@dataclass(frozen=True)
class Query:
    """Base class for all queries."""
    query_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO / POSITION QUERIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GetPortfolioQuery(Query):
    """Get the current portfolio state."""
    portfolio_id: Optional[str] = None
    include_pnl: bool = True


@dataclass(frozen=True)
class GetOpenPositionsQuery(Query):
    """List all open positions."""
    venue: Optional[Venue] = None
    symbol: Optional[Symbol] = None


@dataclass(frozen=True)
class GetRecentTradesQuery(Query):
    """Get recent closed trades."""
    time_range: Optional[TimeRange] = None
    symbol: Optional[Symbol] = None
    limit: int = 100


# ─────────────────────────────────────────────────────────────────────────────
# MODEL / ML QUERIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GetModelPerformanceQuery(Query):
    """Get performance metrics for a model."""
    model_id: Optional[str] = None
    model_name: Optional[str] = None
    include_champion_only: bool = False


@dataclass(frozen=True)
class GetDriftStatusQuery(Query):
    """Get current drift status for all monitored models."""
    model_id: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# RISK QUERIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GetRiskMetricsQuery(Query):
    """Get current risk metrics for the portfolio."""
    portfolio_id: Optional[str] = None
    include_var: bool = True
    include_stress: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# AGENT / MULTI-AGENT QUERIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GetAgentDecisionsQuery(Query):
    """Get recent agent decisions from the multi-agent orchestrator."""
    agent_name: Optional[str] = None
    correlation_id: Optional[CorrelationId] = None
    limit: int = 100


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE STORE QUERIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GetFeatureLineageQuery(Query):
    """Get lineage for a feature group or feature view."""
    node_id: str = ""
    direction: str = "both"  # upstream | downstream | both
