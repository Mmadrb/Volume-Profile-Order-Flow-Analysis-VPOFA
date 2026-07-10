"""
V8 Domain Events — facts about state changes in the domain.

Domain events are immutable records of something that happened in the past.
They're named in past tense (OrderPlaced, not PlaceOrder) and contain all
the data needed to understand what changed.

Events are published by aggregate roots and consumed by:
  - Application layer (to trigger side effects: notifications, audit)
  - Infrastructure (to persist to event store, publish to message bus)
  - Other bounded contexts (via event handlers, with anti-corruption layer)

Every event carries a correlation_id for distributed tracing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from .value_objects import Symbol, Side, CorrelationId, Money, Confidence


@dataclass(frozen=True)
class DomainEvent:
    """Base class for all domain events."""
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)
    aggregate_id: str = ""

    @property
    def event_type(self) -> str:
        return type(self).__name__


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalGenerated(DomainEvent):
    """A model or strategy generated a trading signal."""
    symbol: Optional[Symbol] = None
    side: Optional[Side] = None
    confidence: Confidence = field(default_factory=lambda: Confidence(0.5))
    model_id: str = ""
    strategy_id: str = ""
    explanation: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# ORDER EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OrderPlaced(DomainEvent):
    """An order was placed with a venue."""
    order_id: str = ""
    symbol: Optional[Symbol] = None
    side: Optional[Side] = None
    quantity: float = 0.0
    order_type: str = "market"


@dataclass(frozen=True)
class OrderFilled(DomainEvent):
    """An order was (partially or fully) filled."""
    order_id: str = ""
    fill_id: str = ""
    symbol: Optional[Symbol] = None
    side: Optional[Side] = None
    filled_quantity: float = 0.0
    fill_price: float = 0.0
    commission: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# POSITION EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PositionOpened(DomainEvent):
    """A new position was opened."""
    symbol: Optional[Symbol] = None
    side: Optional[Side] = None
    quantity: float = 0.0
    entry_price: float = 0.0


@dataclass(frozen=True)
class PositionClosed(DomainEvent):
    """A position was closed."""
    symbol: Optional[Symbol] = None
    realized_pnl: float = 0.0
    duration_seconds: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# RISK EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DrawdownBreached(DomainEvent):
    """A drawdown circuit breaker was triggered."""
    breaker_name: str = ""
    current_drawdown: float = 0.0
    threshold: float = 0.0
    severity: str = "warning"  # warning | critical | emergency


@dataclass(frozen=True)
class RiskLimitBreached(DomainEvent):
    """A risk limit was breached."""
    limit_name: str = ""
    current_value: float = 0.0
    limit_value: float = 0.0
    action_taken: str = ""  # halt | reject | alert


# ─────────────────────────────────────────────────────────────────────────────
# MODEL EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelPromoted(DomainEvent):
    """A challenger model was promoted to champion."""
    old_model_id: str = ""
    new_model_id: str = ""
    old_metrics: dict = field(default_factory=dict)
    new_metrics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DriftDetected(DomainEvent):
    """Drift was detected in data, concept, or performance."""
    model_id: str = ""
    drift_type: str = ""  # data | concept | performance
    drift_score: float = 0.0
    threshold: float = 0.0
    affected_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrainTriggered(DomainEvent):
    """A model retraining was triggered."""
    model_id: str = ""
    trigger: str = ""  # drift | schedule | performance | manual
    reason: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureMaterialized(DomainEvent):
    """A feature group was materialized from offline to online store."""
    feature_group: str = ""
    version: str = ""
    rows_written: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# AGENT EVENTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AgentDecisionMade(DomainEvent):
    """An agent made a decision in the multi-agent orchestrator."""
    agent_name: str = ""
    decision_type: str = ""
    decision_summary: str = ""
    contributing_agents: tuple[str, ...] = ()
    dissenting_agents: tuple[str, ...] = ()
