"""
V8 Repository Ports — interfaces for persisting domain entities.

These are PROTOCOLS (interfaces), not implementations. The actual
persistence logic (SQL, parquet, Redis, etc.) lives in the infrastructure
layer. The domain layer depends only on these protocols.

This is the DEPENDENCY INVERSION PRINCIPLE in action:
  - High-level policy (domain) defines the interface.
  - Low-level details (infrastructure) implement it.
  - Application layer wires them together.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Protocol, Sequence, runtime_checkable

from .entities import (
    Order, Fill, Position, Signal, Strategy, Portfolio, Trade,
    ModelArtifact, FeatureGroupDefinition, AgentDecision,
)
from .value_objects import Symbol, Timeframe, AssetClass, TimeRange, CorrelationId


# ─────────────────────────────────────────────────────────────────────────────
# ORDER REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class OrderRepository(Protocol):
    """Persistence port for Order entities."""

    def save(self, order: Order) -> None:
        """Insert or update an order."""
        ...

    def get_by_id(self, order_id: str) -> Optional[Order]:
        """Fetch an order by its ID."""
        ...

    def get_by_client_order_id(self, client_order_id: str) -> Optional[Order]:
        """Fetch an order by its idempotent client_order_id."""
        ...

    def list_open_orders(self, symbol: Optional[Symbol] = None) -> Sequence[Order]:
        """List all non-terminal orders, optionally filtered by symbol."""
        ...

    def list_by_correlation_id(self, correlation_id: CorrelationId) -> Sequence[Order]:
        """List all orders in a single correlation chain."""
        ...

    def list_by_time_range(self, time_range: TimeRange) -> Sequence[Order]:
        """List orders created within a time range."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# FILL REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class FillRepository(Protocol):
    """Persistence port for Fill entities."""

    def save(self, fill: Fill) -> None: ...

    def get_by_id(self, fill_id: str) -> Optional[Fill]: ...

    def list_by_order(self, order_id: str) -> Sequence[Fill]: ...

    def list_by_symbol(
        self, symbol: Symbol, time_range: Optional[TimeRange] = None
    ) -> Sequence[Fill]: ...

    def list_by_time_range(self, time_range: TimeRange) -> Sequence[Fill]: ...


# ─────────────────────────────────────────────────────────────────────────────
# POSITION REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class PositionRepository(Protocol):
    """Persistence port for Position entities."""

    def save(self, position: Position) -> None: ...

    def get_by_symbol(self, symbol: Symbol) -> Optional[Position]: ...

    def list_open_positions(self) -> Sequence[Position]: ...

    def list_by_venue(self, venue_name: str) -> Sequence[Position]: ...


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class SignalRepository(Protocol):
    """Persistence port for Signal entities."""

    def save(self, signal: Signal) -> None: ...

    def get_by_id(self, signal_id: str) -> Optional[Signal]: ...

    def list_recent(
        self, symbol: Optional[Symbol] = None, limit: int = 100
    ) -> Sequence[Signal]: ...

    def list_by_model(self, model_id: str, limit: int = 100) -> Sequence[Signal]: ...


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class StrategyRepository(Protocol):
    """Persistence port for Strategy entities."""

    def save(self, strategy: Strategy) -> None: ...

    def get_by_id(self, strategy_id: str) -> Optional[Strategy]: ...

    def list_active(self) -> Sequence[Strategy]: ...

    def list_by_symbol(self, symbol: Symbol) -> Sequence[Strategy]: ...


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class PortfolioRepository(Protocol):
    """Persistence port for Portfolio aggregate roots."""

    def save(self, portfolio: Portfolio) -> None: ...

    def get_by_id(self, portfolio_id: str) -> Optional[Portfolio]: ...

    def get_by_name(self, name: str) -> Optional[Portfolio]: ...

    def list_all(self) -> Sequence[Portfolio]: ...


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class ModelRepository(Protocol):
    """Persistence port for ModelArtifact entities."""

    def save(self, model: ModelArtifact) -> None: ...

    def get_by_id(self, model_id: str) -> Optional[ModelArtifact]: ...

    def get_champion(
        self, name: str, asset_class: AssetClass, timeframe: Timeframe
    ) -> Optional[ModelArtifact]: ...

    def list_by_stage(self, stage: str) -> Sequence[ModelArtifact]: ...

    def list_by_name(self, name: str) -> Sequence[ModelArtifact]: ...

    def set_champion(self, model_id: str) -> None: ...


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class FeatureRepository(Protocol):
    """Persistence port for FeatureGroupDefinition entities."""

    def save(self, fg: FeatureGroupDefinition) -> None: ...

    def get_by_name(self, name: str) -> Optional[FeatureGroupDefinition]: ...

    def list_all(self) -> Sequence[FeatureGroupDefinition]: ...

    def delete(self, name: str) -> None: ...


# ─────────────────────────────────────────────────────────────────────────────
# AGENT DECISION REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class AgentDecisionRepository(Protocol):
    """Persistence port for AgentDecision entities."""

    def save(self, decision: AgentDecision) -> None: ...

    def get_by_id(self, decision_id: str) -> Optional[AgentDecision]: ...

    def list_by_correlation_id(
        self, correlation_id: CorrelationId
    ) -> Sequence[AgentDecision]: ...

    def list_by_agent(
        self, agent_name: str, limit: int = 100
    ) -> Sequence[AgentDecision]: ...


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT LOG REPOSITORY (append-only)
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class AuditLogRepository(Protocol):
    """Append-only audit log for compliance and forensics."""

    def append(self, event_type: str, payload: dict,
               correlation_id: Optional[CorrelationId] = None) -> None: ...

    def list_by_time_range(
        self, time_range: TimeRange, event_type: Optional[str] = None
    ) -> Sequence[dict]: ...

    def list_by_correlation_id(
        self, correlation_id: CorrelationId
    ) -> Sequence[dict]: ...
