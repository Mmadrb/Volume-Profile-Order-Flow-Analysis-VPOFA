"""
VPOFA6 V8 Domain Layer — Bounded contexts and core business entities.

This layer contains the heart of the trading platform: pure business logic
expressed as domain entities, value objects, domain events, and domain
services. It has ZERO dependencies on infrastructure (no DB, no message bus,
no file system, no external APIs). Everything infrastructure-related is
abstracted behind repository ports (interfaces) defined here and implemented
in the infrastructure layer.

Bounded Contexts:
  - Trading       — orders, fills, positions, P&L
  - Strategy      — signals, strategies, regimes
  - Risk          — risk limits, circuit breakers, VaR
  - Portfolio     — allocations, rebalancing
  - MarketData    — bars, ticks, order books, quotes
  - Model         — model lifecycle, champion/challenger
  - Feature       — feature definitions, feature views
  - Agent         — multi-agent decisions and messages
  - Execution     — venues, routing, child orders

Design rules (enforced by review):
  1. NO imports from infrastructure, application, or mlops layers.
  2. NO imports from vpofa6_v8.execution.adapters, vpofa6_v8.infrastructure.*.
  3. Domain entities are mutable but expose only intention-revealing methods.
  4. Value objects are immutable (frozen dataclasses).
  5. All domain events inherit from DomainEvent.
  6. Repository interfaces are Protocol classes — implementations live in
     infrastructure.
"""
from __future__ import annotations

# Public API of the domain layer
from .entities import (
    Order, Fill, Position, Signal, Strategy, Portfolio, Trade,
    ModelArtifact, FeatureGroupDefinition, AgentDecision,
)
from .value_objects import (
    Symbol, Timeframe, AssetClass, Side, OrderType, OrderState,
    Price, Quantity, Money, Percentage, TimeRange, Confidence,
    ModelVersion, FeatureSchema, Venue, CorrelationId,
)
from .events import (
    DomainEvent, SignalGenerated, OrderPlaced, OrderFilled,
    PositionOpened, PositionClosed, DrawdownBreached, ModelPromoted,
    DriftDetected, AgentDecisionMade, RiskLimitBreached,
    FeatureMaterialized, RetrainTriggered,
)
from .repositories import (
    OrderRepository, FillRepository, PositionRepository, SignalRepository,
    StrategyRepository, PortfolioRepository, ModelRepository,
    FeatureRepository, AgentDecisionRepository, AuditLogRepository,
)
from .services import (
    PricingService, PnlCalculator, RiskCalculator,
    PortfolioRebalancer, ModelPromotionPolicy, DriftPolicy,
)

__all__ = [
    # Entities
    "Order", "Fill", "Position", "Signal", "Strategy", "Portfolio", "Trade",
    "ModelArtifact", "FeatureGroupDefinition", "AgentDecision",
    # Value objects
    "Symbol", "Timeframe", "AssetClass", "Side", "OrderType", "OrderState",
    "Price", "Quantity", "Money", "Percentage", "TimeRange", "Confidence",
    "ModelVersion", "FeatureSchema", "Venue", "CorrelationId",
    # Events
    "DomainEvent", "SignalGenerated", "OrderPlaced", "OrderFilled",
    "PositionOpened", "PositionClosed", "DrawdownBreached", "ModelPromoted",
    "DriftDetected", "AgentDecisionMade", "RiskLimitBreached",
    "FeatureMaterialized", "RetrainTriggered",
    # Repository ports
    "OrderRepository", "FillRepository", "PositionRepository", "SignalRepository",
    "StrategyRepository", "PortfolioRepository", "ModelRepository",
    "FeatureRepository", "AgentDecisionRepository", "AuditLogRepository",
    # Domain services
    "PricingService", "PnlCalculator", "RiskCalculator",
    "PortfolioRebalancer", "ModelPromotionPolicy", "DriftPolicy",
]
