"""
V8 Application Layer — Use case orchestration (CQRS pattern).

The application layer coordinates domain objects to fulfill use cases.
It contains NO business rules — only orchestration:
  - Receive a Command or Query from the outside world
  - Load domain objects from repositories
  - Call domain services / entity methods
  - Persist changes
  - Publish domain events
  - Return results

This layer defines the WHAT (use cases); the domain layer defines the HOW
(business rules); infrastructure layer defines the WHERE (persistence).

Patterns used:
  - CQRS (Command Query Responsibility Segregation)
  - Command Handler (one handler per command)
  - Query Handler (one handler per query)
  - Domain Event Publisher
  - Unit of Work (atomic transaction boundary)
"""
from __future__ import annotations

# Public API
from .commands import (
    PlaceOrderCommand, CancelOrderCommand, GenerateSignalCommand,
    RegisterModelCommand, PromoteModelCommand, CreateFeatureGroupCommand,
    MaterializeFeaturesCommand, RetrainModelCommand, EmergencyFlattenCommand,
)
from .queries import (
    GetPortfolioQuery, GetOpenPositionsQuery, GetModelPerformanceQuery,
    GetRiskMetricsQuery, GetDriftStatusQuery, GetAgentDecisionsQuery,
    GetFeatureLineageQuery, GetRecentTradesQuery,
)
from .handlers import (
    PlaceOrderHandler, CancelOrderHandler, GenerateSignalHandler,
    RegisterModelHandler, PromoteModelHandler, RetrainModelHandler,
    EmergencyFlattenHandler, GetPortfolioHandler, GetRiskMetricsHandler,
)
from .services import (
    UnitOfWork, EventBus, ApplicationService,
)

__all__ = [
    # Commands
    "PlaceOrderCommand", "CancelOrderCommand", "GenerateSignalCommand",
    "RegisterModelCommand", "PromoteModelCommand", "CreateFeatureGroupCommand",
    "MaterializeFeaturesCommand", "RetrainModelCommand", "EmergencyFlattenCommand",
    # Queries
    "GetPortfolioQuery", "GetOpenPositionsQuery", "GetModelPerformanceQuery",
    "GetRiskMetricsQuery", "GetDriftStatusQuery", "GetAgentDecisionsQuery",
    "GetFeatureLineageQuery", "GetRecentTradesQuery",
    # Handlers
    "PlaceOrderHandler", "CancelOrderHandler", "GenerateSignalHandler",
    "RegisterModelHandler", "PromoteModelHandler", "RetrainModelHandler",
    "EmergencyFlattenHandler", "GetPortfolioHandler", "GetRiskMetricsHandler",
    # Services
    "UnitOfWork", "EventBus", "ApplicationService",
]
