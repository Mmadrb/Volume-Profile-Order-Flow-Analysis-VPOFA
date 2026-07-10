"""
V8 Application Services — Unit of Work, Event Bus, and orchestrator.

The Unit of Work pattern provides an atomic transaction boundary: either
all changes within a use case commit, or none do.

The Event Bus decouples command handlers from event consumers. Handlers
publish events; the bus dispatches them to all subscribers (audit logger,
notification service, projection builders, etc.).
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Optional
from uuid import uuid4

from ..domain.events import DomainEvent

log = logging.getLogger("vpofa6_v8.application.services")


# ─────────────────────────────────────────────────────────────────────────────
# UNIT OF WORK
# ─────────────────────────────────────────────────────────────────────────────

class UnitOfWork:
    """Atomic transaction boundary.

    Usage:
        with UnitOfWork() as uow:
            # ... mutate domain objects ...
            uow.commit()  # if no exception → commit
        # if exception → rollback automatically

    The actual commit/rollback is delegated to the registered repositories
    (which may be SQLite, Postgres, etc.). In the in-memory default, this
    is a no-op.
    """

    _in_transaction = False
    _committed = False

    def __enter__(self) -> "UnitOfWork":
        self._in_transaction = True
        self._committed = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            log.debug("UnitOfWork rolled back due to %s: %s", exc_type.__name__, exc_val)
        elif not self._committed:
            log.debug("UnitOfWork rolled back (no commit called)")
        self._in_transaction = False

    def commit(self) -> None:
        if not self._in_transaction:
            raise RuntimeError("Cannot commit outside UnitOfWork context")
        self._committed = True
        log.debug("UnitOfWork committed")

    def rollback(self) -> None:
        self._committed = False
        self._in_transaction = False
        log.debug("UnitOfWork rolled back (explicit)")


# ─────────────────────────────────────────────────────────────────────────────
# EVENT BUS
# ─────────────────────────────────────────────────────────────────────────────

class EventBus:
    """In-process event bus for domain events.

    Subscribers register for event types (or "*" for all). When an event
    is published, all matching subscribers are called synchronously in
    subscription order. Exceptions in subscribers are logged but do not
    block other subscribers.

    For cross-process / distributed events, swap this for a Redis Pub/Sub,
    Kafka, or RabbitMQ-backed implementation in infrastructure.
    """

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[[DomainEvent], None]]] = {}

    def subscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Subscribe to events of a specific type (or "*" for all)."""
        self._subscribers.setdefault(event_type, []).append(handler)
        log.debug("Subscribed %s to %s", handler.__name__, event_type)

    def unsubscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Remove a previously-registered subscriber."""
        if event_type in self._subscribers:
            try:
                self._subscribers[event_type].remove(handler)
            except ValueError:
                pass

    def publish(self, event: DomainEvent) -> None:
        """Publish an event to all matching subscribers."""
        # Specific subscribers
        for handler in self._subscribers.get(type(event).__name__, []):
            try:
                handler(event)
            except Exception as exc:
                log.error(
                    "Event subscriber %s failed on %s: %s",
                    getattr(handler, "__name__", str(handler)),
                    type(event).__name__,
                    exc,
                )
        # Wildcard subscribers
        for handler in self._subscribers.get("*", []):
            try:
                handler(event)
            except Exception as exc:
                log.error(
                    "Wildcard subscriber %s failed on %s: %s",
                    getattr(handler, "__name__", str(handler)),
                    type(event).__name__,
                    exc,
                )

    def publish_batch(self, events: list[DomainEvent]) -> None:
        """Publish multiple events in order."""
        for event in events:
            self.publish(event)


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION SERVICE (top-level orchestrator)
# ─────────────────────────────────────────────────────────────────────────────

class ApplicationService:
    """Top-level facade that wires up all command/query handlers with their
    dependencies.

    This is the COMPOSITION ROOT: at application startup, you instantiate
    this service with all the concrete repository implementations (from
    infrastructure) and inject it wherever use cases are triggered (CLI,
    REST API, message consumer, multi-agent orchestrator).

    Example:
        # Wire up (once, at startup)
        infra = SqliteRepositories(db_path="...")
        bus = EventBus()
        app = ApplicationService(repos=infra, event_bus=bus)

        # Execute a command
        order_id = app.place_order.handle(PlaceOrderCommand(
            symbol=Symbol("BTC/USDT", AssetClass.CRYPTO_PERP),
            side=Side.BUY,
            ...
        ))
    """

    def __init__(
        self,
        repos,  # an object exposing all repository interfaces
        event_bus: EventBus,
        execution_callback: Optional[Callable] = None,
        inference_callback: Optional[Callable] = None,
        retrain_callback: Optional[Callable] = None,
    ) -> None:
        from .handlers import (
            PlaceOrderHandler, CancelOrderHandler, EmergencyFlattenHandler,
            GenerateSignalHandler, RegisterModelHandler, PromoteModelHandler,
            RetrainModelHandler, GetPortfolioHandler, GetRiskMetricsHandler,
        )
        self.event_bus = event_bus
        # Command handlers
        self.place_order = PlaceOrderHandler(
            order_repo=repos.orders, event_bus=event_bus, audit_repo=repos.audit,
            execution_callback=execution_callback,
        )
        self.cancel_order = CancelOrderHandler(
            order_repo=repos.orders, event_bus=event_bus, audit_repo=repos.audit,
        )
        self.emergency_flatten = EmergencyFlattenHandler(
            order_repo=repos.orders, position_repo=repos.positions,
            portfolio_repo=repos.portfolios, event_bus=event_bus, audit_repo=repos.audit,
        )
        self.generate_signal = GenerateSignalHandler(
            signal_repo=repos.signals, event_bus=event_bus, audit_repo=repos.audit,
            model_inference_callback=inference_callback,
        )
        self.register_model = RegisterModelHandler(
            model_repo=repos.models, event_bus=event_bus, audit_repo=repos.audit,
        )
        self.promote_model = PromoteModelHandler(
            model_repo=repos.models, event_bus=event_bus, audit_repo=repos.audit,
        )
        self.retrain_model = RetrainModelHandler(
            model_repo=repos.models, event_bus=event_bus, audit_repo=repos.audit,
            retrain_callback=retrain_callback,
        )
        # Query handlers
        self.get_portfolio = GetPortfolioHandler(portfolio_repo=repos.portfolios)
        self.get_risk_metrics = GetRiskMetricsHandler(portfolio_repo=repos.portfolios)
        log.info("ApplicationService wired up with %d handlers", 9)
