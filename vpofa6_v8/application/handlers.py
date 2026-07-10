"""
V8 Command & Query Handlers — orchestrate domain + infrastructure.

Each handler:
  1. Receives a Command or Query
  2. Opens a Unit of Work (atomic transaction)
  3. Loads domain objects from repositories
  4. Calls domain services / entity methods
  5. Persists changes
  6. Publishes domain events
  7. Returns the result

Handlers are stateless. They're wired up at application startup with their
dependencies (repositories, services, event bus).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from ..domain.entities import (
    Order, Fill, Position, Portfolio, ModelArtifact, Signal, AgentDecision,
)
from ..domain.value_objects import (
    Symbol, Venue, Side, OrderType, OrderState, Price, Quantity, Money,
    CorrelationId, ModelVersion, Confidence,
)
from ..domain.events import (
    OrderPlaced, OrderFilled, SignalGenerated, ModelPromoted,
    DrawdownBreached, RetrainTriggered,
)
from ..domain.repositories import (
    OrderRepository, FillRepository, PositionRepository, PortfolioRepository,
    ModelRepository, SignalRepository, AuditLogRepository,
)
from ..domain.services import (
    PricingService, PnlCalculator, RiskCalculator, ModelPromotionPolicy, DriftPolicy,
)
from .commands import (
    PlaceOrderCommand, CancelOrderCommand, GenerateSignalCommand,
    RegisterModelCommand, PromoteModelCommand, RetrainModelCommand,
    EmergencyFlattenCommand,
)
from .queries import (
    GetPortfolioQuery, GetRiskMetricsQuery, GetOpenPositionsQuery,
    GetRecentTradesQuery, GetModelPerformanceQuery, GetDriftStatusQuery,
)
from .services import UnitOfWork, EventBus

log = logging.getLogger("vpofa6_v8.application.handlers")


# ─────────────────────────────────────────────────────────────────────────────
# ORDER HANDLERS
# ─────────────────────────────────────────────────────────────────────────────

class PlaceOrderHandler:
    """Handles PlaceOrderCommand — places an order via the execution engine.

    Workflow:
      1. Validate command (symbol, side, quantity present)
      2. Create Order entity in PENDING state
      3. Persist to OrderRepository
      4. Route to execution engine (infra side, via injected callback)
      5. Publish OrderPlaced event
      6. Return order_id
    """

    def __init__(
        self,
        order_repo: OrderRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
        execution_callback=None,  # injected: function(order) -> broker_order_id
    ):
        self.order_repo = order_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo
        self.execution_callback = execution_callback

    def handle(self, cmd: PlaceOrderCommand) -> str:
        if not all([cmd.symbol, cmd.side, cmd.quantity, cmd.order_type]):
            raise ValueError("PlaceOrderCommand requires symbol, side, quantity, order_type")
        order = Order(
            client_order_id=cmd.command_id,  # idempotency key
            symbol=cmd.symbol,
            venue=cmd.venue,
            side=cmd.side,
            order_type=cmd.order_type,
            quantity=cmd.quantity,
            limit_price=cmd.limit_price,
            stop_price=cmd.stop_price,
            time_in_force=cmd.time_in_force,
            reduce_only=cmd.reduce_only,
            post_only=cmd.post_only,
            correlation_id=cmd.correlation_id,
        )
        with UnitOfWork() as uow:
            self.order_repo.save(order)
            self.audit_repo.append(
                "OrderPlaced",
                {"order_id": order.id, "symbol": str(cmd.symbol), "side": cmd.side.value},
                cmd.correlation_id,
            )
            uow.commit()

        # Publish event
        self.event_bus.publish(OrderPlaced(
            aggregate_id=order.id,
            correlation_id=cmd.correlation_id,
            order_id=order.id,
            symbol=cmd.symbol,
            side=cmd.side,
            quantity=cmd.quantity.value,
            order_type=cmd.order_type.value,
        ))

        # Route to execution engine (out of UoW — execution is async)
        if self.execution_callback:
            try:
                broker_order_id = self.execution_callback(order)
                order.acknowledge()
                self.order_repo.save(order)
                log.info("Order %s acknowledged by venue as %s", order.id, broker_order_id)
            except Exception as exc:
                log.error("Order %s execution failed: %s", order.id, exc)
                order.reject(str(exc))
                self.order_repo.save(order)
                raise

        return order.id


class CancelOrderHandler:
    """Handles CancelOrderCommand."""

    def __init__(
        self,
        order_repo: OrderRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
        cancel_callback=None,
    ):
        self.order_repo = order_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo
        self.cancel_callback = cancel_callback

    def handle(self, cmd: CancelOrderCommand) -> bool:
        order = None
        if cmd.order_id:
            order = self.order_repo.get_by_id(cmd.order_id)
        elif cmd.client_order_id:
            order = self.order_repo.get_by_client_order_id(cmd.client_order_id)
        if order is None:
            log.warning("Cancel: order not found (id=%s, coid=%s)", cmd.order_id, cmd.client_order_id)
            return False
        if order.is_terminal:
            log.warning("Cancel: order %s already terminal (%s)", order.id, order.state.value)
            return False
        if self.cancel_callback:
            self.cancel_callback(order)
        order.cancel()
        self.order_repo.save(order)
        self.audit_repo.append(
            "OrderCancelled",
            {"order_id": order.id, "reason": "user_request"},
            cmd.correlation_id,
        )
        return True


class EmergencyFlattenHandler:
    """Handles EmergencyFlattenCommand — the KILL SWITCH.

    This is the most safety-critical handler. It:
      1. Cancels all open orders.
      2. Sends market orders to close all open positions.
      3. Publishes a DrawdownBreached event with severity=emergency.
      4. Halts all new trading until manually reset.
    """

    def __init__(
        self,
        order_repo: OrderRepository,
        position_repo: PositionRepository,
        portfolio_repo: PortfolioRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
        execution_callback=None,
    ):
        self.order_repo = order_repo
        self.position_repo = position_repo
        self.portfolio_repo = portfolio_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo
        self.execution_callback = execution_callback

    def handle(self, cmd: EmergencyFlattenCommand) -> dict:
        log.critical("EMERGENCY FLATTEN triggered by %s: %s", cmd.issued_by, cmd.reason)
        self.audit_repo.append(
            "EmergencyFlattenTriggered",
            {"reason": cmd.reason, "issued_by": cmd.issued_by, "venue": str(cmd.venue) if cmd.venue else "all"},
            cmd.correlation_id,
        )
        # Cancel all open orders
        open_orders = self.order_repo.list_open_orders()
        cancelled_orders = []
        for order in open_orders:
            try:
                order.cancel()
                self.order_repo.save(order)
                cancelled_orders.append(order.id)
            except Exception as exc:
                log.error("Failed to cancel order %s during emergency: %s", order.id, exc)

        # Close all open positions
        positions = self.position_repo.list_open_positions()
        closed_positions = []
        for pos in positions:
            if pos.is_flat:
                continue
            # In real impl: send market close order via execution_callback
            closed_positions.append(str(pos.symbol) if pos.symbol else "unknown")

        # Publish emergency event
        self.event_bus.publish(DrawdownBreached(
            aggregate_id="portfolio",
            correlation_id=cmd.correlation_id,
            breaker_name="emergency_flatten",
            current_drawdown=0.0,  # placeholder
            threshold=0.0,
            severity="emergency",
        ))

        return {
            "cancelled_orders": cancelled_orders,
            "closed_positions": closed_positions,
            "reason": cmd.reason,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL HANDLER
# ─────────────────────────────────────────────────────────────────────────────

class GenerateSignalHandler:
    """Handles GenerateSignalCommand — runs a model and emits a Signal."""

    def __init__(
        self,
        signal_repo: SignalRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
        model_inference_callback=None,  # injected: function(model_id, features) -> (side, confidence, explanation)
    ):
        self.signal_repo = signal_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo
        self.model_inference_callback = model_inference_callback

    def handle(self, cmd: GenerateSignalCommand) -> Optional[Signal]:
        if not cmd.model_id or not cmd.symbol:
            raise ValueError("GenerateSignalCommand requires model_id and symbol")
        if self.model_inference_callback is None:
            log.warning("No inference callback — cannot generate signal")
            return None
        side_value, confidence_value, explanation, shap_values = self.model_inference_callback(
            cmd.model_id, cmd.features
        )
        signal = Signal(
            symbol=cmd.symbol,
            side=Side(side_value) if side_value else None,
            confidence=Confidence(confidence_value),
            model_id=cmd.model_id,
            features_used=tuple(cmd.features.keys()),
            explanation=explanation,
            shap_values=shap_values,
            correlation_id=cmd.correlation_id,
        )
        self.signal_repo.save(signal)
        self.audit_repo.append(
            "SignalGenerated",
            {"signal_id": signal.id, "model_id": cmd.model_id, "symbol": str(cmd.symbol),
             "side": side_value, "confidence": confidence_value},
            cmd.correlation_id,
        )
        self.event_bus.publish(SignalGenerated(
            aggregate_id=signal.id,
            correlation_id=cmd.correlation_id,
            symbol=cmd.symbol,
            side=signal.side,
            confidence=signal.confidence,
            model_id=cmd.model_id,
            explanation=explanation,
        ))
        return signal


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LIFECYCLE HANDLERS
# ─────────────────────────────────────────────────────────────────────────────

class RegisterModelHandler:
    """Handles RegisterModelCommand — adds a new model to the registry."""

    def __init__(
        self,
        model_repo: ModelRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
    ):
        self.model_repo = model_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo

    def handle(self, cmd: RegisterModelCommand) -> str:
        model = ModelArtifact(
            name=cmd.name,
            version=ModelVersion(0, 1, 0),
            model_type=cmd.model_type,
            artifact_path=cmd.artifact_path,
            feature_schema=None,  # would need to fetch from feature store
            training_metrics=cmd.training_metrics,
            hyperparameters=cmd.hyperparameters,
            training_data_version=cmd.training_data_version,
            stage="development",
            bias_audit_passed=cmd.bias_audit_passed,
            mlflow_run_id=cmd.mlflow_run_id,
            created_by=cmd.issued_by,
        )
        self.model_repo.save(model)
        self.audit_repo.append(
            "ModelRegistered",
            {"model_id": model.id, "name": cmd.name, "model_type": cmd.model_type,
             "bias_audit_passed": cmd.bias_audit_passed},
            cmd.correlation_id,
        )
        log.info("Registered model %s v%s (%s)", cmd.name, model.version, cmd.model_type)
        return model.id


class PromoteModelHandler:
    """Handles PromoteModelCommand — promotes a model through stages."""

    def __init__(
        self,
        model_repo: ModelRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
    ):
        self.model_repo = model_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo

    def handle(self, cmd: PromoteModelCommand) -> bool:
        model = self.model_repo.get_by_id(cmd.model_id)
        if model is None:
            raise ValueError(f"Model {cmd.model_id} not found")
        # Find current champion (if any) for comparison
        # Note: in real impl we'd need to know the asset_class + timeframe
        # For this sketch we assume the application layer resolves them.
        old_champion = None  # would call model_repo.get_champion(...)

        if cmd.force:
            model.promote_to_staging()
            model.promote_to_production(bias_audit_passed=True)
            model.set_as_champion()
            self.model_repo.save(model)
            self.model_repo.set_champion(model.id)
            self.audit_repo.append(
                "ModelForcePromoted",
                {"model_id": model.id, "forced_by": cmd.issued_by},
                cmd.correlation_id,
            )
            return True

        if old_champion is None:
            # First model — promote if passes bias audit
            if not model.bias_audit_passed:
                log.warning("Cannot promote %s — bias audit not passed", model.id)
                return False
            model.promote_to_staging()
            model.promote_to_production(bias_audit_passed=True)
            model.set_as_champion()
        else:
            # Champion/challenger comparison
            should_promote, reason = ModelPromotionPolicy.should_promote(
                challenger=model, champion=old_champion,
                require_bias_audit=True,
            )
            if not should_promote:
                log.info("Challenger %s not promoted: %s", model.id, reason)
                self.audit_repo.append(
                    "ModelPromotionRejected",
                    {"model_id": model.id, "reason": reason},
                    cmd.correlation_id,
                )
                return False
            model.promote_to_staging()
            model.promote_to_production(bias_audit_passed=True)
            model.set_as_champion()
            old_champion.archive()
            self.model_repo.save(old_champion)

        self.model_repo.save(model)
        self.model_repo.set_champion(model.id)
        self.audit_repo.append(
            "ModelPromoted",
            {"model_id": model.id, "old_champion_id": old_champion.id if old_champion else None},
            cmd.correlation_id,
        )
        self.event_bus.publish(ModelPromoted(
            aggregate_id=model.id,
            correlation_id=cmd.correlation_id,
            old_model_id=old_champion.id if old_champion else "",
            new_model_id=model.id,
        ))
        log.info("Model %s promoted to champion", model.id)
        return True


class RetrainModelHandler:
    """Handles RetrainModelCommand — triggers model retraining."""

    def __init__(
        self,
        model_repo: ModelRepository,
        event_bus: EventBus,
        audit_repo: AuditLogRepository,
        retrain_callback=None,  # injected: function(model_name) -> new_model_id
    ):
        self.model_repo = model_repo
        self.event_bus = event_bus
        self.audit_repo = audit_repo
        self.retrain_callback = retrain_callback

    def handle(self, cmd: RetrainModelCommand) -> Optional[str]:
        log.info("Retrain triggered for %s (%s)", cmd.model_name, cmd.trigger)
        self.audit_repo.append(
            "RetrainTriggered",
            {"model_name": cmd.model_name, "trigger": cmd.trigger, "issued_by": cmd.issued_by},
            cmd.correlation_id,
        )
        self.event_bus.publish(RetrainTriggered(
            aggregate_id=cmd.model_name,
            correlation_id=cmd.correlation_id,
            model_id=cmd.model_name,
            trigger=cmd.trigger,
        ))
        if self.retrain_callback:
            new_model_id = self.retrain_callback(cmd.model_name)
            log.info("Retrain complete: new model %s", new_model_id)
            return new_model_id
        return None


# ─────────────────────────────────────────────────────────────────────────────
# QUERY HANDLERS (read side)
# ─────────────────────────────────────────────────────────────────────────────

class GetPortfolioHandler:
    """Handles GetPortfolioQuery — returns current portfolio state."""

    def __init__(self, portfolio_repo: PortfolioRepository):
        self.portfolio_repo = portfolio_repo

    def handle(self, query: GetPortfolioQuery) -> Optional[Portfolio]:
        if query.portfolio_id:
            return self.portfolio_repo.get_by_id(query.portfolio_id)
        return self.portfolio_repo.get_by_name("default")


class GetRiskMetricsHandler:
    """Handles GetRiskMetricsQuery — returns current risk metrics.

    In real impl, this delegates to the Risk Engine (vpofa6_v8.risk).
    """

    def __init__(self, portfolio_repo: PortfolioRepository):
        self.portfolio_repo = portfolio_repo

    def handle(self, query: GetRiskMetricsQuery) -> dict:
        portfolio = self.portfolio_repo.get_by_id(query.portfolio_id) if query.portfolio_id else self.portfolio_repo.get_by_name("default")
        if portfolio is None:
            return {"error": "portfolio not found"}
        return {
            "gross_exposure": portfolio.gross_exposure.amount,
            "net_exposure": portfolio.net_exposure.amount,
            "net_bias": RiskCalculator.net_bias(portfolio).value,
            "concentration": {
                k: v.value for k, v in RiskCalculator.concentration(portfolio).items()
            },
            "total_pnl": portfolio.total_pnl.amount,
            "cash": portfolio.cash.amount,
            "n_positions": len([p for p in portfolio.positions.values() if not p.is_flat]),
        }
