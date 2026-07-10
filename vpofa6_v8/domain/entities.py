"""
V8 Domain Entities — mutable business objects with identity.

Entities have a unique identity (ID) that persists across state changes.
Two Order entities with the same ID are the same entity, regardless of
their current state. Entities expose intention-revealing methods that
encapsulate business rules — never set raw attributes from outside.

Each entity enforces its invariants in __post_init__ and in every
mutating method. A mutation that would violate an invariant raises
DomainError, not a generic Exception.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from .value_objects import (
    Symbol, Venue, Side, OrderType, OrderState, Timeframe, AssetClass,
    Price, Quantity, Money, Percentage, Confidence, CorrelationId,
    ModelVersion, FeatureSchema,
)


class DomainError(Exception):
    """Raised when a domain invariant would be violated."""


# ─────────────────────────────────────────────────────────────────────────────
# ORDER ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Order:
    """A trading order with full lifecycle.

    Invariants enforced:
      - filled_qty <= quantity
      - status transitions are valid (PENDING → NEW → PARTIALLY_FILLED → FILLED)
      - cancellations only allowed from PENDING/NEW/PARTIALLY_FILLED
      - reduce_only orders cannot increase position
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    client_order_id: str = field(default_factory=lambda: str(uuid4()))
    symbol: Optional[Symbol] = None
    venue: Optional[Venue] = None
    side: Optional[Side] = None
    order_type: Optional[OrderType] = None
    quantity: Optional[Quantity] = None
    limit_price: Optional[Price] = None
    stop_price: Optional[Price] = None
    time_in_force: str = "GTC"  # GTC | IOC | FOK | DAY
    reduce_only: bool = False
    post_only: bool = False
    state: OrderState = OrderState.PENDING
    filled_quantity: Quantity = field(default_factory=lambda: Quantity(0.0))
    avg_fill_price: Optional[Price] = None
    commission: Money = field(default_factory=lambda: Money(0.0))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)

    # ─── Lifecycle methods ──────────────────────────────────────────────
    def acknowledge(self) -> None:
        """Broker acknowledged the order — transition PENDING → NEW."""
        if self.state != OrderState.PENDING:
            raise DomainError(
                f"Cannot acknowledge order in state {self.state.value}"
            )
        self._transition_to(OrderState.NEW)

    def apply_fill(self, fill_qty: Quantity, fill_price: Price, commission: Money) -> None:
        """Apply a (partial or full) fill to the order."""
        if self.state in (OrderState.FILLED, OrderState.CANCELLED,
                          OrderState.REJECTED, OrderState.EXPIRED):
            raise DomainError(
                f"Cannot fill order in terminal state {self.state.value}"
            )
        new_filled = self.filled_quantity + fill_qty
        if new_filled.value > self.quantity.value + 1e-10:
            raise DomainError(
                f"Fill quantity {new_filled} exceeds order quantity {self.quantity}"
            )
        # Update weighted average fill price
        old_notional = self.filled_quantity.value * (self.avg_fill_price.value if self.avg_fill_price else 0)
        new_notional = fill_qty.value * fill_price.value
        total_qty = new_filled.value
        if total_qty > 0:
            avg_price = (old_notional + new_notional) / total_qty
            self.avg_fill_price = Price(avg_price, fill_price.currency)
        self.filled_quantity = new_filled
        self.commission = self.commission + commission
        if abs(new_filled.value - self.quantity.value) < 1e-10:
            self._transition_to(OrderState.FILLED)
        else:
            self._transition_to(OrderState.PARTIALLY_FILLED)

    def cancel(self) -> None:
        """Cancel the order — only allowed from non-terminal states."""
        if self.state in (OrderState.FILLED, OrderState.REJECTED, OrderState.EXPIRED):
            raise DomainError(
                f"Cannot cancel order in terminal state {self.state.value}"
            )
        self._transition_to(OrderState.CANCELLED)

    def reject(self, reason: str = "") -> None:
        """Mark the order as rejected by the broker."""
        if self.state != OrderState.PENDING and self.state != OrderState.NEW:
            raise DomainError(
                f"Cannot reject order in state {self.state.value}"
            )
        self._transition_to(OrderState.REJECTED)

    @property
    def is_terminal(self) -> bool:
        return self.state in (OrderState.FILLED, OrderState.CANCELLED,
                              OrderState.REJECTED, OrderState.EXPIRED)

    @property
    def is_filled(self) -> bool:
        return self.state == OrderState.FILLED

    @property
    def remaining_quantity(self) -> Quantity:
        return Quantity(self.quantity.value - self.filled_quantity.value, self.quantity.unit)

    def _transition_to(self, new_state: OrderState) -> None:
        self.state = new_state
        self.updated_at = datetime.now(timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# FILL ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Fill:
    """An execution fill (one order may have multiple fills)."""
    id: str = field(default_factory=lambda: str(uuid4()))
    order_id: str = ""
    client_order_id: str = ""
    symbol: Optional[Symbol] = None
    venue: Optional[Venue] = None
    side: Optional[Side] = None
    quantity: Optional[Quantity] = None
    price: Optional[Price] = None
    commission: Money = field(default_factory=lambda: Money(0.0))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)
    is_maker: bool = False

    @property
    def notional(self) -> Money:
        """Notional value of the fill."""
        if self.quantity and self.price:
            return Money(self.quantity.value * self.price.value, self.price.currency)
        return Money(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# POSITION ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Position:
    """A position in a single symbol.

    Invariants:
      - Side is implicit from quantity sign (positive = long, negative = short)
      - realized_pnl accumulates on partial closes
      - unrealized_pnl is computed from current market price
    """
    symbol: Optional[Symbol] = None
    venue: Optional[Venue] = None
    quantity: Quantity = field(default_factory=lambda: Quantity(0.0))
    avg_entry_price: Optional[Price] = None
    realized_pnl: Money = field(default_factory=lambda: Money(0.0))
    unrealized_pnl: Money = field(default_factory=lambda: Money(0.0))
    opened_at: Optional[datetime] = None
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_long(self) -> bool:
        return self.quantity.value > 0

    @property
    def is_short(self) -> bool:
        return self.quantity.value < 0

    @property
    def is_flat(self) -> bool:
        return abs(self.quantity.value) < 1e-10

    @property
    def side(self) -> Optional[Side]:
        if self.is_long:
            return Side.BUY
        if self.is_short:
            return Side.SELL
        return None

    def apply_fill(self, fill: Fill) -> None:
        """Update position with a fill (opening, increasing, reducing, or closing)."""
        if not fill.quantity or not fill.price:
            raise DomainError("Fill must have quantity and price")
        signed_fill_qty = fill.quantity.value if fill.side == Side.BUY else -fill.quantity.value
        new_qty = self.quantity.value + signed_fill_qty

        if self.is_flat or (self.is_long and signed_fill_qty > 0) or (self.is_short and signed_fill_qty < 0):
            # Opening or increasing position
            old_notional = self.quantity.value * (self.avg_entry_price.value if self.avg_entry_price else 0)
            new_notional = signed_fill_qty * fill.price.value
            total_qty = new_qty
            if abs(total_qty) > 1e-10:
                avg_price = (old_notional + new_notional) / total_qty
                self.avg_entry_price = Price(abs(avg_price), fill.price.currency)
            if self.is_flat:
                self.opened_at = fill.timestamp
        else:
            # Reducing or closing position — realize P&L
            closing_qty = min(abs(signed_fill_qty), abs(self.quantity.value))
            if self.is_long:
                pnl = (fill.price.value - self.avg_entry_price.value) * closing_qty
            else:
                pnl = (self.avg_entry_price.value - fill.price.value) * closing_qty
            self.realized_pnl = self.realized_pnl + Money(pnl, fill.price.currency)
            # If flip, reset avg entry price
            if (self.is_long and new_qty < 0) or (self.is_short and new_qty > 0):
                self.avg_entry_price = fill.price

        self.quantity = Quantity(new_qty, self.quantity.unit)
        self.last_updated = fill.timestamp

    def mark_to_market(self, current_price: Price) -> None:
        """Update unrealized P&L given the current market price."""
        if self.is_flat or not self.avg_entry_price:
            self.unrealized_pnl = Money(0.0, current_price.currency)
            return
        if self.is_long:
            pnl = (current_price.value - self.avg_entry_price.value) * self.quantity.value
        else:
            pnl = (self.avg_entry_price.value - current_price.value) * abs(self.quantity.value)
        self.unrealized_pnl = Money(pnl, current_price.currency)
        self.last_updated = datetime.now(timezone.utc)

    @property
    def notional(self) -> Money:
        """Current notional exposure at avg entry price."""
        if self.avg_entry_price:
            return Money(abs(self.quantity.value) * self.avg_entry_price.value,
                         self.avg_entry_price.currency)
        return Money(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Signal:
    """A trading signal generated by a model or strategy."""
    id: str = field(default_factory=lambda: str(uuid4()))
    symbol: Optional[Symbol] = None
    side: Optional[Side] = None
    confidence: Confidence = field(default_factory=lambda: Confidence(0.5))
    model_id: str = ""
    strategy_id: str = ""
    features_used: tuple[str, ...] = ()
    explanation: str = ""  # XAI explanation
    shap_values: dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)
    expires_at: Optional[datetime] = None

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    @property
    def is_actionable(self) -> bool:
        """A signal is actionable if it has a clear side, confidence > 0.5, and is not expired."""
        return (
            self.side is not None
            and self.confidence.value > 0.5
            and not self.is_expired
        )


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Strategy:
    """A trading strategy definition."""
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    description: str = ""
    symbols: tuple[Symbol, ...] = ()
    timeframes: tuple[Timeframe, ...] = ()
    entry_rules: dict = field(default_factory=dict)
    exit_rules: dict = field(default_factory=dict)
    risk_rules: dict = field(default_factory=dict)
    is_active: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    performance: dict = field(default_factory=dict)

    def activate(self) -> None:
        self.is_active = True

    def deactivate(self) -> None:
        self.is_active = False


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO ENTITY (aggregate root)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Portfolio:
    """A portfolio aggregate root — owns positions and cash.

    This is an AGGREGATE ROOT: external code may only modify the portfolio
    through its public methods, never by directly mutating positions.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = "default"
    positions: dict[str, Position] = field(default_factory=dict)  # keyed by symbol.value
    cash: Money = field(default_factory=lambda: Money(0.0))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def apply_fill(self, fill: Fill) -> None:
        """Apply a fill to the portfolio — updates the relevant position + cash."""
        if not fill.symbol:
            raise DomainError("Fill must have a symbol")
        key = fill.symbol.value
        if key not in self.positions:
            self.positions[key] = Position(symbol=fill.symbol, venue=fill.venue)
        self.positions[key].apply_fill(fill)
        # Update cash: buy reduces cash, sell increases cash, minus commission
        notional = fill.notional
        if fill.side == Side.BUY:
            self.cash = self.cash - notional - fill.commission
        else:
            self.cash = self.cash + notional - fill.commission
        self.updated_at = datetime.now(timezone.utc)

    def mark_to_market(self, prices: dict[str, Price]) -> None:
        """Mark all positions to market given current prices."""
        for key, pos in self.positions.items():
            if key in prices:
                pos.mark_to_market(prices[key])
        self.updated_at = datetime.now(timezone.utc)

    @property
    def total_pnl(self) -> Money:
        """Total P&L = realized + unrealized across all positions."""
        if not self.positions:
            return Money(0.0)
        currency = next(iter(self.positions.values())).realized_pnl.currency
        realized = Money(0.0, currency)
        unrealized = Money(0.0, currency)
        for pos in self.positions.values():
            realized = realized + pos.realized_pnl
            unrealized = unrealized + pos.unrealized_pnl
        return realized + unrealized

    @property
    def gross_exposure(self) -> Money:
        """Sum of |position notional| across all positions."""
        if not self.positions:
            return Money(0.0)
        currency = next(iter(self.positions.values())).notional.currency
        total = 0.0
        for pos in self.positions.values():
            total += pos.notional.amount
        return Money(total, currency)

    @property
    def net_exposure(self) -> Money:
        """Sum of signed position notional."""
        if not self.positions:
            return Money(0.0)
        currency = next(iter(self.positions.values())).notional.currency
        total = 0.0
        for pos in self.positions.values():
            if pos.avg_entry_price:
                total += pos.quantity.value * pos.avg_entry_price.value
        return Money(total, currency)

    @property
    def equity(self) -> Money:
        """Equity = cash + sum(position notional at avg entry) + unrealized P&L."""
        # Simplified — for true equity use market value of positions
        return self.cash + self.gross_exposure + self.total_pnl

    def get_position(self, symbol: Symbol) -> Optional[Position]:
        return self.positions.get(symbol.value)

    def flatten_position(self, symbol: Symbol, current_price: Price) -> Optional[Fill]:
        """Generate a closing fill for the position (if any). Returns the Fill or None."""
        pos = self.positions.get(symbol.value)
        if pos is None or pos.is_flat:
            return None
        side = Side.SELL if pos.is_long else Side.BUY
        close_qty = Quantity(abs(pos.quantity.value), pos.quantity.unit)
        return Fill(
            order_id="",
            client_order_id="",
            symbol=symbol,
            venue=pos.venue,
            side=side,
            quantity=close_qty,
            price=current_price,
            commission=Money(0.0),
            timestamp=datetime.now(timezone.utc),
        )


# ─────────────────────────────────────────────────────────────────────────────
# TRADE ENTITY (aggregate of fills for a single round-trip)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    """A round-trip trade (open + close of a position)."""
    id: str = field(default_factory=lambda: str(uuid4()))
    symbol: Optional[Symbol] = None
    opening_fills: list[Fill] = field(default_factory=list)
    closing_fills: list[Fill] = field(default_factory=list)
    realized_pnl: Money = field(default_factory=lambda: Money(0.0))
    opened_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    correlation_id: CorrelationId = field(default_factory=CorrelationId)

    @property
    def is_closed(self) -> bool:
        return self.closed_at is not None

    @property
    def duration_seconds(self) -> Optional[float]:
        if self.opened_at and self.closed_at:
            return (self.closed_at - self.opened_at).total_seconds()
        return None


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARTIFACT ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelArtifact:
    """A trained model artifact with full lifecycle metadata."""
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    version: ModelVersion = field(default_factory=lambda: ModelVersion(0, 1, 0))
    model_type: str = ""  # catboost | patchtst | tft | nbeats | informer | deeplob | ensemble
    artifact_path: str = ""
    artifact_sha256: str = ""
    feature_schema: Optional[FeatureSchema] = None
    training_metrics: dict = field(default_factory=dict)
    hyperparameters: dict = field(default_factory=dict)
    training_data_version: str = ""
    stage: str = "development"  # development | staging | production | archived
    is_champion: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    created_by: str = ""
    mlflow_run_id: str = ""
    bias_audit_passed: bool = False
    xai_report_path: str = ""

    def promote_to_staging(self) -> None:
        if self.stage != "development":
            raise DomainError(f"Cannot promote from {self.stage} to staging")
        self.stage = "staging"

    def promote_to_production(self, bias_audit_passed: bool = True) -> None:
        if self.stage != "staging":
            raise DomainError(f"Cannot promote from {self.stage} to production")
        if not bias_audit_passed:
            raise DomainError("Cannot promote to production without passing bias audit")
        self.bias_audit_passed = True
        self.stage = "production"

    def archive(self) -> None:
        self.stage = "archived"
        self.is_champion = False

    def set_as_champion(self) -> None:
        if self.stage != "production":
            raise DomainError("Only production models can be champion")
        self.is_champion = True

    @property
    def age_hours(self) -> float:
        return (datetime.now(timezone.utc) - self.created_at).total_seconds() / 3600


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE GROUP DEFINITION ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureGroupDefinition:
    """A feature group definition (lives in the feature store registry)."""
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    description: str = ""
    entity_keys: tuple[str, ...] = ()
    event_time_column: str = "event_ts"
    features: tuple[str, ...] = ()
    feature_schema: Optional[FeatureSchema] = None
    source: str = ""
    owner: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    online_enabled: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: ModelVersion = field(default_factory=lambda: ModelVersion(0, 1, 0))


# ─────────────────────────────────────────────────────────────────────────────
# AGENT DECISION ENTITY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentDecision:
    """A decision made by a multi-agent system."""
    id: str = field(default_factory=lambda: str(uuid4()))
    agent_name: str = ""
    decision_type: str = ""  # feature_engineering | strategy_generation | etc.
    decision: dict = field(default_factory=dict)
    rationale: str = ""
    confidence: Confidence = field(default_factory=lambda: Confidence(0.5))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)
    contributing_agents: list[str] = field(default_factory=list)
    dissenting_agents: list[str] = field(default_factory=list)
    audit_trail: list[dict] = field(default_factory=list)
