"""
V8 Commands — intent-bearing, immutable requests to change state.

Commands are imperative ("PlaceOrder", "CancelOrder", "PromoteModel").
They are NOT queries — they change state. Each command is a frozen
dataclass carrying everything the handler needs.

Naming convention: <Verb><Noun>Command. Past tense is for events;
verbs are for commands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from ..domain.value_objects import (
    Symbol, Venue, Side, OrderType, Timeframe, AssetClass,
    Price, Quantity, Money, Percentage, CorrelationId, ModelVersion,
)


@dataclass(frozen=True)
class Command:
    """Base class for all commands."""
    command_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: CorrelationId = field(default_factory=CorrelationId)
    issued_by: str = "system"


# ─────────────────────────────────────────────────────────────────────────────
# ORDER COMMANDS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PlaceOrderCommand(Command):
    """Place a new order with a venue."""
    symbol: Optional[Symbol] = None
    venue: Optional[Venue] = None
    side: Optional[Side] = None
    order_type: Optional[OrderType] = None
    quantity: Optional[Quantity] = None
    limit_price: Optional[Price] = None
    stop_price: Optional[Price] = None
    time_in_force: str = "GTC"
    reduce_only: bool = False
    post_only: bool = False
    signal_id: Optional[str] = None  # origin signal, for audit


@dataclass(frozen=True)
class CancelOrderCommand(Command):
    """Cancel an existing order."""
    order_id: str = ""
    client_order_id: str = ""


@dataclass(frozen=True)
class EmergencyFlattenCommand(Command):
    """Flatten ALL positions immediately (kill switch)."""
    venue: Optional[Venue] = None
    reason: str = "manual"


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL / STRATEGY COMMANDS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GenerateSignalCommand(Command):
    """Generate a trading signal from a model."""
    model_id: str = ""
    symbol: Optional[Symbol] = None
    features: dict = field(default_factory=dict)
    as_of: Optional[datetime] = None


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LIFECYCLE COMMANDS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RegisterModelCommand(Command):
    """Register a newly trained model in the registry."""
    name: str = ""
    model_type: str = ""
    artifact_path: str = ""
    feature_schema_hash: str = ""
    training_metrics: dict = field(default_factory=dict)
    hyperparameters: dict = field(default_factory=dict)
    training_data_version: str = ""
    bias_audit_passed: bool = False
    mlflow_run_id: str = ""


@dataclass(frozen=True)
class PromoteModelCommand(Command):
    """Promote a challenger model to champion."""
    model_id: str = ""
    force: bool = False  # bypass promotion gates (admin only)


@dataclass(frozen=True)
class RetrainModelCommand(Command):
    """Trigger retraining of a model."""
    model_name: str = ""
    trigger: str = "manual"  # manual | drift | schedule | performance


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE STORE COMMANDS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CreateFeatureGroupCommand(Command):
    """Create a new feature group in the feature store."""
    name: str = ""
    description: str = ""
    entity_keys: tuple[str, ...] = ()
    event_time_column: str = "event_ts"
    features: tuple[str, ...] = ()
    source: str = ""
    owner: str = ""
    online_enabled: bool = True


@dataclass(frozen=True)
class MaterializeFeaturesCommand(Command):
    """Materialize features from offline to online store."""
    feature_group_name: str = ""
    as_of: Optional[datetime] = None
