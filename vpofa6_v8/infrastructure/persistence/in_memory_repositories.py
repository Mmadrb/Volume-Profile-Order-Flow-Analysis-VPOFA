"""
V8 In-Memory Repository Implementations — for testing and development.

These implementations store everything in dicts in memory. They're perfect
for unit tests (no setup/teardown) and for the default research-mode
runtime. For production, swap in SqliteRepositoryBundle (or a Postgres
implementation).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Sequence

from ...domain.entities import (
    Order, Fill, Position, Signal, Strategy, Portfolio, Trade,
    ModelArtifact, FeatureGroupDefinition, AgentDecision,
)
from ...domain.value_objects import (
    Symbol, Venue, CorrelationId, TimeRange, AssetClass, Timeframe,
)


class InMemoryOrderRepository:
    def __init__(self):
        self._by_id: dict[str, Order] = {}
        self._by_coid: dict[str, Order] = {}

    def save(self, order: Order) -> None:
        self._by_id[order.id] = order
        self._by_coid[order.client_order_id] = order

    def get_by_id(self, order_id: str) -> Optional[Order]:
        return self._by_id.get(order_id)

    def get_by_client_order_id(self, coid: str) -> Optional[Order]:
        return self._by_coid.get(coid)

    def list_open_orders(self, symbol: Optional[Symbol] = None) -> Sequence[Order]:
        result = [o for o in self._by_id.values() if not o.is_terminal]
        if symbol:
            result = [o for o in result if o.symbol and o.symbol.value == symbol.value]
        return result

    def list_by_correlation_id(self, correlation_id: CorrelationId) -> Sequence[Order]:
        return [o for o in self._by_id.values() if o.correlation_id == correlation_id]

    def list_by_time_range(self, time_range: TimeRange) -> Sequence[Order]:
        return [o for o in self._by_id.values() if time_range.contains(o.created_at)]


class InMemoryFillRepository:
    def __init__(self):
        self._by_id: dict[str, Fill] = {}
        self._by_order: dict[str, list[Fill]] = {}

    def save(self, fill: Fill) -> None:
        self._by_id[fill.id] = fill
        self._by_order.setdefault(fill.order_id, []).append(fill)

    def get_by_id(self, fill_id: str) -> Optional[Fill]:
        return self._by_id.get(fill_id)

    def list_by_order(self, order_id: str) -> Sequence[Fill]:
        return list(self._by_order.get(order_id, []))

    def list_by_symbol(self, symbol: Symbol, time_range: Optional[TimeRange] = None) -> Sequence[Fill]:
        result = [f for f in self._by_id.values() if f.symbol and f.symbol.value == symbol.value]
        if time_range:
            result = [f for f in result if time_range.contains(f.timestamp)]
        return result

    def list_by_time_range(self, time_range: TimeRange) -> Sequence[Fill]:
        return [f for f in self._by_id.values() if time_range.contains(f.timestamp)]


class InMemoryPositionRepository:
    def __init__(self):
        self._by_symbol: dict[str, Position] = {}

    def save(self, position: Position) -> None:
        if position.symbol:
            self._by_symbol[position.symbol.value] = position

    def get_by_symbol(self, symbol: Symbol) -> Optional[Position]:
        return self._by_symbol.get(symbol.value)

    def list_open_positions(self) -> Sequence[Position]:
        return [p for p in self._by_symbol.values() if not p.is_flat]

    def list_by_venue(self, venue_name: str) -> Sequence[Position]:
        return [p for p in self._by_symbol.values() if p.venue and p.venue.name == venue_name]


class InMemoryPortfolioRepository:
    def __init__(self):
        self._by_id: dict[str, Portfolio] = {}
        self._by_name: dict[str, Portfolio] = {}

    def save(self, portfolio: Portfolio) -> None:
        self._by_id[portfolio.id] = portfolio
        self._by_name[portfolio.name] = portfolio

    def get_by_id(self, portfolio_id: str) -> Optional[Portfolio]:
        return self._by_id.get(portfolio_id)

    def get_by_name(self, name: str) -> Optional[Portfolio]:
        return self._by_name.get(name)

    def list_all(self) -> Sequence[Portfolio]:
        return list(self._by_id.values())


class InMemorySignalRepository:
    def __init__(self):
        self._by_id: dict[str, Signal] = {}
        self._all: list[Signal] = []

    def save(self, signal: Signal) -> None:
        self._by_id[signal.id] = signal
        self._all.append(signal)

    def get_by_id(self, signal_id: str) -> Optional[Signal]:
        return self._by_id.get(signal_id)

    def list_recent(self, symbol: Optional[Symbol] = None, limit: int = 100) -> Sequence[Signal]:
        result = list(reversed(self._all))  # most recent first
        if symbol:
            result = [s for s in result if s.symbol and s.symbol.value == symbol.value]
        return result[:limit]

    def list_by_model(self, model_id: str, limit: int = 100) -> Sequence[Signal]:
        result = [s for s in reversed(self._all) if s.model_id == model_id]
        return result[:limit]


class InMemoryModelRepository:
    def __init__(self):
        self._by_id: dict[str, ModelArtifact] = {}
        self._champion_ids: dict[tuple[str, AssetClass, Timeframe], str] = {}

    def save(self, model: ModelArtifact) -> None:
        self._by_id[model.id] = model

    def get_by_id(self, model_id: str) -> Optional[ModelArtifact]:
        return self._by_id.get(model_id)

    def get_champion(
        self, name: str, asset_class: AssetClass, timeframe: Timeframe
    ) -> Optional[ModelArtifact]:
        champion_id = self._champion_ids.get((name, asset_class, timeframe))
        return self._by_id.get(champion_id) if champion_id else None

    def list_by_stage(self, stage: str) -> Sequence[ModelArtifact]:
        return [m for m in self._by_id.values() if m.stage == stage]

    def list_by_name(self, name: str) -> Sequence[ModelArtifact]:
        return [m for m in self._by_id.values() if m.name == name]

    def set_champion(self, model_id: str) -> None:
        model = self._by_id.get(model_id)
        if model is None:
            raise ValueError(f"Model {model_id} not found")
        # Demote any existing champion with same name
        for key, cid in list(self._champion_ids.items()):
            if key[0] == model.name:
                existing = self._by_id.get(cid)
                if existing:
                    existing.is_champion = False
        model.is_champion = True
        # We don't know asset_class + timeframe from here alone — caller would set
        # For in-memory tests, default to crypto_perp / 1h
        self._champion_ids[(model.name, AssetClass.CRYPTO_PERP, Timeframe.H1)] = model_id


class InMemoryAgentDecisionRepository:
    def __init__(self):
        self._by_id: dict[str, AgentDecision] = {}
        self._all: list[AgentDecision] = []

    def save(self, decision: AgentDecision) -> None:
        self._by_id[decision.id] = decision
        self._all.append(decision)

    def get_by_id(self, decision_id: str) -> Optional[AgentDecision]:
        return self._by_id.get(decision_id)

    def list_by_correlation_id(self, correlation_id: CorrelationId) -> Sequence[AgentDecision]:
        return [d for d in self._all if d.correlation_id == correlation_id]

    def list_by_agent(self, agent_name: str, limit: int = 100) -> Sequence[AgentDecision]:
        result = [d for d in reversed(self._all) if d.agent_name == agent_name]
        return result[:limit]


class InMemoryAuditLogRepository:
    def __init__(self):
        self._entries: list[dict] = []

    def append(self, event_type: str, payload: dict,
               correlation_id: Optional[CorrelationId] = None) -> None:
        self._entries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "payload": payload,
            "correlation_id": str(correlation_id) if correlation_id else None,
        })

    def list_by_time_range(
        self, time_range: TimeRange, event_type: Optional[str] = None
    ) -> Sequence[dict]:
        result = []
        for entry in self._entries:
            ts = datetime.fromisoformat(entry["timestamp"])
            if not time_range.contains(ts):
                continue
            if event_type and entry["event_type"] != event_type:
                continue
            result.append(entry)
        return result

    def list_by_correlation_id(self, correlation_id: CorrelationId) -> Sequence[dict]:
        cid = str(correlation_id)
        return [e for e in self._entries if e.get("correlation_id") == cid]


class InMemoryRepositoryBundle:
    """Convenience bundle of all in-memory repositories.

    Pass this to ApplicationService as the `repos` argument.
    """

    def __init__(self):
        self.orders = InMemoryOrderRepository()
        self.fills = InMemoryFillRepository()
        self.positions = InMemoryPositionRepository()
        self.portfolios = InMemoryPortfolioRepository()
        self.signals = InMemorySignalRepository()
        self.models = InMemoryModelRepository()
        self.agents = InMemoryAgentDecisionRepository()
        self.audit = InMemoryAuditLogRepository()
        # Initialize a default portfolio
        default_portfolio = Portfolio(name="default")
        self.portfolios.save(default_portfolio)
