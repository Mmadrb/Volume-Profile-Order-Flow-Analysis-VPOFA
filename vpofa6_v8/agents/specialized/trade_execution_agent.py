"""
Trade Execution Agent.

Responsibilities:
  - Receive a rebalance plan (target weights + trade deltas).
  - Decompose each parent order into child orders with an execution schedule
    (TWAP / VWAP / POV / implementation-shortfall).
  - Smart order routing across venues — minimize market impact.
  - Emit child orders ready for the Execution Engine (built by another agent).

This agent does NOT send orders to a broker. It produces the execution
*plan*; the Execution Engine (separate module) consumes it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class ChildOrder:
    """A single child order in an execution schedule."""

    child_id: str
    symbol: str
    side: str  # "buy" | "sell"
    quantity: float
    order_type: str = "limit"  # limit | market | stop
    limit_price: Optional[float] = None
    venue: str = "primary"
    schedule_time: Optional[datetime] = None
    parent_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_id": self.child_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "order_type": self.order_type,
            "limit_price": self.limit_price,
            "venue": self.venue,
            "schedule_time": self.schedule_time.isoformat() if self.schedule_time else None,
            "parent_id": self.parent_id,
        }


@dataclass
class ExecutionSchedule:
    """A full execution plan for one parent order."""

    parent_id: str
    symbol: str
    side: str
    total_quantity: float
    algorithm: str  # twap | vwap | pov | is | sor
    child_orders: list[ChildOrder] = field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    participation_rate: float = 0.0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_id": self.parent_id,
            "symbol": self.symbol,
            "side": self.side,
            "total_quantity": self.total_quantity,
            "algorithm": self.algorithm,
            "child_orders": [c.to_dict() for c in self.child_orders],
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "participation_rate": self.participation_rate,
            "rationale": self.rationale,
        }


class TradeExecutionAgent(BaseAgent):
    """
    Decomposes a rebalance plan into child-order execution schedules.

    Inputs:
        - message_type="rebalance_plan",
            content={"trades": {symbol: delta_weight}, "target_weights": dict,
                     "current_weights": dict, "equity": float}
        - message_type="market_state",
            content={"prices": {symbol: float}, "volumes": {symbol: float},
                     "venues": [str]}
    Outputs:
        - message_type="execution_plan",
            content={"schedules": [ExecutionSchedule.to_dict(), ...]}
    """

    def __init__(self, name: str = "trade_execution", config: Any = None,
                 default_algorithm: str = "twap",
                 twap_slices: int = 10,
                 vwap_participation_rate: float = 0.10,
                 min_slice_size_usd: float = 100.0,
                 slice_interval_seconds: float = 5.0,
                 max_venues: int = 3) -> None:
        super().__init__(name=name, config=config)
        self.default_algorithm = default_algorithm
        self.twap_slices = twap_slices
        self.vwap_participation_rate = vwap_participation_rate
        self.min_slice_size_usd = min_slice_size_usd
        self.slice_interval_seconds = slice_interval_seconds
        self.max_venues = max_venues

    def _decompose(self, parent_id: str, symbol: str, side: str,
                   quantity: float, price: float, volume: float,
                   algorithm: str, start_time: datetime) -> ExecutionSchedule:
        notional = abs(quantity * price)
        # Skip if too small
        if notional < self.min_slice_size_usd:
            return ExecutionSchedule(
                parent_id=parent_id, symbol=symbol, side=side,
                total_quantity=quantity, algorithm="single",
                rationale=f"notional {notional:.0f} below min {self.min_slice_size_usd}",
            )

        if algorithm == "vwap":
            n_slices = max(1, min(self.twap_slices,
                                   int(volume * self.vwap_participation_rate / max(abs(quantity), 1))))
        else:  # twap default
            n_slices = self.twap_slices

        n_slices = max(1, n_slices)
        per_slice = quantity / n_slices
        children: list[ChildOrder] = []
        for i in range(n_slices):
            t = start_time + timedelta(seconds=self.slice_interval_seconds * i)
            children.append(ChildOrder(
                child_id=f"{parent_id}_{i:03d}",
                symbol=symbol,
                side=side,
                quantity=per_slice,
                order_type="limit",
                limit_price=price,
                venue="primary",
                schedule_time=t,
                parent_id=parent_id,
            ))

        end_time = start_time + timedelta(seconds=self.slice_interval_seconds * n_slices)
        return ExecutionSchedule(
            parent_id=parent_id, symbol=symbol, side=side,
            total_quantity=quantity, algorithm=algorithm,
            child_orders=children, start_time=start_time, end_time=end_time,
            participation_rate=self.vwap_participation_rate if algorithm == "vwap" else 0.0,
            rationale=f"{algorithm} x{n_slices} slices, notional={notional:.0f}",
        )

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        trades: dict[str, float] = {}
        prices: dict[str, float] = {}
        volumes: dict[str, float] = {}
        equity: float = 100_000.0

        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "rebalance_plan":
                trades = msg.content.get("trades", {})
                equity = float(msg.content.get("equity", equity))
            elif msg.message_type == "market_state":
                prices = msg.content.get("prices", {})
                volumes = msg.content.get("volumes", {})

        if not trades:
            self.state = AgentState.WAITING
            return None

        schedules: list[ExecutionSchedule] = []
        start = datetime.now(timezone.utc)
        for i, (sym, delta_w) in enumerate(trades.items()):
            if abs(delta_w) < 1e-6:
                continue
            side = "buy" if delta_w > 0 else "sell"
            qty = abs(delta_w) * equity / max(prices.get(sym, 1.0), 1e-6)
            schedule = self._decompose(
                parent_id=f"parent_{i:03d}_{sym}",
                symbol=sym, side=side, quantity=qty,
                price=prices.get(sym, 1.0),
                volume=volumes.get(sym, qty * 10),
                algorithm=self.default_algorithm,
                start_time=start,
            )
            schedules.append(schedule)

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="monitoring",
            message_type="execution_plan",
            content={
                "schedules": [s.to_dict() for s in schedules],
                "n_parents": len(schedules),
                "n_children": sum(len(s.child_orders) for s in schedules),
            },
        )
        self.outbox.put_nowait(out)
        return out
