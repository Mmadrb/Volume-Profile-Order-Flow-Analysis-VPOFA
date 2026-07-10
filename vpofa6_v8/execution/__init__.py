"""
VPOFA6 V8 — Execution Engine package.

Public surface re-exports the engine, the broker-adapter ABC + all
concrete adapters, the smart order router, and the execution algorithms.
Heavy SDK imports (ccxt, ib_insync, MetaTrader5, alpaca-py, oandapyV20,
simplefix) are deferred so the package imports cleanly even when none of
those packages is installed.
"""
from __future__ import annotations

from vpofa6_v8.execution.adapters.base_adapter import (
    AccountBalance,
    BrokerAdapter,
    Order,
    OrderBookDelta,
    OrderBookSnapshot,
    OrderBookUpdate,
    OrderState,
    OrderStatus,
    OrderType,
    Position,
    Side,
    TimeInForce,
)
from vpofa6_v8.execution.engine.execution_engine import (
    ExecutionEngine,
    ReconciliationReport,
)
from vpofa6_v8.execution.routing.execution_algorithms import (
    AlgorithmConfig,
    iceberg,
    implementation_shortfall,
    pov,
    twap,
    vwap,
)
from vpofa6_v8.execution.routing.smart_order_router import (
    RoutingDecision,
    SmartOrderRouter,
)

__all__ = [
    # ABC + dataclasses
    "BrokerAdapter",
    "Side",
    "OrderType",
    "TimeInForce",
    "OrderState",
    "Order",
    "OrderStatus",
    "Position",
    "AccountBalance",
    "OrderBookSnapshot",
    "OrderBookUpdate",
    "OrderBookDelta",
    # Engine
    "ExecutionEngine",
    "ReconciliationReport",
    # Routing
    "SmartOrderRouter",
    "RoutingDecision",
    # Algorithms
    "AlgorithmConfig",
    "twap",
    "vwap",
    "pov",
    "implementation_shortfall",
    "iceberg",
    # Concrete adapters (lazy)
    "BinanceAdapter",
    "IBKRAdapter",
    "MT5Adapter",
    "AlpacaAdapter",
    "OANDAAdapter",
    "FIXAdapter",
    # FIX session
    "FIXSession",
]


def __getattr__(name: str):
    """Lazy-load concrete adapters and FIX session on first reference."""
    if name == "BinanceAdapter":
        from vpofa6_v8.execution.adapters.binance_adapter import BinanceAdapter
        return BinanceAdapter
    if name == "IBKRAdapter":
        from vpofa6_v8.execution.adapters.ibkr_adapter import IBKRAdapter
        return IBKRAdapter
    if name == "MT5Adapter":
        from vpofa6_v8.execution.adapters.mt5_adapter import MT5Adapter
        return MT5Adapter
    if name == "AlpacaAdapter":
        from vpofa6_v8.execution.adapters.alpaca_adapter import AlpacaAdapter
        return AlpacaAdapter
    if name == "OANDAAdapter":
        from vpofa6_v8.execution.adapters.oanda_adapter import OANDAAdapter
        return OANDAAdapter
    if name == "FIXAdapter":
        from vpofa6_v8.execution.adapters.fix_adapter import FIXAdapter
        return FIXAdapter
    if name == "FIXSession":
        from vpofa6_v8.execution.fix.fix_session import FIXSession
        return FIXSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
