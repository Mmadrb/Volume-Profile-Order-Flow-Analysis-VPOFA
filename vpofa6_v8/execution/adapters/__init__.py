"""V8 broker adapters package."""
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

__all__ = [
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
    # lazy-imported concrete adapters
    "BinanceAdapter",
    "IBKRAdapter",
    "MT5Adapter",
    "AlpacaAdapter",
    "OANDAAdapter",
    "FIXAdapter",
]


def __getattr__(name: str):
    """Lazy-load concrete adapters on first reference."""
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
