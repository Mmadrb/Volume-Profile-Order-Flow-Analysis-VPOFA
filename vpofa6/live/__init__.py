"""vpofa6.live — live data / paper / real execution layer (v7 NEW)."""

from .exchange_client import ExchangeClient, ExchangeError, build_fallback_chain
from .data_stream import (
    DataStream, TickerStream, FundingStream,
    Candle, TickerSnapshot, FundingSnapshot, StreamHealth,
)
from .market_state import MarketState, MarketSnapshot, SymbolState
from .realtime_features import (
    RealtimeFeatureEngine, FeatureSchema, FeatureSchemaError,
    batch_features_equal_streaming,
)
from .risk_guard import (
    RiskGuard, RiskCheckOutcome, CheckResult,
    AccountState, PositionInfo,
    regime_kelly_multiplier, REGIME_KELLY_FRACTIONS,
)
from .broker import Broker
from .paper_broker import PaperBroker, PaperPosition, PaperBalance
from .order_manager import OrderManager, generate_client_order_id
from .position_manager import PositionManager
from .reconciliation import Reconciler, ReconciliationResult, PositionMismatch
from .execution_engine import ExecutionEngine

__all__ = [
    "ExchangeClient", "ExchangeError", "build_fallback_chain",
    "DataStream", "TickerStream", "FundingStream",
    "Candle", "TickerSnapshot", "FundingSnapshot", "StreamHealth",
    "MarketState", "MarketSnapshot", "SymbolState",
    "RealtimeFeatureEngine", "FeatureSchema", "FeatureSchemaError",
    "batch_features_equal_streaming",
    "RiskGuard", "RiskCheckOutcome", "CheckResult",
    "AccountState", "PositionInfo",
    "regime_kelly_multiplier", "REGIME_KELLY_FRACTIONS",
    "Broker", "PaperBroker", "PaperPosition", "PaperBalance",
    "OrderManager", "generate_client_order_id",
    "PositionManager",
    "Reconciler", "ReconciliationResult", "PositionMismatch",
    "ExecutionEngine",
]
