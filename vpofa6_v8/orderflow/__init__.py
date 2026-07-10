"""
VPOFA6 V8 — Order Flow / Footprint / CVD package.

Public surface re-exports tick processing, L2 order book + replay + LOB
features, footprint chart + features, and CVD analyzer + features.

All modules are pure-Python and depend only on ``numpy`` + ``pandas``
+ the V8 standard library. No venue SDKs are imported at package load
time.
"""
from __future__ import annotations

from vpofa6_v8.orderflow.cvd.cvd import CVDAnalyzer, Divergence
from vpofa6_v8.orderflow.cvd.cvd_features import CVDFeatureExtractor
from vpofa6_v8.orderflow.footprint.footprint import (
    FootprintBar,
    FootprintChart,
    FootprintChartBuilder,
)
from vpofa6_v8.orderflow.footprint.footprint_features import FootprintFeatureExtractor
from vpofa6_v8.orderflow.orderbook.lob_features import LOBFeatureExtractor
from vpofa6_v8.orderflow.orderbook.orderbook import (
    OrderBook,
    OrderBookDelta,
    OrderBookSnapshot,
    OrderBookUpdate,
)
from vpofa6_v8.orderflow.orderbook.orderbook_replay import OrderBookReplay
from vpofa6_v8.orderflow.tick.tick_processor import Tick, TickProcessor

__all__ = [
    # Tick
    "Tick",
    "TickProcessor",
    # Order book
    "OrderBook",
    "OrderBookSnapshot",
    "OrderBookUpdate",
    "OrderBookDelta",
    "OrderBookReplay",
    "LOBFeatureExtractor",
    # Footprint
    "FootprintBar",
    "FootprintChart",
    "FootprintChartBuilder",
    "FootprintFeatureExtractor",
    # CVD
    "CVDAnalyzer",
    "Divergence",
    "CVDFeatureExtractor",
]
