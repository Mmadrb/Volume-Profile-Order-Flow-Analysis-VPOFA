"""
vpofa6.live.market_state — aggregated live state across multiple symbols.

This module is the "single pane of glass" for live trading. It owns:

  - One DataStream per (symbol, timeframe) the live engine is tracking.
  - One TickerStream per symbol.
  - One FundingStream per symbol.
  - A `MarketSnapshot` dataclass that bundles the latest closed candle,
    ticker, and funding for every tracked symbol into one immutable object.
  - Health aggregation: if ANY stream is stale, the snapshot's `is_healthy`
    flag flips to False and downstream signals must be invalidated.

The ExecutionEngine reads `MarketSnapshot` from this module before every
order decision — it never reads streams directly. This is the chokepoint
where stale-data invalidation happens.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..config import TF_SPECS
from .data_stream import (
    Candle, TickerSnapshot, FundingSnapshot, StreamHealth,
    DataStream, TickerStream, FundingStream,
)
from ..settings import get_settings

log = logging.getLogger("vpofa6.live.market_state")


@dataclass
class SymbolState:
    """All current data for one symbol."""
    symbol: str
    candle: Candle | None = None
    ticker: TickerSnapshot | None = None
    funding: FundingSnapshot | None = None
    candle_health: StreamHealth = field(default_factory=StreamHealth)
    ticker_health: StreamHealth = field(default_factory=StreamHealth)
    funding_health: StreamHealth = field(default_factory=StreamHealth)

    @property
    def is_healthy(self) -> bool:
        """Healthy = candle stream fresh AND ticker fresh.

        Funding is allowed to be stale (8h cadence, slow to update) without
        blocking trades.
        """
        s = get_settings()
        if self.candle is None or self.ticker is None:
            return False
        if self.candle_health.is_stale:
            return False
        if self.ticker_health.is_stale:
            return False
        return True

    @property
    def spread_frac(self) -> float:
        return self.ticker.spread_frac if self.ticker else float("nan")

    @property
    def last_price(self) -> float | None:
        if self.ticker:
            return self.ticker.last
        if self.candle:
            return self.candle.close
        return None


@dataclass
class MarketSnapshot:
    """Point-in-time snapshot of the entire tracked market.

    The ExecutionEngine reads this before every order. If `is_healthy` is
    False, NO new orders may be placed (existing positions can still be
    managed — exits are always allowed).
    """
    timestamp: datetime
    symbols: dict[str, SymbolState] = field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        """Healthy = every tracked symbol's candle + ticker are fresh."""
        if not self.symbols:
            return False
        return all(s.is_healthy for s in self.symbols.values())

    @property
    def unhealthy_symbols(self) -> list[str]:
        return [sym for sym, s in self.symbols.items() if not s.is_healthy]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "is_healthy": self.is_healthy,
            "n_symbols": len(self.symbols),
            "n_unhealthy": len(self.unhealthy_symbols),
            "symbols": {
                sym: {
                    "last_price": s.last_price,
                    "spread_frac": s.spread_frac,
                    "candle_closed": s.candle.closed if s.candle else None,
                    "funding_rate": s.funding.funding_rate if s.funding else None,
                    "is_healthy": s.is_healthy,
                    "exchange": s.candle_health.exchange,
                }
                for sym, s in self.symbols.items()
            },
        }


class MarketState:
    """Aggregates DataStream + TickerStream + FundingStream per symbol.

    Construct once, call `start()`, then `snapshot()` returns the current
    state. Call `stop()` on shutdown.
    """

    def __init__(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        exchange: str | None = None,
        candle_poll_interval: float | None = None,
        ticker_poll_interval: float = 5.0,
        funding_poll_interval: float = 300.0,
    ):
        if not symbols:
            raise ValueError("symbols must be non-empty")
        if timeframe not in TF_SPECS:
            raise ValueError(f"unsupported timeframe: {timeframe}")
        self.symbols = list(symbols)
        self.timeframe = timeframe
        self.exchange = exchange

        self._data_streams: dict[str, DataStream] = {}
        self._ticker_streams: dict[str, TickerStream] = {}
        self._funding_streams: dict[str, FundingStream] = {}
        for sym in symbols:
            self._data_streams[sym] = DataStream(
                sym, timeframe, exchange=exchange,
                poll_interval_seconds=candle_poll_interval,
            )
            self._ticker_streams[sym] = TickerStream(
                sym, exchange=exchange, poll_interval_seconds=ticker_poll_interval,
            )
            self._funding_streams[sym] = FundingStream(
                sym, exchange=exchange, poll_interval_seconds=funding_poll_interval,
            )

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start all streams concurrently."""
        await asyncio.gather(
            *[s.start() for s in self._data_streams.values()],
            *[s.start() for s in self._ticker_streams.values()],
            *[s.start() for s in self._funding_streams.values()],
        )
        log.info("MarketState started: %d symbols, tf=%s", len(self.symbols), self.timeframe)

    async def stop(self) -> None:
        """Stop all streams."""
        await asyncio.gather(
            *[s.stop() for s in self._data_streams.values()],
            *[s.stop() for s in self._ticker_streams.values()],
            *[s.stop() for s in self._funding_streams.values()],
            return_exceptions=True,
        )
        log.info("MarketState stopped")

    # ── Snapshot ──────────────────────────────────────────────────────────────
    def snapshot(self) -> MarketSnapshot:
        """Read the latest state across all streams. Safe to call from anywhere."""
        snap = MarketSnapshot(timestamp=datetime.now(timezone.utc))
        for sym in self.symbols:
            ds = self._data_streams[sym]
            ts = self._ticker_streams[sym]
            fs = self._funding_streams[sym]
            snap.symbols[sym] = SymbolState(
                symbol=sym,
                candle=ds.get_latest_closed(),
                ticker=ts.get_latest(),
                funding=fs.get_latest(),
                candle_health=ds.health,
                ticker_health=ts.health,
                funding_health=fs.health,
            )
        return snap

    def get_ohlcv_history(self, symbol: str, n: int = 500) -> pd.DataFrame:
        """Return the last n CLOSED candles as a DataFrame for feature building.

        Empty DataFrame if not enough data yet.
        """
        if symbol not in self._data_streams:
            return pd.DataFrame()
        return self._data_streams[symbol].to_dataframe(n=n)

    def get_health_summary(self) -> dict[str, dict[str, Any]]:
        """Per-symbol health summary — used by the monitor."""
        out: dict[str, dict[str, Any]] = {}
        for sym in self.symbols:
            ds = self._data_streams[sym]
            ts = self._ticker_streams[sym]
            fs = self._funding_streams[sym]
            out[sym] = {
                "candle_age_s": ds.health.age_seconds,
                "candle_n_msgs": ds.health.n_messages,
                "candle_n_errors": ds.health.n_errors,
                "candle_n_gaps": ds.health.n_gaps_detected,
                "candle_n_outliers": ds.health.n_outliers_rejected,
                "ticker_age_s": ts.health.age_seconds,
                "ticker_n_errors": ts.health.n_errors,
                "funding_age_s": fs.health.age_seconds,
                "exchange": ds.health.exchange,
            }
        return out
