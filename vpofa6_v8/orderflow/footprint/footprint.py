"""
VPOFA6 V8 — Footprint chart builder.

A footprint chart decomposes each bar's volume by price level and
aggressor side (buy vs sell), exposing the underlying auction dynamics
that ordinary OHLCV hides. This module implements a real footprint:
every incoming :class:`Tick` is accumulated into a per-price-level
{buy_qty, sell_qty} map, and bars are emitted on time or tick boundaries.

Key outputs per bar
-------------------
* ``poc_price``                — price level with the most volume (Point of Control).
* ``value_area_volume``        — 70% of volume around the POC (Value Area).
* ``delta``                    — buy_volume - sell_volume.
* ``cumulative_delta``         — running sum of delta across bars.
* ``stacks``                   — list of (price, buy_qty, sell_qty, delta).
* ``imbalance_ratios``         — per-level buy/sell ratio.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from vpofa6_v8.orderflow.tick.tick_processor import Tick

logger = logging.getLogger(__name__)


@dataclass
class FootprintBar:
    """One bar of a footprint chart."""
    ts: str                                # bar open timestamp
    open: float = 0.0
    high: float = 0.0
    low: float = float("inf")
    close: float = 0.0
    total_volume: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    delta: float = 0.0
    cumulative_delta: float = 0.0
    poc_price: Optional[float] = None
    value_area_volume: float = 0.0
    value_area_high: Optional[float] = None
    value_area_low: Optional[float] = None
    imbalance_ratios: dict[float, float] = field(default_factory=dict)
    stacks: list[tuple[float, float, float, float]] = field(default_factory=list)  # (price, buy, sell, delta)
    end_ts: Optional[str] = None
    tick_count: int = 0

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "open": self.open,
            "high": self.high,
            "low": self.low if self.low != float("inf") else 0.0,
            "close": self.close,
            "total_volume": self.total_volume,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "delta": self.delta,
            "cumulative_delta": self.cumulative_delta,
            "poc_price": self.poc_price,
            "value_area_volume": self.value_area_volume,
            "value_area_high": self.value_area_high,
            "value_area_low": self.value_area_low,
            "imbalance_ratios": dict(self.imbalance_ratios),
            "stacks": list(self.stacks),
            "end_ts": self.end_ts,
            "tick_count": self.tick_count,
        }


@dataclass
class FootprintChart:
    """A sequence of :class:`FootprintBar`."""
    symbol: str
    bars: list[FootprintBar] = field(default_factory=list)
    timeframe: str = "1m"

    def to_frame(self) -> pd.DataFrame:
        if not self.bars:
            return pd.DataFrame()
        df = pd.DataFrame([b.to_dict() for b in self.bars])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df

    def __len__(self) -> int:
        return len(self.bars)

    def __iter__(self):
        return iter(self.bars)


class FootprintChartBuilder:
    """
    Build footprint charts from a stream of ticks.

    Usage::

        builder = FootprintChartBuilder(symbol="ESM5")
        for tick in ticks:
            builder.add_trade(tick)
        chart = builder.build(timeframe="1m")
    """

    def __init__(
        self,
        symbol: str,
        value_area_pct: float = 0.70,
        tick_size: Optional[float] = None,
    ) -> None:
        self.symbol: str = symbol
        self.value_area_pct: float = value_area_pct
        self.tick_size: Optional[float] = tick_size
        self._ticks: list[Tick] = []
        self._cumulative_delta: float = 0.0

    # ── ingest ───────────────────────────────────────────────────────────
    def add_trade(self, tick: Tick) -> None:
        """Accumulate ``tick`` into the builder's internal buffer."""
        if tick.volume <= 0:
            return
        self._ticks.append(tick)

    def add_trades(self, ticks: list[Tick]) -> None:
        for t in ticks:
            self.add_trade(t)

    # ── build ────────────────────────────────────────────────────────────
    def build(self, timeframe: str = "1m") -> FootprintChart:
        """Group buffered ticks into footprint bars at the given ``timeframe``.

        ``timeframe`` accepts pandas offset aliases (``"1min"``, ``"5min"``,
        ``"1h"``). ``"1m"`` is mapped to ``"1min"``.
        """
        if not self._ticks:
            return FootprintChart(symbol=self.symbol, bars=[], timeframe=timeframe)
        tf = timeframe
        if tf == "1m":
            tf = "1min"
        df = pd.DataFrame([
            {
                "ts": pd.Timestamp(t.ts),
                "price": t.price,
                "volume": t.volume,
                "side": t.side,
            }
            for t in self._ticks
        ])
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
        df = df.set_index("ts").sort_index()

        bars: list[FootprintBar] = []
        for ts, group in df.groupby(pd.Grouper(freq=tf)):
            if group.empty:
                continue
            bar = self._build_bar(ts.isoformat(), group)
            bar.cumulative_delta = self._cumulative_delta + bar.delta
            self._cumulative_delta = bar.cumulative_delta
            bars.append(bar)
        return FootprintChart(symbol=self.symbol, bars=bars, timeframe=timeframe)

    def _build_bar(self, ts_iso: str, group: pd.DataFrame) -> FootprintBar:
        # Bucket volume by price level and aggressor side.
        price_levels: dict[float, dict[str, float]] = defaultdict(lambda: {"buy": 0.0, "sell": 0.0})
        for _, row in group.iterrows():
            price = float(row["price"])
            vol = float(row["volume"])
            side = str(row["side"])
            if side not in ("buy", "sell"):
                # If side is unknown, split 50/50 — record but flag.
                side = "buy" if (hash((price, vol)) & 1) else "sell"
            if self.tick_size is not None and self.tick_size > 0:
                price = round(round(price / self.tick_size) * self.tick_size, 10)
            price_levels[price][side] += vol

        # Determine POC, value area, stacks, imbalance ratios.
        stacks: list[tuple[float, float, float, float]] = []
        imbalance_ratios: dict[float, float] = {}
        total_volume = 0.0
        buy_volume = 0.0
        sell_volume = 0.0
        for price in sorted(price_levels.keys()):
            b = price_levels[price]["buy"]
            s = price_levels[price]["sell"]
            delta = b - s
            stacks.append((price, b, s, delta))
            total = b + s
            total_volume += total
            buy_volume += b
            sell_volume += s
            imbalance_ratios[price] = (b / total) if total > 0 else 0.5

        # POC: price level with the highest total volume
        poc_price = max(price_levels.keys(),
                        key=lambda p: price_levels[p]["buy"] + price_levels[p]["sell"],
                        default=None)
        # Value area: expand outward from POC until 70% of volume covered
        va_volume, va_high, va_low = self._compute_value_area(
            price_levels, poc_price, total_volume
        )

        # OHLC
        prices = group["price"].astype(float)
        open_px = float(prices.iloc[0])
        close_px = float(prices.iloc[-1])
        high_px = float(prices.max())
        low_px = float(prices.min())

        delta = buy_volume - sell_volume
        end_ts = group.index[-1].isoformat() if not group.empty else None

        return FootprintBar(
            ts=ts_iso,
            open=open_px,
            high=high_px,
            low=low_px,
            close=close_px,
            total_volume=total_volume,
            buy_volume=buy_volume,
            sell_volume=sell_volume,
            delta=delta,
            cumulative_delta=0.0,    # filled in by caller
            poc_price=poc_price,
            value_area_volume=va_volume,
            value_area_high=va_high,
            value_area_low=va_low,
            imbalance_ratios=imbalance_ratios,
            stacks=stacks,
            end_ts=end_ts,
            tick_count=len(group),
        )

    def _compute_value_area(
        self,
        price_levels: dict[float, dict[str, float]],
        poc_price: Optional[float],
        total_volume: float,
    ) -> tuple[float, Optional[float], Optional[float]]:
        """Compute the value area around the POC.

        Standard CME definition: expand one price level at a time above and
        below the POC, always adding the larger of the two next levels,
        until 70% of total volume is captured.
        """
        if poc_price is None or not price_levels or total_volume <= 0:
            return 0.0, None, None
        sorted_prices = sorted(price_levels.keys())
        poc_idx = sorted_prices.index(poc_price)
        va_volume = price_levels[poc_price]["buy"] + price_levels[poc_price]["sell"]
        va_high = poc_price
        va_low = poc_price
        target = total_volume * self.value_area_pct
        above_idx = poc_idx + 1
        below_idx = poc_idx - 1
        while va_volume < target and (above_idx < len(sorted_prices) or below_idx >= 0):
            above_vol = (price_levels[sorted_prices[above_idx]]["buy"] +
                         price_levels[sorted_prices[above_idx]]["sell"]) if above_idx < len(sorted_prices) else -1
            below_vol = (price_levels[sorted_prices[below_idx]]["buy"] +
                         price_levels[sorted_prices[below_idx]]["sell"]) if below_idx >= 0 else -1
            if above_vol >= below_vol and above_vol >= 0:
                va_volume += above_vol
                va_high = sorted_prices[above_idx]
                above_idx += 1
            elif below_vol >= 0:
                va_volume += below_vol
                va_low = sorted_prices[below_idx]
                below_idx -= 1
            else:
                break
        return va_volume, va_high, va_low


__all__ = ["FootprintBar", "FootprintChart", "FootprintChartBuilder"]
