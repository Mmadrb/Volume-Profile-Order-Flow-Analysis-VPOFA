"""
VPOFA6 V8 — Tick processor.

Real-time tick ingestion, aggregation, and storage. The :class:`TickProcessor`
is the entry point for all tick-level order-flow analytics in V8.

A :class:`Tick` carries an aggressor side (``buy``/``sell``/``unknown``)
that MUST come from the venue (e.g. Binance takerSide, IBKR tickType
BID_ASK vs TRADE, OANDA pricing flags). The processor never guesses the
side from candle heuristics — this is V8 quality requirement #6.
"""
from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.config import TICK_DATA_DIR

logger = logging.getLogger(__name__)


@dataclass
class Tick:
    """A single tick (trade or quote update)."""
    ts: str                                  # ISO-8601 UTC
    symbol: str
    price: float
    volume: float
    side: str = "unknown"                    # buy | sell | unknown
    exchange: str = ""
    trade_id: Optional[str] = None
    bid: Optional[float] = None
    ask: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def ts_dt(self) -> datetime:
        return datetime.fromisoformat(self.ts.replace("Z", "+00:00"))


class TickProcessor:
    """
    Real-time tick processor with rolling statistics.

    The processor keeps a sliding window of the last ``window`` ticks for
    O(1) imbalance updates and emits derived metrics on each tick.
    """

    def __init__(
        self,
        symbol: str,
        window: int = 100,
        store_dir: Optional[Path] = None,
    ) -> None:
        self.symbol: str = symbol
        self.window: int = window
        self.store_dir: Path = store_dir or TICK_DATA_DIR
        self.store_dir.mkdir(parents=True, exist_ok=True)

        # Rolling buffers — O(1) append/pop on deque
        self._prices: deque[float] = deque(maxlen=window)
        self._volumes: deque[float] = deque(maxlen=window)
        self._sides: deque[str] = deque(maxlen=window)
        self._ts: deque[str] = deque(maxlen=window)

        # Running aggregates for O(1) imbalance
        self._buy_count: int = 0
        self._sell_count: int = 0
        self._unknown_count: int = 0
        self._buy_vol: float = 0.0
        self._sell_vol: float = 0.0

        # Block-trade detection state
        self._all_vols: list[float] = []        # for percentile threshold
        self._large_prints: list[Tick] = []

        # Latest processed result
        self._latest: dict = {}

    # ── ingest ───────────────────────────────────────────────────────────
    def process_tick(self, tick: Tick) -> dict:
        """
        Process ``tick`` and return a dict of derived metrics.

        Updates the rolling window in O(1) and returns:

          * ``tick_imbalance``        — buy_vol - sell_vol over window.
          * ``tick_imbalance_ratio``  — (buy_vol - sell_vol) / total.
          * ``vwap_window``           — volume-weighted avg price.
          * ``last_price``, ``last_volume``, ``last_side``.
          * ``is_large_print``        — True if volume exceeds p95 of history.
        """
        # Remove oldest element's contribution if window is full.
        if len(self._prices) == self.window:
            old_side = self._sides[0]
            old_vol = self._volumes[0]
            if old_side == "buy":
                self._buy_count -= 1
                self._buy_vol -= old_vol
            elif old_side == "sell":
                self._sell_count -= 1
                self._sell_vol -= old_vol
            else:
                self._unknown_count -= 1

        self._prices.append(tick.price)
        self._volumes.append(tick.volume)
        self._sides.append(tick.side)
        self._ts.append(tick.ts)

        if tick.side == "buy":
            self._buy_count += 1
            self._buy_vol += tick.volume
        elif tick.side == "sell":
            self._sell_count += 1
            self._sell_vol += tick.volume
        else:
            self._unknown_count += 1

        total_vol = self._buy_vol + self._sell_vol
        imbalance = self._buy_vol - self._sell_vol
        imbalance_ratio = imbalance / total_vol if total_vol > 0 else 0.0

        # VWAP over the window
        if self._prices:
            arr_p = np.asarray(self._prices, dtype=np.float64)
            arr_v = np.asarray(self._volumes, dtype=np.float64)
            tot_v = arr_v.sum()
            vwap = float((arr_p * arr_v).sum() / tot_v) if tot_v > 0 else tick.price
        else:
            vwap = tick.price

        # Large-print detection (rolling 95th percentile)
        self._all_vols.append(tick.volume)
        if len(self._all_vols) > 10_000:
            # Trim occasionally to avoid unbounded growth
            self._all_vols = self._all_vols[-5_000:]
        is_large_print = False
        if len(self._all_vols) >= 30:
            threshold = float(np.percentile(self._all_vols, 95))
            is_large_print = tick.volume >= threshold
            if is_large_print:
                self._large_prints.append(tick)
                if len(self._large_prints) > 1_000:
                    self._large_prints = self._large_prints[-500:]

        result = {
            "ts": tick.ts,
            "symbol": tick.symbol,
            "last_price": tick.price,
            "last_volume": tick.volume,
            "last_side": tick.side,
            "vwap_window": vwap,
            "tick_imbalance": imbalance,
            "tick_imbalance_ratio": imbalance_ratio,
            "buy_vol_window": self._buy_vol,
            "sell_vol_window": self._sell_vol,
            "buy_count_window": self._buy_count,
            "sell_count_window": self._sell_count,
            "is_large_print": is_large_print,
        }
        self._latest = result
        return result

    # ── batch helpers ────────────────────────────────────────────────────
    def aggregate_to_bars(
        self,
        ticks: list[Tick],
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        """
        Build an OHLCV DataFrame from ``ticks`` at the given ``timeframe``.

        ``timeframe`` accepts pandas offset aliases (``"1min"``, ``"5min"``,
        ``"1h"``, ``"1D"``). Default ``"1m"`` is mapped to ``"1min"``.
        """
        if not ticks:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume",
                                         "buy_volume", "sell_volume", "delta"])
        tf = timeframe
        if tf == "1m":
            tf = "1min"
        df = pd.DataFrame([t.to_dict() for t in ticks])
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
        df = df.set_index("ts").sort_index()
        agg = {
            "price": ["first", "max", "min", "last"],
            "volume": "sum",
        }
        grouped = df["price"].resample(tf).agg(["first", "max", "min", "last"])
        vol = df["volume"].resample(tf).sum()
        buy_vol = df[df["side"] == "buy"]["volume"].resample(tf).sum().fillna(0.0)
        sell_vol = df[df["side"] == "sell"]["volume"].resample(tf).sum().fillna(0.0)
        out = pd.DataFrame({
            "open": grouped["first"],
            "high": grouped["max"],
            "low": grouped["min"],
            "close": grouped["last"],
            "volume": vol,
            "buy_volume": buy_vol,
            "sell_volume": sell_vol,
            "delta": buy_vol - sell_vol,
        }).dropna(subset=["open"])
        out.index.name = "ts"
        return out.reset_index()

    def compute_tick_imbalance(self, ticks: list[Tick], window: int = 100) -> float:
        """Compute (buy_vol - sell_vol) over the last ``window`` ticks."""
        if not ticks:
            return 0.0
        recent = ticks[-window:]
        buy = sum(t.volume for t in recent if t.side == "buy")
        sell = sum(t.volume for t in recent if t.side == "sell")
        return buy - sell

    def detect_large_prints(
        self,
        ticks: list[Tick],
        threshold_pct: float = 0.95,
    ) -> list[Tick]:
        """Return ticks whose volume is at or above the ``threshold_pct``
        percentile of the supplied population."""
        if len(ticks) < 2:
            return list(ticks)
        vols = np.array([t.volume for t in ticks], dtype=np.float64)
        threshold = float(np.percentile(vols, threshold_pct * 100))
        return [t for t in ticks if t.volume >= threshold]

    # ── storage ──────────────────────────────────────────────────────────
    def store_ticks(self, ticks: list[Tick], symbol: str, date: str) -> Path:
        """
        Persist ``ticks`` to disk as parquet (preferred) or CSV fallback.

        File path: ``<TICK_DATA_DIR>/<symbol>/<date>.parquet``.
        """
        out_dir = self.store_dir / symbol
        out_dir.mkdir(parents=True, exist_ok=True)
        if not ticks:
            logger.warning("store_ticks called with empty list for %s %s", symbol, date)
            csv_path = out_dir / f"{date}.csv"
            csv_path.write_text("ts,symbol,price,volume,side,exchange\n", encoding="utf-8")
            return csv_path
        df = pd.DataFrame([t.to_dict() for t in ticks])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        try:
            out_path = out_dir / f"{date}.parquet"
            df.to_parquet(out_path, index=False)
            logger.info("Stored %d ticks to %s", len(ticks), out_path)
            return out_path
        except Exception as exc:
            logger.warning("Parquet write failed (%s); falling back to CSV", exc)
            out_path = out_dir / f"{date}.csv"
            df.to_csv(out_path, index=False)
            return out_path

    # ── introspection ────────────────────────────────────────────────────
    @property
    def latest(self) -> dict:
        return dict(self._latest)

    @property
    def large_prints(self) -> list[Tick]:
        return list(self._large_prints)

    def snapshot(self) -> dict:
        return {
            "symbol": self.symbol,
            "window": self.window,
            "buffered_ticks": len(self._prices),
            "buy_vol": self._buy_vol,
            "sell_vol": self._sell_vol,
            "imbalance": self._buy_vol - self._sell_vol,
            "imbalance_ratio": (
                (self._buy_vol - self._sell_vol) / (self._buy_vol + self._sell_vol)
                if (self._buy_vol + self._sell_vol) > 0 else 0.0
            ),
        }


__all__ = ["Tick", "TickProcessor"]
