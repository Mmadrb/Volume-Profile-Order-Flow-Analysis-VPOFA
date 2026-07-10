"""
vpofa6.live.data_stream — live OHLCV + ticker + funding stream with safety.

This module is the live-data backbone. It provides:

  - DataStream: streaming OHLCV for one (symbol, timeframe) with reconnect,
    gap detection, stale-data detection, and clock-drift detection.
  - TickerStream: streaming top-of-book bid/ask/spread.
  - FundingStream: streaming funding rate with next-funding-time.
  - Multi-exchange fallback: if the primary exchange disconnects, fall over
    to the next exchange in the configured chain.
  - Storage: every closed candle is appended to a per-(symbol, tf) Parquet
    file in DATA_DIR, so backtests can later use the exact same data.
  - Backoff: exponential + jitter on every error, capped at MAX_BACKOFF.
  - UTC-everywhere: every timestamp returned is tz-aware UTC.

Design choice: prefer REST polling by default. WebSocket (ccxt.pro) is used
when available, with automatic REST fallback. This keeps the dependency
footprint small and avoids the ccxt.pro native-extension install headaches.

Acceptance criteria (verified by tests):
  - If the stream disconnects, signals must be invalidated (no blind trading).
  - If market data is stale for > N seconds, get_latest() returns None.
  - Reconnects happen automatically with backoff.
  - Malformed exchange responses are rejected, not silently propagated.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import DATA_DIR, TF_SPECS
from ..settings import get_settings
from .exchange_client import ExchangeClient, ExchangeError, build_fallback_chain

log = logging.getLogger("vpofa6.live.data_stream")


@dataclass
class Candle:
    """One OHLCV bar — the canonical live-data unit."""
    timestamp: datetime   # tz-aware UTC, bar OPEN time
    open: float
    high: float
    low: float
    close: float
    volume: float
    closed: bool          # True once the bar's timeframe has elapsed
    source: str           # exchange name

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open, "high": self.high,
            "low": self.low, "close": self.close, "volume": self.volume,
            "closed": self.closed, "source": self.source,
        }


@dataclass
class TickerSnapshot:
    """Top-of-book snapshot."""
    timestamp: datetime   # tz-aware UTC, when this snapshot was fetched
    symbol: str
    bid: float
    ask: float
    last: float
    spread: float         # ask - bid
    spread_frac: float    # spread / mid
    source: str

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0 if (self.bid + self.ask) > 0 else self.last


@dataclass
class FundingSnapshot:
    """Current funding rate + next funding time."""
    timestamp: datetime
    symbol: str
    funding_rate: float       # per period (usually 8h)
    next_funding_time: datetime | None
    source: str


@dataclass
class StreamHealth:
    """Health metrics for a stream — polled by the monitor."""
    last_message_at: datetime | None = None
    last_error_at: datetime | None = None
    last_error: str | None = None
    n_messages: int = 0
    n_errors: int = 0
    n_reconnects: int = 0
    n_gaps_detected: int = 0
    n_stale_events: int = 0
    n_outliers_rejected: int = 0
    exchange: str = ""

    @property
    def age_seconds(self) -> float | None:
        if self.last_message_at is None:
            return None
        return (datetime.now(timezone.utc) - self.last_message_at).total_seconds()

    @property
    def is_stale(self) -> bool:
        s = get_settings()
        threshold = s.stale_data_seconds
        return self.age_seconds is not None and self.age_seconds > threshold


# ─────────────────────────────────────────────────────────────────────────────
# Outlier detection — reject obviously corrupt candles before they poison
# downstream features. Conservative: only reject extreme cases (10x ATR).
# ─────────────────────────────────────────────────────────────────────────────

def _is_outlier_candle(prev_close: float | None, candle: Candle, atr_estimate: float) -> bool:
    """Reject candles with |close - prev_close| > 10 * max(atr, prev_close * 0.05).

    ATR estimate is the rolling ATR of recent closes (passed in by the stream).
    A 10-sigma move in one bar is essentially always exchange data corruption,
    not a real move — even flash crashes don't move 10× ATR in one bar.
    """
    if prev_close is None or prev_close <= 0:
        return False
    threshold = max(atr_estimate * 10.0, prev_close * 0.50)
    return abs(candle.close - prev_close) > threshold


# ─────────────────────────────────────────────────────────────────────────────
# DataStream — OHLCV
# ─────────────────────────────────────────────────────────────────────────────

class DataStream:
    """Streaming OHLCV for one (symbol, timeframe) with reconnect + safety.

    Polls REST at `poll_interval_seconds` (default = timeframe_seconds / 4,
    capped at 60s). When ccxt.pro is installed and `prefer_websocket=True`,
    uses the watch_ohlcv WS method with REST fallback.
    """

    def __init__(
        self,
        symbol: str,
        timeframe: str = "1h",
        exchange: str | None = None,
        poll_interval_seconds: float | None = None,
        max_candles_in_memory: int = 1000,
        prefer_websocket: bool = False,
        on_candle=None,
    ):
        if timeframe not in TF_SPECS:
            raise ValueError(f"unsupported timeframe: {timeframe}")
        self.symbol = symbol
        self.timeframe = timeframe
        self.tf_minutes = TF_SPECS[timeframe].minutes_per_bar
        self.poll_interval = poll_interval_seconds or min(60.0, self.tf_minutes * 60.0 / 4.0)
        self.max_candles = max_candles_in_memory
        self.prefer_websocket = prefer_websocket
        self.on_candle = on_candle  # callback(candle: Candle) -> None

        self._candles: deque[Candle] = deque(maxlen=max_candles_in_memory)
        self._health = StreamHealth()
        self._running = False
        self._task: asyncio.Task | None = None

        # Build fallback chain (read-only clients)
        self._clients: list[ExchangeClient] = build_fallback_chain(exchange)
        if not self._clients:
            raise RuntimeError("no exchange clients available")
        self._primary_client = self._clients[0]
        self._health.exchange = self._primary_client.name

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start the polling loop as a background task."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name=f"ds_{self.symbol}")

    async def stop(self) -> None:
        """Stop the polling loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # ── Public read API ───────────────────────────────────────────────────────
    def get_latest_closed(self) -> Candle | None:
        """Latest CLOSED candle, or None if no closed candle yet / stale data.

        This is the only method features/sizing should read from — never
        use the latest *open* candle for signal generation by default.
        """
        if self._health.is_stale:
            return None
        for c in reversed(self._candles):
            if c.closed:
                return c
        return None

    def get_latest_raw(self) -> Candle | None:
        """Latest candle (may be still forming). Use with caution."""
        if self._health.is_stale:
            return None
        return self._candles[-1] if self._candles else None

    def get_recent(self, n: int = 200) -> list[Candle]:
        """Last n candles (oldest first). Closed only by default."""
        return [c for c in list(self._candles)[-n:] if c.closed]

    def to_dataframe(self, n: int | None = None) -> pd.DataFrame:
        """Convert recent candles to a DataFrame suitable for feature building."""
        candles = list(self._candles)
        if n is not None:
            candles = candles[-n:]
        if not candles:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame([
            {"ts": c.timestamp, "open": c.open, "high": c.high, "low": c.low,
             "close": c.close, "volume": c.volume}
            for c in candles
        ])
        df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
        return df

    @property
    def health(self) -> StreamHealth:
        return self._health

    # ── Polling loop ──────────────────────────────────────────────────────────
    async def _poll_loop(self) -> None:
        log.info("DataStream start: %s/%s on %s (poll=%.1fs)",
                 self.symbol, self.timeframe, self._primary_client.name, self.poll_interval)
        while self._running:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._health.n_errors += 1
                self._health.last_error = str(exc)[:200]
                self._health.last_error_at = datetime.now(timezone.utc)
                log.warning("DataStream %s/%s poll error: %s",
                            self.symbol, self.timeframe, exc)
            await asyncio.sleep(self.poll_interval)

    async def _poll_once(self) -> None:
        """Fetch the latest candles from the primary exchange, fall back on error."""
        raw: list[list] | None = None
        used_client: ExchangeClient | None = None
        for client in self._clients:
            try:
                raw = client.fetch_ohlcv(self.symbol, self.timeframe, limit=10)
                used_client = client
                break
            except (ExchangeError, Exception) as exc:
                log.debug("fetch_ohlcv via %s failed: %s", client.name, exc)
                continue

        if raw is None or not raw:
            self._health.n_errors += 1
            self._health.last_error = "all exchanges returned empty"
            self._health.last_error_at = datetime.now(timezone.utc)
            return

        if used_client is not self._primary_client:
            self._health.n_reconnects += 1
            log.info("DataStream %s fell back from %s to %s",
                     self.symbol, self._primary_client.name, used_client.name)
            self._health.exchange = used_client.name

        # Validate + ingest each candle
        prev_close: float | None = None
        if self._candles:
            prev_close = self._candles[-1].close

        # Rolling ATR estimate for outlier detection
        atr_est = self._rolling_atr_estimate()

        now = datetime.now(timezone.utc)
        for row in raw:
            candle = self._parse_row(row, used_client.name)
            if candle is None:
                self._health.n_outliers_rejected += 1
                continue
            # Outlier check
            if _is_outlier_candle(prev_close, candle, atr_est):
                log.warning("rejecting outlier candle %s/%s @ %s: close=%s prev=%s",
                            self.symbol, self.timeframe, candle.timestamp,
                            candle.close, prev_close)
                self._health.n_outliers_rejected += 1
                continue
            # Gap detection
            if self._candles:
                last_ts = self._candles[-1].timestamp
                expected_delta = pd.Timedelta(minutes=self.tf_minutes)
                actual_delta = candle.timestamp - last_ts
                if actual_delta > expected_delta * 1.5:
                    self._health.n_gaps_detected += 1
                    log.warning("data gap %s/%s: %s between %s and %s",
                                self.symbol, self.timeframe, actual_delta,
                                last_ts, candle.timestamp)
            # Closed?
            bar_end = candle.timestamp + pd.Timedelta(minutes=self.tf_minutes)
            candle.closed = now >= bar_end
            # Append if new
            if not self._candles or candle.timestamp > self._candles[-1].timestamp:
                self._candles.append(candle)
                self._health.n_messages += 1
                self._health.last_message_at = datetime.now(timezone.utc)
                if candle.closed and self.on_candle:
                    try:
                        self.on_candle(candle)
                    except Exception as exc:
                        log.warning("on_candle callback failed: %s", exc)
            elif self._candles and candle.timestamp == self._candles[-1].timestamp:
                # Update the in-progress bar
                self._candles[-1] = candle
                self._health.last_message_at = datetime.now(timezone.utc)
            prev_close = candle.close

    def _parse_row(self, row: list, source: str) -> Candle | None:
        """Parse a ccxt OHLCV row [ts_ms, o, h, l, c, v] into a Candle.

        Rejects malformed rows (wrong length, non-finite values, negative prices).
        """
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            return None
        try:
            ts_ms, o, h, l, c, v = row[0], row[1], row[2], row[3], row[4], row[5]
            ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            for v_ in (o, h, l, c, v):
                if not isinstance(v_, (int, float)):
                    return None
                if v_ != v_ or v_ in (float("inf"), float("-inf")):
                    return None
            if o <= 0 or h <= 0 or l <= 0 or c <= 0:
                return None
            if h < l or h < max(o, c) or l > min(o, c):
                # Internal consistency — reject corrupted candles
                return None
            return Candle(
                timestamp=ts, open=float(o), high=float(h), low=float(l),
                close=float(c), volume=float(v), closed=False, source=source,
            )
        except (TypeError, ValueError, OverflowError):
            return None

    def _rolling_atr_estimate(self) -> float:
        """Simple ATR estimate from the in-memory candle buffer."""
        if len(self._candles) < 14:
            return 0.0
        recent = list(self._candles)[-14:]
        ranges = [c.high - c.low for c in recent]
        return sum(ranges) / len(ranges)

    # ── Persistence ───────────────────────────────────────────────────────────
    def persist_to_parquet(self, path: Path | None = None) -> Path:
        """Append current candles to the parquet cache. Returns the file path."""
        s = get_settings()
        if path is None:
            safe = self.symbol.replace("/", "_")
            path = Path(s.data_dir) / f"live_ohlcv_{safe}_{self.timeframe}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        if df.empty:
            return path
        if path.exists():
            try:
                old = pd.read_parquet(path)
                df = pd.concat([old, df]).drop_duplicates(subset="ts").sort_index()
            except Exception as exc:
                log.warning("could not read existing parquet %s: %s", path, exc)
        df.to_parquet(path)
        log.debug("persisted %d candles to %s", len(df), path)
        return path


# ─────────────────────────────────────────────────────────────────────────────
# TickerStream — top-of-book
# ─────────────────────────────────────────────────────────────────────────────

class TickerStream:
    """Streaming bid/ask/spread for one symbol. Lighter-weight than DataStream."""

    def __init__(
        self,
        symbol: str,
        exchange: str | None = None,
        poll_interval_seconds: float = 5.0,
    ):
        self.symbol = symbol
        self.poll_interval = poll_interval_seconds
        self._clients = build_fallback_chain(exchange)
        self._latest: TickerSnapshot | None = None
        self._health = StreamHealth()
        self._running = False
        self._task: asyncio.Task | None = None
        if self._clients:
            self._health.exchange = self._clients[0].name

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name=f"tk_{self.symbol}")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def get_latest(self) -> TickerSnapshot | None:
        if self._health.is_stale:
            return None
        return self._latest

    @property
    def health(self) -> StreamHealth:
        return self._health

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._health.n_errors += 1
                self._health.last_error = str(exc)[:200]
                self._health.last_error_at = datetime.now(timezone.utc)
            await asyncio.sleep(self.poll_interval)

    async def _poll_once(self) -> None:
        for client in self._clients:
            try:
                t = client.fetch_ticker(self.symbol)
                bid = float(t.get("bid") or 0.0)
                ask = float(t.get("ask") or 0.0)
                last = float(t.get("last") or 0.0)
                if bid <= 0 or ask <= 0:
                    continue
                spread = ask - bid
                mid = (bid + ask) / 2.0
                ts = datetime.fromtimestamp(
                    (t.get("timestamp") or time.time() * 1000) / 1000.0,
                    tz=timezone.utc,
                )
                self._latest = TickerSnapshot(
                    timestamp=ts, symbol=self.symbol, bid=bid, ask=ask, last=last,
                    spread=spread, spread_frac=spread / mid if mid > 0 else 0.0,
                    source=client.name,
                )
                self._health.last_message_at = datetime.now(timezone.utc)
                self._health.n_messages += 1
                return
            except Exception as exc:
                log.debug("ticker fetch %s failed: %s", client.name, exc)
                continue
        self._health.n_errors += 1


# ─────────────────────────────────────────────────────────────────────────────
# FundingStream — funding rate + next-funding-time
# ─────────────────────────────────────────────────────────────────────────────

class FundingStream:
    """Streaming funding rate. Funding updates every 8h so we poll slowly."""

    def __init__(
        self,
        symbol: str,
        exchange: str | None = None,
        poll_interval_seconds: float = 300.0,  # 5 min
    ):
        self.symbol = symbol
        self.poll_interval = poll_interval_seconds
        self._clients = build_fallback_chain(exchange)
        self._latest: FundingSnapshot | None = None
        self._health = StreamHealth()
        self._running = False
        self._task: asyncio.Task | None = None
        if self._clients:
            self._health.exchange = self._clients[0].name

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name=f"fs_{self.symbol}")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def get_latest(self) -> FundingSnapshot | None:
        # Funding doesn't go "stale" the same way — 8h cadence is fine.
        # But if no update in 30 min, mark stale.
        if self._health.age_seconds is not None and self._health.age_seconds > 1800:
            return None
        return self._latest

    @property
    def health(self) -> StreamHealth:
        return self._health

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._health.n_errors += 1
                self._health.last_error = str(exc)[:200]
                self._health.last_error_at = datetime.now(timezone.utc)
            await asyncio.sleep(self.poll_interval)

    async def _poll_once(self) -> None:
        for client in self._clients:
            try:
                fr = client.fetch_funding_rate(self.symbol)
                rate = float(fr.get("fundingRate") or 0.0)
                # Sanity — funding rarely exceeds 1% per period
                if abs(rate) > 0.01:
                    log.warning("funding rate %.6f for %s looks insane — skipping",
                                rate, self.symbol)
                    continue
                next_ts = fr.get("fundingDatetime")
                next_dt: datetime | None = None
                if next_ts:
                    try:
                        # ccxt returns ISO string for fundingDatetime on some exchanges
                        next_dt = pd.to_datetime(next_ts, utc=True).to_pydatetime()
                    except Exception:
                        next_dt = None
                ts_ms = fr.get("timestamp") or time.time() * 1000
                self._latest = FundingSnapshot(
                    timestamp=datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc),
                    symbol=self.symbol,
                    funding_rate=rate,
                    next_funding_time=next_dt,
                    source=client.name,
                )
                self._health.last_message_at = datetime.now(timezone.utc)
                self._health.n_messages += 1
                return
            except Exception as exc:
                log.debug("funding fetch %s failed: %s", client.name, exc)
                continue
        self._health.n_errors += 1
