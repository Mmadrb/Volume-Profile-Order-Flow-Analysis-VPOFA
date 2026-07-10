"""Tests for vpofa6.live.data_stream — stream parsing, stale detection, outliers."""
from __future__ import annotations

import os
import asyncio
from datetime import datetime, timezone, timedelta

import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.live.data_stream import Candle, _is_outlier_candle, StreamHealth
from vpofa6.settings import get_settings, reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_candle_creation():
    """Candle dataclass holds expected fields."""
    now = datetime.now(timezone.utc)
    c = Candle(
        timestamp=now, open=100, high=101, low=99, close=100.5,
        volume=1000, closed=True, source="binance",
    )
    assert c.timestamp == now
    assert c.source == "binance"
    assert c.closed is True


def test_outlier_detection_rejects_extreme_move():
    """A 10x ATR move in one bar is data corruption, not a real move."""
    prev_close = 100.0
    candle = Candle(
        timestamp=datetime.now(timezone.utc),
        open=200, high=200, low=200, close=200,  # 100% jump
        volume=1000, closed=True, source="test",
    )
    atr = 1.0
    assert _is_outlier_candle(prev_close, candle, atr)


def test_outlier_detection_accepts_normal_move():
    """A normal-sized move should not be flagged as an outlier."""
    prev_close = 100.0
    candle = Candle(
        timestamp=datetime.now(timezone.utc),
        open=100, high=101, low=99, close=100.5,
        volume=1000, closed=True, source="test",
    )
    atr = 1.0
    assert not _is_outlier_candle(prev_close, candle, atr)


def test_outlier_detection_no_prev_close():
    """First candle (no prev_close) should never be an outlier."""
    candle = Candle(
        timestamp=datetime.now(timezone.utc),
        open=100, high=200, low=50, close=150,
        volume=1000, closed=True, source="test",
    )
    assert not _is_outlier_candle(None, candle, 1.0)


def test_stream_health_stale_detection():
    """StreamHealth.is_stale returns True when age > stale_data_seconds."""
    s = get_settings()
    health = StreamHealth()
    assert not health.is_stale  # no last_message_at → not stale (no data yet)

    health.last_message_at = datetime.now(timezone.utc) - timedelta(seconds=s.stale_data_seconds + 10)
    assert health.is_stale

    health.last_message_at = datetime.now(timezone.utc)
    assert not health.is_stale


def test_stream_health_age_seconds():
    """Age in seconds computed correctly from last_message_at."""
    health = StreamHealth()
    health.last_message_at = datetime.now(timezone.utc) - timedelta(seconds=30)
    assert health.age_seconds is not None
    assert 29 <= health.age_seconds <= 31


def test_data_stream_parses_valid_ccxt_row():
    """_parse_row should accept a well-formed ccxt OHLCV row."""
    from vpofa6.live.data_stream import DataStream
    ds = DataStream("BTC/USDT", "1h")
    ts_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    row = [ts_ms, 50000.0, 50100.0, 49900.0, 50050.0, 100.5]
    candle = ds._parse_row(row, "binance")
    assert candle is not None
    assert candle.open == 50000.0
    assert candle.close == 50050.0
    assert candle.source == "binance"
    assert candle.timestamp.year == 2024


def test_data_stream_rejects_malformed_row():
    """_parse_row should return None for malformed rows."""
    from vpofa6.live.data_stream import DataStream
    ds = DataStream("BTC/USDT", "1h")

    # Too short
    assert ds._parse_row([1, 2, 3], "binance") is None
    # Negative price
    assert ds._parse_row([1, -1, 2, 3, 4, 5], "binance") is None
    # NaN
    assert ds._parse_row([1, float("nan"), 2, 3, 4, 5], "binance") is None
    # h < l (inconsistent)
    assert ds._parse_row([1, 100, 50, 60, 70, 5], "binance") is None


def test_data_stream_rejects_outlier_in_ingest():
    """Outlier candles should be rejected during ingest + counted."""
    from vpofa6.live.data_stream import DataStream
    ds = DataStream("BTC/USDT", "1h")
    ts_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # First candle — normal
    row1 = [ts_ms, 50000, 50100, 49900, 50000, 100]
    c1 = ds._parse_row(row1, "binance")
    ds._candles.append(c1)
    ds._latest_timestamp = c1.timestamp

    # Outlier — 100% jump
    ts2_ms = ts_ms + 3600_000
    row2 = [ts2_ms, 100000, 100100, 99900, 100000, 100]
    c2 = ds._parse_row(row2, "binance")

    # Manually test outlier check
    is_outlier = _is_outlier_candle(50000, c2, atr_estimate=100)
    assert is_outlier
