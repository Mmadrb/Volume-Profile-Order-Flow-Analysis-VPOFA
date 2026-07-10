"""Tests for v7 universe point-in-time features + historical funding."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd
import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.universe import (
    UNIVERSE, is_listed_at, universe_at, filter_df_to_listed_period,
    get_meta, all_symbols, enabled_symbols,
)
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


# ─────────────────────────────────────────────────────────────────────────────
# Point-in-time universe
# ─────────────────────────────────────────────────────────────────────────────

def test_is_listed_at_before_listing_date_returns_false():
    """A symbol cannot appear in a backtest before its listing date."""
    # SOL/USDT listed 2020-09-01
    assert not is_listed_at("SOL/USDT", "2020-01-01")


def test_is_listed_at_after_listing_date_returns_true():
    assert is_listed_at("SOL/USDT", "2021-01-01")


def test_is_listed_at_unknown_symbol_returns_false():
    assert not is_listed_at("UNKNOWN/USDT", "2024-01-01")


def test_is_listed_at_with_datetime():
    when = datetime(2021, 6, 1, tzinfo=timezone.utc)
    assert is_listed_at("SOL/USDT", when)


def test_universe_at_excludes_unlisted():
    """universe_at(2020-01-01) excludes symbols listed after that date."""
    listed_early = universe_at("2020-01-01")
    # SOL listed 2020-09 — should NOT be in 2020-01 universe
    assert "SOL/USDT" not in listed_early
    # BTC was always listed
    assert "BTC/USDT" in listed_early


def test_universe_at_excludes_disabled_by_default():
    """universe_at excludes disabled symbols (BNB) by default."""
    listed = universe_at("2024-01-01")
    assert "BNB/USDT" not in listed


def test_universe_at_includes_disabled_when_requested():
    """include_disabled=True includes disabled symbols."""
    listed = universe_at("2024-01-01", include_disabled=True)
    assert "BNB/USDT" in listed


def test_filter_df_to_listed_period_drops_pre_listing_rows():
    """OHLCV data before the listing date is dropped."""
    # Build a fake df spanning 2020-01 to 2021-12 (tz-aware UTC)
    ts = pd.date_range("2020-01-01", "2021-12-31", freq="D", tz="UTC")
    df = pd.DataFrame({
        "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1,
    }, index=ts)
    # SOL listed 2020-09-01
    filtered = filter_df_to_listed_period(df, "SOL/USDT")
    # First row should be >= 2020-09-01
    assert filtered.index[0] >= pd.Timestamp("2020-09-01", tz="UTC")


def test_filter_df_no_op_for_always_listed_symbol():
    """A symbol with no listing_date returns df unchanged."""
    ts = pd.date_range("2020-01-01", "2020-12-31", freq="D", tz="UTC")
    df = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
                       index=ts)
    # Force a symbol with no listing_date by using an unknown one
    filtered = filter_df_to_listed_period(df, "UNKNOWN/USDT")
    assert len(filtered) == len(df)


def test_filter_df_works_with_tz_naive_index():
    """The filter should also work with tz-naive indexes."""
    ts = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    df = pd.DataFrame({
        "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1,
    }, index=ts)
    filtered = filter_df_to_listed_period(df, "SOL/USDT")
    assert filtered.index[0] >= pd.Timestamp("2020-09-01")


def test_all_symbols_includes_disabled():
    """all_symbols returns the full catalog including disabled."""
    all_syms = all_symbols()
    assert "BNB/USDT" in all_syms
    assert "BTC/USDT" in all_syms


def test_enabled_symbols_excludes_disabled():
    enabled = enabled_symbols()
    assert "BNB/USDT" not in enabled
    assert "BTC/USDT" in enabled


def test_get_meta_returns_symbol_meta():
    meta = get_meta("BTC/USDT")
    assert meta is not None
    assert meta.category == "major"
    assert meta.canonical == "BTC/USDT"
    assert "binance" in meta.venues


def test_get_meta_returns_none_for_unknown():
    assert get_meta("UNKNOWN/USDT") is None


def test_universe_has_listing_date_for_every_symbol():
    """Every symbol in the v7 universe should have a listing_date (v7 requirement)."""
    for sym, meta in UNIVERSE.items():
        assert meta.listing_date is not None, f"{sym} missing listing_date"
