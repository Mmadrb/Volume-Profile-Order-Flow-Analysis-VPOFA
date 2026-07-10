"""
tests/test_funding.py — tests for the Phase-2 live funding rate module.

v6.0 used a fixed 1bp/8h funding rate for every backtest, wrong by an order
of magnitude in either direction. Phase-2 adds vpofa6.funding with ccxt
fetch + disk cache + sane fallback. These tests cover the fallback path
(no live exchange in the sandbox) and the cache.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from vpofa6 import funding
from vpofa6.config import EXCHANGE_COSTS


def test_fetch_funding_rate_falls_back_to_default_on_no_exchange(monkeypatch):
    """Unknown symbol raises ValueError — known symbol with no exchange
    reachable falls back to config default silently."""
    # Force ccxt import to fail so the live path can't possibly succeed.
    def fake_build_exchange(name):
        raise RuntimeError("sandbox — no exchange access")
    monkeypatch.setattr(funding, "_build_exchange", fake_build_exchange)

    rate = funding.fetch_funding_rate("BTC/USDT", exchange="binance", use_cache=False)
    # Must be the binance default (0.0001) since the live path raised.
    assert rate == pytest.approx(EXCHANGE_COSTS["binance"].default_funding_8h)


def test_fetch_funding_rate_unknown_symbol_raises():
    with pytest.raises(ValueError):
        funding.fetch_funding_rate("NONSENSE/XYZ", use_cache=False)


def test_funding_cache_writes_and_reads(monkeypatch, tmp_path):
    """Disk cache should persist rate + fetched_at and be hit on second call."""
    fake_cache = tmp_path / "funding_cache.json"
    monkeypatch.setattr(funding, "_FUNDING_CACHE_FILE", fake_cache)

    # First call: live path raises → returns default. Should still cache the
    # default to avoid retrying every call.
    monkeypatch.setattr(funding, "_build_exchange",
                        lambda name: (_ for _ in ()).throw(RuntimeError("no exchange")))
    r1 = funding.fetch_funding_rate("BTC/USDT", exchange="binance", use_cache=True)
    assert fake_cache.exists()
    cache = json.loads(fake_cache.read_text())
    assert "BTC/USDT|binance" in cache

    # Second call: should hit cache (return same value, no second exception path).
    r2 = funding.fetch_funding_rate("BTC/USDT", exchange="binance", use_cache=True)
    assert r2 == pytest.approx(r1)


def test_fetch_many_returns_every_input_symbol(monkeypatch):
    """Failures must fall back to default — never raise out of fetch_many."""
    monkeypatch.setattr(funding, "_build_exchange",
                        lambda name: (_ for _ in ()).throw(RuntimeError("no exchange")))
    rates = funding.fetch_many(["BTC/USDT", "ETH/USDT", "DOGE/USDT"])
    assert set(rates.keys()) == {"BTC/USDT", "ETH/USDT", "DOGE/USDT"}
    for r in rates.values():
        assert isinstance(r, float)
        assert abs(r) < 0.01  # sane bound


def test_funding_sanity_check_rejects_insane_rate(monkeypatch, tmp_path):
    """A fetched rate of 50% per period should be replaced by the default."""
    fake_cache = tmp_path / "funding_cache.json"
    monkeypatch.setattr(funding, "_FUNDING_CACHE_FILE", fake_cache)

    class FakeExchange:
        def fetch_funding_rate(self, sym):
            return {"fundingRate": 0.5}   # 50% — insane

    monkeypatch.setattr(funding, "_build_exchange", lambda name: FakeExchange())
    rate = funding.fetch_funding_rate("BTC/USDT", exchange="binance", use_cache=False)
    assert rate == pytest.approx(EXCHANGE_COSTS["binance"].default_funding_8h)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
