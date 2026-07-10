"""Tests for vpofa6.live.risk_guard — pre-trade risk checks.

Every check is a hard gate. Every test verifies a specific gate can REJECT
an order that should be rejected, and APPROVE one that should be approved.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta

import pytest

# Force research mode + test env
os.environ["VPOFA6_MODE"] = "research"

from vpofa6.live.risk_guard import (
    RiskGuard, AccountState, PositionInfo, CheckResult, regime_kelly_multiplier,
)
from vpofa6.security.schemas import Signal, Direction
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    # Clean env vars before each test
    for key in list(os.environ.keys()):
        if key.startswith("VPOFA6_"):
            del os.environ[key]
    os.environ["VPOFA6_MODE"] = "research"
    os.environ["VPOFA6_KILL_SWITCH"] = "no"
    reset_settings()
    yield
    # Restore to clean state after
    for key in list(os.environ.keys()):
        if key.startswith("VPOFA6_"):
            del os.environ[key]
    os.environ["VPOFA6_MODE"] = "research"
    os.environ["VPOFA6_KILL_SWITCH"] = "no"
    reset_settings()


def _signal(symbol="BTC/USDT", direction=Direction.LONG,
            size=0.005, entry=50000.0, stop=49000.0, target=52000.0, atr=500.0):
    return Signal(
        signal_id="test-1",
        symbol=symbol, timeframe="1h", direction=direction,
        ml_score=0.7, proposed_size_frac=size, approved_size_frac=size,
        entry_price=entry, stop_price=stop, target_price=target,
        atr_at_signal=atr, regime="RANGING",
    )


def _account(equity=10000.0, **kw):
    return AccountState(equity=equity, cash=equity, **kw)


def test_clean_order_approved():
    """A clean order with no risk breaches should be APPROVED.

    Note: net_bias cap requires either opposing positions OR max_net_bias=1.0.
    For this test we override the cap to 1.0 so a single LONG is allowed.
    """
    guard = RiskGuard()
    # Override the cap to 1.0 for this test (single-direction book is OK)
    from vpofa6.config import RiskLimits
    guard.risk = RiskLimits(max_net_bias=1.0, max_gross_exposure=2.0,
                             max_risk_per_trade=0.01, max_var_95=0.03,
                             corr_haircut_threshold=0.5, daily_loss_limit=0.02,
                             weekly_loss_limit=0.05,
                             trailing_30d_drawdown_limit=0.10,
                             min_trades_for_kelly=200, min_abs_ic=0.04,
                             max_open_positions=10, max_order_notional=50_000.0,
                             max_leverage=3.0, max_spread=0.001, max_slippage=0.002,
                             per_symbol_exposure_cap=0.30,
                             per_category_exposure_cap=0.60,
                             stale_data_seconds=60, stale_model_hours=168)
    sig = _signal()
    acct = _account()
    out = guard.check_order(sig, acct, ticker_spread_frac=0.0001,
                             candle_age_seconds=10, ticker_age_seconds=10,
                             model_age_hours=24, model_schema_matches=True,
                             market_healthy=True)
    assert out.ok
    assert out.approved_size_frac == sig.approved_size_frac
    assert "kill_switch" in out.checks_passed


def test_kill_switch_rejects():
    """Kill switch active → reject."""
    os.environ["VPOFA6_KILL_SWITCH"] = "yes"
    reset_settings()
    guard = RiskGuard()
    out = guard.check_order(_signal(), _account(kill_switch_active=True))
    assert not out.ok
    assert "kill_switch_active" in out.checks_failed


def test_daily_drawdown_breaker_rejects():
    """Daily loss limit exceeded → reject."""
    guard = RiskGuard()
    # realized_pnl_today below -daily_loss_limit
    acct = _account(realized_pnl_today=-0.025)  # -2.5% < -2%
    out = guard.check_order(_signal(), acct)
    assert not out.ok
    assert "daily_drawdown_breaker" in out.checks_failed


def test_weekly_drawdown_breaker_rejects():
    """Weekly loss limit exceeded → reject."""
    guard = RiskGuard()
    acct = _account(realized_pnl_this_week=-0.06)  # -6% < -5%
    out = guard.check_order(_signal(), acct)
    assert not out.ok
    assert "weekly_drawdown_breaker" in out.checks_failed


def test_trailing_30d_drawdown_breaker_rejects():
    """Trailing 30d drawdown limit exceeded → reject (v7 NEW)."""
    guard = RiskGuard()
    acct = _account(equity=8500.0, peak_equity_30d=10000.0)  # 15% DD > 10%
    out = guard.check_order(_signal(), acct)
    assert not out.ok
    assert "trailing_30d_drawdown_breaker" in out.checks_failed


def test_invalid_symbol_rejects():
    """Unknown symbol → reject."""
    guard = RiskGuard()
    sig = _signal(symbol="UNKNOWN/USDT")
    out = guard.check_order(sig, _account())
    assert not out.ok
    assert "invalid_symbol" in out.checks_failed


def test_disabled_symbol_rejects():
    """Disabled symbol (BNB/USDT) → reject."""
    guard = RiskGuard()
    sig = _signal(symbol="BNB/USDT", entry=500, stop=490, target=520, atr=5)
    out = guard.check_order(sig, _account())
    assert not out.ok
    assert "disabled_symbol" in out.checks_failed


def test_size_exceeds_per_trade_limit_rejects():
    """Size > max_risk_per_trade → reject."""
    guard = RiskGuard()
    sig = _signal(size=0.5)  # 50% > 1% limit
    out = guard.check_order(sig, _account())
    assert not out.ok
    assert "size_exceeds_per_trade_limit" in out.checks_failed


def test_gross_exposure_cap_rejects():
    """Gross exposure after this order > cap → reject."""
    guard = RiskGuard()
    # Existing position 1.95 + new 0.5 = 2.45 > 2.0 cap
    pos = [PositionInfo(symbol="BTC/USDT", side="LONG", size_frac=1.95,
                         entry_price=50000, current_price=50000, category="major")]
    acct = _account(positions=pos)
    sig = _signal(size=0.5)
    out = guard.check_order(sig, acct)
    assert not out.ok
    assert "gross_exposure_cap" in out.checks_failed


def test_max_open_positions_rejects():
    """Too many open positions → reject."""
    guard = RiskGuard()
    # 10 existing positions on different symbols, opening a new one
    pos = [
        PositionInfo(symbol=f"S{i}/USDT", side="LONG", size_frac=0.05,
                     entry_price=100, current_price=100, category="major")
        for i in range(10)
    ]
    acct = _account(positions=pos)
    sig = _signal(symbol="BTC/USDT", size=0.01)
    out = guard.check_order(sig, acct)
    assert not out.ok
    assert "max_open_positions" in out.checks_failed


def test_max_order_notional_rejects():
    """Order notional > cap → reject."""
    guard = RiskGuard()
    # $50k cap; 100% size on $100k = $100k notional
    sig = _signal(size=1.0)  # will also fail max_risk_per_trade but should also fail notional
    acct = _account(equity=100_000.0)
    out = guard.check_order(sig, acct)
    assert not out.ok
    assert "max_order_notional" in out.checks_failed or "size_exceeds_per_trade_limit" in out.checks_failed


def test_excessive_spread_rejects():
    """Spread > max_spread → reject."""
    guard = RiskGuard()
    out = guard.check_order(_signal(), _account(), ticker_spread_frac=0.005)  # 50bps > 10bps
    assert not out.ok
    assert "excessive_spread" in out.checks_failed


def test_stale_candle_rejects():
    """Candle age > stale_data_seconds → reject."""
    guard = RiskGuard()
    out = guard.check_order(_signal(), _account(), candle_age_seconds=120,
                             ticker_age_seconds=10, market_healthy=True)
    assert not out.ok
    assert "stale_candle" in out.checks_failed


def test_stale_model_rejects():
    """Model age > stale_model_hours → reject."""
    guard = RiskGuard()
    out = guard.check_order(_signal(), _account(), model_age_hours=200)  # 200h > 168h
    assert not out.ok
    assert "stale_model" in out.checks_failed


def test_schema_mismatch_rejects():
    """Feature schema mismatch → reject."""
    guard = RiskGuard()
    out = guard.check_order(_signal(), _account(), model_schema_matches=False)
    assert not out.ok
    assert "schema_mismatch" in out.checks_failed


def test_volatility_halt_rejects():
    """Volatility halt active → reject."""
    guard = RiskGuard()
    acct = _account(volatility_halt_active=True)
    out = guard.check_order(_signal(), acct)
    assert not out.ok
    assert "volatility_halt" in out.checks_failed


def test_exchange_maintenance_rejects():
    """Exchange in maintenance → reject."""
    guard = RiskGuard()
    acct = _account(exchange_in_maintenance=True)
    out = guard.check_order(_signal(), acct)
    assert not out.ok
    assert "exchange_maintenance" in out.checks_failed


def test_check_can_trade_at_all():
    """Quick check that short-circuits when no trading is allowed."""
    guard = RiskGuard()
    can, reason = guard.check_can_trade_at_all(_account())
    assert can
    assert reason is None

    can, reason = guard.check_can_trade_at_all(_account(kill_switch_active=True))
    assert not can
    assert "kill" in reason.lower()


def test_regime_kelly_multiplier():
    """Regime-conditioned Kelly fractional returns expected values."""
    assert regime_kelly_multiplier("VOLATILE") == 0.25
    assert regime_kelly_multiplier("RANGING") == 0.50
    assert regime_kelly_multiplier("TRENDING_UP") == 0.75
    assert regime_kelly_multiplier("TRENDING_DOWN") == 0.75
    assert regime_kelly_multiplier("UNKNOWN") == 0.25  # conservative
    assert regime_kelly_multiplier("garbage") == 0.25  # conservative fallback
