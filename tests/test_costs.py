"""
tests/test_costs.py — referenced by vpofa6/costs.py's own docstring
("unit-tested in tests/test_costs.py") since the module was written, but it
never existed anywhere in the delivered project (Phase-1 audit finding #29).
"""

from __future__ import annotations

import pytest

from vpofa6.costs import (
    taker_fee, round_trip_fee, half_spread_bps, spread_category_multiplier,
    half_spread_fraction, slippage_price, funding_periods_held,
    funding_cost_fraction, trade_cost,
)


def test_round_trip_fee_is_double_taker():
    for exch in ["binance", "bybit", "okx", "kucoin"]:
        assert round_trip_fee(exch) == pytest.approx(2.0 * taker_fee(exch))


def test_taker_fees_are_positive_and_reasonable():
    for exch in ["binance", "bybit", "okx", "kucoin"]:
        fee = taker_fee(exch)
        assert 0.0 < fee < 0.01, f"{exch} taker fee {fee} outside sane bounds"


def test_spread_widens_for_less_liquid_categories():
    """major should always be the tightest; meme the widest — monotonic ladder."""
    order = ["major", "l1", "l2", "defi", "meme"]
    mults = [spread_category_multiplier(c) for c in order]
    assert mults == sorted(mults), f"category multipliers not monotonic: {list(zip(order, mults))}"
    assert spread_category_multiplier("major") < spread_category_multiplier("meme")


def test_half_spread_fraction_positive_for_all_timeframes():
    for tf in ["5m", "15m", "1h", "4h", "1d"]:
        for cat in ["major", "l1", "l2", "defi", "meme"]:
            hs = half_spread_fraction(tf, cat)
            assert hs > 0, f"half-spread must be positive ({tf}, {cat})"


def test_slippage_moves_fill_against_the_trader():
    """This is the direct fix for the legacy 'stops fill exactly at the stop
    level' bug (ml_pipeline.py:3782). A LONG's stop must fill BELOW the
    stop price (worse); a SHORT's stop must fill ABOVE it (also worse)."""
    stop, atr, tf = 100.0, 2.0, "1h"
    long_fill = slippage_price(stop, "LONG", atr, tf)
    short_fill = slippage_price(stop, "SHORT", atr, tf)
    assert long_fill < stop, "LONG stop must fill worse (lower) than the nominal level"
    assert short_fill > stop, "SHORT stop must fill worse (higher) than the nominal level"


def test_slippage_scales_with_atr():
    stop, tf = 100.0, "1h"
    small = slippage_price(stop, "LONG", atr_at_entry=1.0, timeframe=tf)
    large = slippage_price(stop, "LONG", atr_at_entry=5.0, timeframe=tf)
    assert (stop - large) > (stop - small), "higher volatility must slip more, not less"


def test_funding_sign_favors_the_side_receiving_it():
    """Longs pay positive funding; shorts receive it (negative cost = credit)."""
    long_cost = funding_cost_fraction(bars_held=48, timeframe="1h", exchange="binance",
                                       side="LONG", funding_rate_8h=0.0001)
    short_cost = funding_cost_fraction(bars_held=48, timeframe="1h", exchange="binance",
                                        side="SHORT", funding_rate_8h=0.0001)
    assert long_cost > 0, "long should pay (positive cost) when funding rate is positive"
    assert short_cost < 0, "short should receive (negative cost) when funding rate is positive"
    assert long_cost == pytest.approx(-short_cost)


def test_funding_periods_scale_with_hold_time():
    short_hold = funding_periods_held(bars_held=4, timeframe="1h", exchange="binance")
    long_hold = funding_periods_held(bars_held=48, timeframe="1h", exchange="binance")
    assert long_hold > short_hold, "holding longer must accrue more funding events"


def test_trade_cost_total_is_never_zero_for_a_real_trade():
    """The direct regression test for the legacy bug this module replaces:
    commission_total=0.0, slippage_total=0.0 hardcoded 'for backward compat'
    (ml_pipeline.py:3926-3927), which made every historical backtest metric
    fictional. A real trade must always carry a nonzero fee+spread cost."""
    cost = trade_cost(
        entry_notional=1000.0, direction="LONG", atr_at_entry=2.0,
        entry_price=100.0, bars_held=24, timeframe="1h", exchange="binance",
        category="major", funding_rate_8h=0.0001,
    )
    assert cost.entry_fee > 0
    assert cost.exit_fee > 0
    assert cost.half_spread > 0
    assert cost.stop_slippage > 0
    # total excludes funding sign-flipping the conclusion: fee+spread+slippage
    # alone (i.e. everything except funding) must be strictly positive.
    assert (cost.entry_fee + cost.exit_fee + cost.half_spread + cost.stop_slippage) > 0


def test_trade_cost_scales_with_holding_period():
    short = trade_cost(1000.0, "LONG", 2.0, 100.0, bars_held=1,
                        timeframe="1h", exchange="binance", funding_rate_8h=0.0002)
    long_ = trade_cost(1000.0, "LONG", 2.0, 100.0, bars_held=100,
                        timeframe="1h", exchange="binance", funding_rate_8h=0.0002)
    assert long_.funding_total >= short.funding_total, "more bars held -> more funding accrued"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
