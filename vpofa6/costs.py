"""
vpofa6.costs — transaction cost model for crypto perpetual futures.

Replaces v5.2's hardcoded `commission_total=0.0, slippage_total=0.0
# v5.1: always 0` (ml_pipeline.py:3926-3927), which made every backtest
metric fictional.

All costs are FRACTIONS of notional unless noted. Every function is pure
and unit-tested in tests/test_costs.py.

Model components:
  - round-trip commission: taker fee paid on ENTRY and EXIT (we assume taker
    fills because market/stop orders take liquidity).
  - half-spread entry cost: we enter at the signal close, but the realistic
    fill is at the ask (long) / bid (short), i.e. close +/- half-spread.
  - stop slippage: stops fill THROUGH the level, not at it. Model as
    stop +/- k*ATR where k scales by timeframe (intrTF intraday slips more).
  - funding: paid every `funding_period_hours` on perp notional; sign depends
    on side + funding rate (longs pay positive funding, shorts receive it).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import EXCHANGE_COSTS, TF_SPECS, STRATEGY


@dataclass(frozen=True)
class CostBreakdown:
    """One trade's full cost decomposition, in fraction of entry notional."""
    entry_fee: float
    exit_fee: float
    half_spread: float
    stop_slippage: float
    funding_total: float
    @property
    def total(self) -> float:
        return (self.entry_fee + self.exit_fee + self.half_spread
                + self.stop_slippage + self.funding_total)


# ─────────────────────────────────────────────────────────────────────────────
# SPREAD ESTIMATE
# Crypto perp top-of-book spread is typically 1 tick on liquid majors. We
# don't have L2 in scope (per audit, real LOB is a V3 item), so we model
# half-spread as a function of timeframe — faster TFs have relatively wider
# effective spread vs ATR because the signal bar's close is mid, and a market
# order immediately crosses to the top-of-book ask/bid.
# ─────────────────────────────────────────────────────────────────────────────

def half_spread_bps(timeframe: str) -> float:
    """Half-spread in basis points of price, by timeframe.

    Conservative estimates for liquid majors (BTC/ETH). For mid-caps actual
    spread can be 2-5x wider — costs.py applies a category multiplier.
    """
    base_bps = {
        "5m":  2.0,   # 0.02%
        "15m": 2.0,
        "1h":  2.0,
        "4h":  3.0,
        "1d":  4.0,
    }
    return base_bps.get(timeframe, 3.0)


def spread_category_multiplier(category: str) -> float:
    """Widen spread estimate for thinner books (meme/defi/mid-cap)."""
    return {
        "major": 1.0,
        "l1":    1.5,
        "l2":    2.0,
        "defi":  2.5,
        "meme":  3.0,
    }.get(category, 2.0)


def half_spread_fraction(timeframe: str, category: str = "major") -> float:
    """Half-spread as a fraction of price (e.g. 0.0002 = 2bps)."""
    return (half_spread_bps(timeframe) / 1e4) * spread_category_multiplier(category)


# ─────────────────────────────────────────────────────────────────────────────
# COMMISSION
# ─────────────────────────────────────────────────────────────────────────────

def taker_fee(exchange: str) -> float:
    """Taker fee fraction for one side, on the given exchange."""
    return EXCHANGE_COSTS[exchange].taker_fee


def round_trip_fee(exchange: str) -> float:
    """Total commission fraction for entry + exit (both taker)."""
    return 2.0 * EXCHANGE_COSTS[exchange].taker_fee


# ─────────────────────────────────────────────────────────────────────────────
# STOP SLIPPAGE
# v5.2 filled stops exactly at the stop level (ml_pipeline.py:3782). Real
# stops slip — model the slippage as k*ATR beyond the stop, against the
# position direction.
# ─────────────────────────────────────────────────────────────────────────────

def slippage_price(
    stop_price: float,
    direction: str,
    atr_at_entry: float,
    timeframe: str,
) -> float:
    """Realistic stop fill price.

    For a LONG, the stop is below; a breakdown fills SHORT (sell) into the
    drop, so the fill is BELOW stop by k*ATR.  For a SHORT, fill is ABOVE.
    """
    k = TF_SPECS[timeframe].slippage_atr_mult
    slip = k * atr_at_entry
    if direction == "LONG":
        return stop_price - slip
    return stop_price + slip


# ─────────────────────────────────────────────────────────────────────────────
# FUNDING
# Perp funding: longs pay shorts when funding rate > 0. Charged every
# funding_period_hours (8h standard). v5.2 hard-coded a 1% annual rate and
# divided by (365*3) regardless of TF — wrong on every TF except 5m.
#
# Here we charge based on ACTUAL hold time and the venue's funding cadence.
# ─────────────────────────────────────────────────────────────────────────────

def funding_periods_held(
    bars_held: int,
    timeframe: str,
    exchange: str,
) -> int:
    """How many funding events occur during a hold of `bars_held` bars.

    funding event every `funding_period_hours`; bar is `minutes_per_bar`.
    """
    spec = TF_SPECS[timeframe]
    funding_hours = EXCHANGE_COSTS[exchange].funding_period_hours
    bar_hours = spec.minutes_per_bar / 60.0
    total_hours = bars_held * bar_hours
    return int(total_hours // funding_hours)


def funding_cost_fraction(
    bars_held: int,
    timeframe: str,
    exchange: str,
    side: str,
    funding_rate_8h: float | None = None,
) -> float:
    """Funding cost as a fraction of notional, signed (positive = cost).

    Longs pay +rate, shorts pay -rate (i.e. shorts receive when rate>0).
    A negative return means funding was favorable to this side.
    """
    if funding_rate_8h is None:
        funding_rate_8h = EXCHANGE_COSTS[exchange].default_funding_8h
    n_periods = funding_periods_held(bars_held, timeframe, exchange)
    sign = +1.0 if side == "LONG" else -1.0
    return sign * n_periods * funding_rate_8h


# ─────────────────────────────────────────────────────────────────────────────
# FULL TRADE COST BREAKDOWN
# ─────────────────────────────────────────────────────────────────────────────

def trade_cost(
    entry_notional: float,
    direction: str,
    atr_at_entry: float,
    entry_price: float,
    bars_held: int,
    timeframe: str,
    exchange: str,
    category: str = "major",
    funding_rate_8h: float | None = None,
) -> CostBreakdown:
    """Full cost decomposition for one round-trip trade.

    All returned values are FRACTIONS of entry notional, so the caller does:
        realized_pnl = gross_pnl_fraction - cost.total
    """
    ef = EXCHANGE_COSTS[exchange].taker_fee          # entry fee (fraction)
    xf = EXCHANGE_COSTS[exchange].taker_fee          # exit fee (fraction)
    hs = half_spread_fraction(timeframe, category)   # half-spread (fraction)

    # Stop slippage as fraction of notional = (slip distance / price).
    slip_abs = TF_SPECS[timeframe].slippage_atr_mult * atr_at_entry
    ss = (slip_abs / entry_price) if entry_price > 0 else 0.0

    fc = funding_cost_fraction(
        bars_held, timeframe, exchange, direction, funding_rate_8h
    )
    # Funding cost is signed; a favorable funding (shorts in contango) reduces
    # total cost. We keep the sign — caller sums algebraically.
    return CostBreakdown(
        entry_fee=ef,
        exit_fee=xf,
        half_spread=hs,
        stop_slippage=ss,
        funding_total=fc,
    )
