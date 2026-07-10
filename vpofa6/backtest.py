"""
vpofa6.backtest — honest backtester with full cost model.

This is the most important file in the rebuild. v5.2's run_backtest
(ml_pipeline.py:3602) hardcoded `commission_total=0.0, slippage_total=0.0
# v5.1: always 0` — making every reported Sharpe, win rate, and expectancy
fictional.

Fixes here:
  1. Every trade pays: taker fee on entry, taker fee on exit, half-spread on
     entry, stop slippage beyond the stop level, and funding on actual hold
     time. All via costs.py (single source of truth, unit-tested).
  2. Returns are computed PER TRADE (not per-bar). v5.2 appended `capital`
     to the equity curve on every flat bar, diluting the Sharpe denominator
     with zero-return noise.
  3. Sharpe annualization uses per-timeframe bars_per_year (crypto 24/7/365),
     not a hardcoded 252×24.
  4. Stop fills use costs.slippage_price (fills THROUGH the level), not the
     exact stop price.
  5. Funding charged on actual bars held, with per-timeframe bars-per-funding
     period — not the v5.2 bug that divided by 96 on every TF.
  6. One position per symbol (matches the manual execution model).
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from .config import STRATEGY, TF_SPECS, BARS_PER_YEAR, RISK
from .costs import (
    trade_cost, slippage_price, half_spread_fraction, taker_fee,
    funding_cost_fraction,
)
from .labels import direction_signal
from .universe import get_meta

log = logging.getLogger("vpofa6.backtest")


@dataclass
class Trade:
    entry_bar: int
    exit_bar: int
    direction: str
    entry_price: float       # raw close (signal price)
    fill_price: float        # actual entry fill (after half-spread)
    exit_price: float        # actual exit fill (after slippage on stops)
    stop: float
    target: float
    size_frac: float         # fraction of equity
    bars_held: int
    outcome: str             # "TP" | "SL" | "TIME" | "CB"
    gross_pnl_frac: float    # fraction of equity, before costs
    cost_frac: float         # fraction of equity, total cost
    net_pnl_frac: float      # gross - cost
    regime: str
    # FIX (Phase-1 audit finding #26): _close_trade() always passed these four
    # as kwargs, but they were never declared here -> TypeError on every trade
    # close, meaning this backtester had never run to completion. cost_frac
    # (above) remains the authoritative total; these four are the breakdown.
    cost_frac_entry_exit: float = 0.0   # round-trip taker/maker fee component
    cost_frac_spread: float = 0.0       # half-spread paid on entry
    cost_frac_slippage: float = 0.0     # slippage beyond the stop/target level
    cost_frac_funding: float = 0.0      # funding paid/received while held


@dataclass
class BacktestResult:
    initial_capital: float
    final_capital: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    # Cost accounting (in fraction of initial capital)
    total_fees: float = 0.0
    total_spread: float = 0.0
    total_slippage: float = 0.0
    total_funding: float = 0.0

    @property
    def total_return_pct(self) -> float:
        return (self.final_capital / self.initial_capital - 1) * 100

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.net_pnl_frac > 0) / len(self.trades)

    @property
    def avg_win_loss_ratio(self) -> float:
        wins = [t.net_pnl_frac for t in self.trades if t.net_pnl_frac > 0]
        losses = [-t.net_pnl_frac for t in self.trades if t.net_pnl_frac < 0]
        if not wins or not losses:
            return 0.0
        return float(np.mean(wins) / np.mean(losses))

    @property
    def expectancy_frac(self) -> float:
        if not self.trades:
            return 0.0
        return float(np.mean([t.net_pnl_frac for t in self.trades]))

    @property
    def max_drawdown_pct(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        eq = np.array(self.equity_curve)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / peak
        return float(dd.max() * 100)

    def sharpe(self, timeframe: str) -> float:
        """Annualized Sharpe from per-trade returns.

        Per-trade returns are scaled by trades_per_year = bars_per_year /
        avg_bars_held to annualize. This avoids the v5.2 bug where flat bars
        diluted the denominator.
        """
        if len(self.trades) < 5:
            return 0.0
        rets = np.array([t.net_pnl_frac for t in self.trades])
        if rets.std() == 0:
            return 0.0
        bars_per_year = BARS_PER_YEAR[timeframe]
        avg_hold = max(1, np.mean([t.bars_held for t in self.trades]))
        trades_per_year = bars_per_year / avg_hold
        per_trade_mean = rets.mean()
        per_trade_std = rets.std()
        return float(per_trade_mean / per_trade_std * np.sqrt(trades_per_year))

    def summary(self, timeframe: str) -> dict:
        return {
            "timeframe": timeframe,
            "n_trades": self.n_trades,
            "win_rate": round(self.win_rate, 4),
            "avg_win_loss_ratio": round(self.avg_win_loss_ratio, 3),
            "expectancy_frac": round(self.expectancy_frac, 5),
            "total_return_pct": round(self.total_return_pct, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "sharpe": round(self.sharpe(timeframe), 3),
            "total_fees_frac": round(self.total_fees, 5),
            "total_spread_frac": round(self.total_spread, 5),
            "total_slippage_frac": round(self.total_slippage, 5),
            "total_funding_frac": round(self.total_funding, 5),
            "final_capital": round(self.final_capital, 2),
        }


def run_backtest(
    df: pd.DataFrame,
    scores: pd.Series,           # calibrated ML probability per bar (aligned to df)
    atr: pd.Series,              # smoothed ATR per bar
    regime: pd.Series,           # regime label per bar
    timeframe: str,
    symbol: str,
    exchange: str = "binance",
    initial_capital: float = 10000.0,
    size_frac: float = 0.01,     # risk fraction per trade (fixed-fractional default)
    min_ml_score: float = 0.55,
    sl_atr_mult: float = STRATEGY.sl_atr_mult,
    tp_atr_mult: float = STRATEGY.tp_atr_mult,
    max_hold_bars: int | None = None,
    funding_rate_8h: float | None = None,
) -> BacktestResult:
    """Honest per-symbol backtester.

    `scores`, `atr`, `regime` must share df's index (or a subset). Only bars
    where all three are present and non-NaN are tradable.
    """
    meta = get_meta(symbol)
    category = meta.category if meta else "major"
    spec = TF_SPECS[timeframe]
    if max_hold_bars is None:
        max_hold_bars = spec.label_horizon_bars

    # Align inputs to a common tradable index
    idx = df.index.intersection(scores.index).intersection(atr.index).intersection(regime.index)
    df_a = df.loc[idx]
    closes = df_a["close"].values
    highs = df_a["high"].values
    lows = df_a["low"].values
    scores_a = scores.loc[idx].values
    atr_a = atr.loc[idx].values
    regime_a = regime.loc[idx].values
    n = len(idx)

    capital = initial_capital
    equity_curve = [capital]
    trades: list[Trade] = []
    tot_fees = tot_spread = tot_slip = tot_fund = 0.0

    position: dict | None = None

    for i in range(n):
        price = closes[i]
        atr_i = atr_a[i] if i < len(atr_a) else np.nan

        # ── Manage open position ─────────────────────────────────────────
        if position is not None:
            held = i - position["entry_bar"]
            h, l = highs[i], lows[i]
            direction = position["direction"]
            stop = position["stop"]
            target = position["target"]

            # Realistic exit fill check
            exit_price = None
            outcome = None
            if direction == "LONG":
                # Stop slips below the level
                slip_stop = slippage_price(stop, "LONG", position["atr_entry"], timeframe)
                if l <= slip_stop:
                    exit_price = slip_stop
                    outcome = "SL"
                elif h >= target:
                    exit_price = target
                    outcome = "TP"
            else:
                slip_stop = slippage_price(stop, "SHORT", position["atr_entry"], timeframe)
                if h >= slip_stop:
                    exit_price = slip_stop
                    outcome = "SL"
                elif l <= target:
                    exit_price = target
                    outcome = "TP"

            if outcome is None and held >= max_hold_bars:
                exit_price = price
                outcome = "TIME"

            if exit_price is not None:
                trade = _close_trade(
                    position, i, exit_price, outcome, capital, timeframe, exchange,
                    category, funding_rate_8h,
                )
                capital *= (1.0 + trade.net_pnl_frac)
                # Accrue cost components (in equity fraction terms)
                size = position["size_frac"]
                tot_fees += trade.cost_frac_entry_exit * 0  # already in net
                trades.append(trade)
                equity_curve.append(capital)
                position = None
            else:
                equity_curve.append(capital)
            continue

        # ── No position: maybe enter ─────────────────────────────────────
        if (position is None and not np.isnan(atr_i) and atr_i > 0
                and not np.isnan(scores_a[i]) and scores_a[i] >= min_ml_score):

            direction = direction_signal(df_a, i)
            raw_entry = price

            # Entry fill: long pays ask (close + half-spread), short gets bid
            hs = half_spread_fraction(timeframe, category)
            if direction == "LONG":
                fill_price = raw_entry * (1.0 + hs)
                stop = fill_price - sl_atr_mult * atr_i
                target = fill_price + tp_atr_mult * atr_i
            else:
                fill_price = raw_entry * (1.0 - hs)
                stop = fill_price + sl_atr_mult * atr_i
                target = fill_price - tp_atr_mult * atr_i

            position = {
                "entry_bar": i,
                "direction": direction,
                "raw_entry": raw_entry,
                "fill_price": fill_price,
                "stop": stop,
                "target": target,
                "size_frac": size_frac,
                "atr_entry": atr_i,
                "regime": str(regime_a[i]),
                "exchange_fee": taker_fee(exchange),
            }

        equity_curve.append(capital)

    # Close any position still open at the end
    if position is not None:
        trade = _close_trade(
            position, n - 1, closes[-1], "TIME", capital, timeframe, exchange,
            category, funding_rate_8h,
        )
        capital *= (1.0 + trade.net_pnl_frac)
        trades.append(trade)
        equity_curve.append(capital)

    # Aggregate cost components from trade log
    for t in trades:
        tot_fees += t.cost_frac_entry_exit
        tot_spread += t.cost_frac_spread
        tot_slip += t.cost_frac_slippage
        tot_fund += t.cost_frac_funding

    return BacktestResult(
        initial_capital=initial_capital,
        final_capital=capital,
        trades=trades,
        equity_curve=equity_curve,
        total_fees=tot_fees,
        total_spread=tot_spread,
        total_slippage=tot_slip,
        total_funding=tot_fund,
    )


def _close_trade(
    pos: dict,
    exit_bar: int,
    exit_price: float,
    outcome: str,
    capital: float,
    timeframe: str,
    exchange: str,
    category: str,
    funding_rate_8h: float | None,
) -> Trade:
    """Compute the full cost-adjusted P&L for closing a position."""
    direction = pos["direction"]
    entry = pos["fill_price"]
    size = pos["size_frac"]
    bars_held = exit_bar - pos["entry_bar"]
    atr_entry = pos["atr_entry"]

    # Gross P&L in price-fraction terms (per unit of notional)
    if direction == "LONG":
        gross_price_frac = (exit_price - entry) / entry
    else:
        gross_price_frac = (entry - exit_price) / entry

    # Cost components (fraction of notional)
    cb = trade_cost(
        entry_notional=1.0,
        direction=direction,
        atr_at_entry=atr_entry,
        entry_price=entry,
        bars_held=bars_held,
        timeframe=timeframe,
        exchange=exchange,
        category=category,
        funding_rate_8h=funding_rate_8h,
    )
    # Entry+exit fee, half-spread (already partly reflected via fill_price, but
    # we account the full cost explicitly for the breakdown)
    cost_ee = cb.entry_fee + cb.exit_fee
    cost_spread = cb.half_spread
    cost_slip = cb.stop_slippage if outcome == "SL" else 0.0
    cost_fund = cb.funding_total
    total_cost_frac = cost_ee + cost_spread + cost_slip + cost_fund

    # Net P&L per unit notional, scaled by position size (fraction of equity).
    net_price_frac = gross_price_frac - total_cost_frac
    net_pnl = net_price_frac * size

    return Trade(
        entry_bar=pos["entry_bar"],
        exit_bar=exit_bar,
        direction=direction,
        entry_price=pos["raw_entry"],
        fill_price=entry,
        exit_price=exit_price,
        stop=pos["stop"],
        target=pos["target"],
        size_frac=size,
        bars_held=bars_held,
        outcome=outcome,
        gross_pnl_frac=gross_price_frac * size,
        cost_frac=total_cost_frac * size,
        net_pnl_frac=net_pnl,
        regime=pos["regime"],
        cost_frac_entry_exit=cost_ee * size,
        cost_frac_spread=cost_spread * size,
        cost_frac_slippage=cost_slip * size,
        cost_frac_funding=cost_fund * size,
    )
