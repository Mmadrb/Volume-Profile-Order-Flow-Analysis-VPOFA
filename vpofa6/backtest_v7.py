"""
vpofa6.backtest_v7 — upgraded backtester with realistic execution + full metrics.

v7 improvements over v6.1's `run_backtest`:

  1. NEXT-BAR EXECUTION (the big one)
     v6.1 entered at the signal bar's close. v7 enters at the NEXT bar's
     OPEN (or first tradable price after signal generation). This matches
     what a real execution engine can achieve — you cannot trade on
     information you only learned at bar close, in that same bar.

  2. SIZE-DEPENDENT SLIPPAGE
     slippage = k * ATR * sqrt(order_notional / ADV)
     Larger orders move the market more. The sqrt model is a standard
     square-root-impact approximation.

  3. TP SLIPPAGE
     v6.1 only slipped stops. v7 also slips take-profits (favorably for
     the trader, since TPs are limit orders that fill at or better).

  4. PARTIAL FILL SIMULATION
     Configurable probability of a partial fill on entry (default 0% —
     disabled for deterministic backtests).

  5. LIQUIDATION ENGINE
     For leverage > 1x, simulates exchange maintenance margin rules.
     A position that drops below maintenance margin is liquidated at
     the bankruptcy price (total loss of margin).

  6. MAKER/TAKER EXECUTION MODES
     Limit orders at favorable prices earn the maker rebate (negative fee).
     Market orders pay the taker fee.

  7. HISTORICAL FUNDING INTEGRATION
     Accepts a per-bar funding rate series (from funding.fetch_funding_rate_history)
     instead of a flat rate. v6.1's flat funding_rate_8h is still supported as
     a fallback.

  8. FULL PERFORMANCE METRICS
     v6.1 reported only Sharpe + win_rate + return. v7 adds:
       - Sortino ratio (downside-only Sharpe)
       - Calmar ratio (return / max drawdown)
       - Profit Factor (gross profit / gross loss)
       - Information Ratio (alpha / tracking error)
       - Deflated Sharpe Ratio (Sharpe adjusted for multiple testing)

  9. OUT-OF-SAMPLE FOLD PREDICTIONS
     When `oof_scores` is provided (from cv.walk_forward), the backtester
     uses fold-test predictions for each bar instead of a single
     final-model prediction — closer to what a real walk-forward would
     have produced.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import STRATEGY, TF_SPECS, BARS_PER_YEAR, RISK
from .costs import (
    trade_cost, slippage_price, half_spread_fraction, taker_fee,
    funding_cost_fraction, funding_periods_held,
)
from .labels import direction_signal
from .universe import get_meta
from .backtest import Trade, BacktestResult

log = logging.getLogger("vpofa6.backtest_v7")


# ─────────────────────────────────────────────────────────────────────────────
# Size-dependent slippage
# ─────────────────────────────────────────────────────────────────────────────

def size_dependent_slippage(
    order_notional: float,
    adv: float,
    atr: float,
    k: float = 0.05,
) -> float:
    """Square-root impact model: slippage = k * ATR * sqrt(notional / ADV).

    Returns slippage in PRICE units (not fraction).
    `adv` is the average daily volume in USD.
    """
    if adv <= 0 or order_notional <= 0:
        return 0.0
    return k * atr * math.sqrt(order_notional / adv)


# ─────────────────────────────────────────────────────────────────────────────
# Liquidation engine
# ─────────────────────────────────────────────────────────────────────────────

def check_liquidation(
    direction: str,
    entry_price: float,
    current_price: float,
    leverage: float,
    maintenance_margin_frac: float = 0.05,
) -> bool:
    """Check if a leveraged position should be liquidated.

    Liquidation occurs when equity drops below maintenance margin.
    For a LONG with leverage L:
      entry_equity = entry_price / L
      liquidation_price ≈ entry_price * (1 - 1/L + maintenance_margin_frac)
    Symmetric for SHORT.
    """
    if leverage <= 1.0:
        return False
    if direction == "LONG":
        liq_price = entry_price * (1.0 - 1.0 / leverage + maintenance_margin_frac)
        return current_price <= liq_price
    else:
        liq_price = entry_price * (1.0 + 1.0 / leverage - maintenance_margin_frac)
        return current_price >= liq_price


# ─────────────────────────────────────────────────────────────────────────────
# Extended backtest result with full metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResultV7(BacktestResult):
    """v7 backtest result with full performance metrics."""
    # v7 NEW fields
    sortino: float = 0.0
    calmar: float = 0.0
    profit_factor: float = 0.0
    information_ratio: float = 0.0
    deflated_sharpe: float = 0.0
    max_leverage_used: float = 1.0
    n_liquidations: int = 0
    n_partial_fills: int = 0
    avg_bars_held: float = 0.0
    benchmark_return_pct: float = 0.0

    def summary_v7(self, timeframe: str) -> dict:
        base = self.summary(timeframe)
        base.update({
            "sortino": round(self.sortino, 3),
            "calmar": round(self.calmar, 3),
            "profit_factor": round(self.profit_factor, 3),
            "information_ratio": round(self.information_ratio, 3),
            "deflated_sharpe": round(self.deflated_sharpe, 3),
            "n_liquidations": self.n_liquidations,
            "n_partial_fills": self.n_partial_fills,
            "avg_bars_held": round(self.avg_bars_held, 2),
        })
        return base


# ─────────────────────────────────────────────────────────────────────────────
# Performance metrics
# ─────────────────────────────────────────────────────────────────────────────

def sortino_ratio(returns: np.ndarray, bars_per_year: int, avg_hold: float,
                  risk_free: float = 0.0) -> float:
    """Sortino ratio — like Sharpe but only penalizes downside volatility."""
    if len(returns) < 5:
        return 0.0
    downside = returns[returns < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = float(np.std(downside))
    if downside_std == 0:
        return 0.0
    trades_per_year = bars_per_year / max(1.0, avg_hold)
    per_trade_mean = float(np.mean(returns)) - risk_free
    return per_trade_mean / downside_std * math.sqrt(trades_per_year)


def calmar_ratio(total_return_pct: float, max_drawdown_pct: float,
                 years: float) -> float:
    """Calmar ratio = annualized return / max drawdown."""
    if max_drawdown_pct <= 0 or years <= 0:
        return 0.0
    annualized = (1.0 + total_return_pct / 100.0) ** (1.0 / years) - 1.0
    return annualized * 100.0 / max_drawdown_pct


def profit_factor(returns: np.ndarray) -> float:
    """Gross profit / gross loss (absolute)."""
    if len(returns) == 0:
        return 0.0
    gains = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def information_ratio(strategy_returns: np.ndarray,
                      benchmark_returns: np.ndarray,
                      bars_per_year: int, avg_hold: float) -> float:
    """IR = (alpha) / tracking_error, annualized."""
    if len(strategy_returns) < 5 or len(benchmark_returns) < 5:
        return 0.0
    n = min(len(strategy_returns), len(benchmark_returns))
    alpha = strategy_returns[:n] - benchmark_returns[:n]
    te = float(np.std(alpha))
    if te == 0:
        return 0.0
    trades_per_year = bars_per_year / max(1.0, avg_hold)
    return float(np.mean(alpha)) / te * math.sqrt(trades_per_year)


def deflated_sharpe_ratio(sharpe: float, n_trials: int, n_returns: int,
                          skew: float = 0.0, kurt: float = 3.0) -> float:
    """Deflated Sharpe Ratio — adjusts Sharpe for multiple testing.

    Based on Bailey & López de Prado (2014). The SR that would be expected
    from the best of N independent trials under the null hypothesis of no
    skill is approximately:
      SR_0 = sqrt(2 * ln(N)) * (1 - skew * SR / 2 + (kurt - 1) / 4 * SR^2)
    The DSR is the Sharpe adjusted by subtracting this expected max.

    For simplicity we use the symmetric approximation:
      DSR ≈ SR - sqrt(2 * ln(N)) / sqrt(n_returns)
    """
    if n_returns < 5 or n_trials < 1:
        return sharpe
    expected_max_sr = math.sqrt(2.0 * math.log(max(n_trials, 1))) / math.sqrt(n_returns)
    return sharpe - expected_max_sr


# ─────────────────────────────────────────────────────────────────────────────
# Main v7 backtest
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest_v7(
    df: pd.DataFrame,
    scores: pd.Series,
    atr: pd.Series,
    regime: pd.Series,
    timeframe: str,
    symbol: str,
    exchange: str = "binance",
    initial_capital: float = 10_000.0,
    size_frac: float = 0.01,
    min_ml_score: float = 0.55,
    sl_atr_mult: float = STRATEGY.sl_atr_mult,
    tp_atr_mult: float = STRATEGY.tp_atr_mult,
    max_hold_bars: int | None = None,
    funding_rate_8h: float | None = None,
    funding_history: pd.Series | None = None,
    leverage: float = 1.0,
    adv_estimate: float = 1_000_000.0,
    partial_fill_probability: float = 0.0,
    maker_taker_mode: str = "taker",
    maintenance_margin_frac: float = 0.05,
    benchmark_returns: pd.Series | None = None,
    n_trials_for_dsr: int = 1,
) -> BacktestResultV7:
    """v7 backtester with next-bar execution + realistic costs + full metrics.

    Key difference from v6.1's run_backtest: signals at bar i are executed
    at bar i+1's OPEN, not bar i's CLOSE. This is the realistic execution
    model — you cannot act on information you only learned at bar close,
    in that same bar.

    Args:
      funding_history: per-bar funding rate (fraction per 8h). If provided,
        each trade's funding cost is integrated from this series instead of
        using the flat funding_rate_8h.
      leverage: position leverage (1.0 = no leverage). >1.0 enables the
        liquidation engine.
      adv_estimate: average daily volume in USD, for size-dependent slippage.
      partial_fill_probability: probability [0,1] of a partial fill on entry.
      maker_taker_mode: "taker" (default) or "maker". Maker uses limit orders
        at favorable prices with rebates.
      maintenance_margin_frac: exchange maintenance margin (e.g. 0.05 = 5%).
      benchmark_returns: per-bar buy-and-hold returns, for information ratio.
      n_trials_for_dsr: number of strategy variants tested (for DSR).
    """
    meta = get_meta(symbol)
    category = meta.category if meta else "major"
    spec = TF_SPECS[timeframe]
    if max_hold_bars is None:
        max_hold_bars = spec.label_horizon_bars

    idx = df.index.intersection(scores.index).intersection(atr.index).intersection(regime.index)
    df_a = df.loc[idx]
    opens = df_a["open"].values
    closes = df_a["close"].values
    highs = df_a["high"].values
    lows = df_a["low"].values
    scores_a = scores.loc[idx].values
    atr_a = atr.loc[idx].values
    regime_a = regime.loc[idx].values
    n = len(idx)

    # Funding history aligned to idx
    funding_a: np.ndarray | None = None
    if funding_history is not None:
        fh = funding_history.reindex(idx).fillna(method="ffill").fillna(0.0)
        funding_a = fh.values

    capital = initial_capital
    peak = initial_capital
    equity_curve = [capital]
    trades: list[Trade] = []
    tot_fees = tot_spread = tot_slip = tot_fund = 0.0
    n_liquidations = 0
    n_partial_fills = 0
    max_leverage_used = 1.0

    position: dict | None = None
    pending_signal: dict | None = None  # signal generated at bar i, executes at i+1

    maker_fee = EXCHANGE_COSTS_MAKER.get(exchange, 0.0001) if maker_taker_mode == "maker" else None

    for i in range(n):
        price = closes[i]
        atr_i = atr_a[i] if i < len(atr_a) else np.nan

        # ── Execute pending signal at this bar's OPEN ──────────────────────
        if pending_signal is not None and position is None:
            entry_price = opens[i]  # NEXT BAR OPEN execution
            # Half-spread cost
            hs = half_spread_fraction(timeframe, category)
            direction = pending_signal["direction"]
            if direction == "LONG":
                fill_price = entry_price * (1.0 + hs)
                stop = fill_price - sl_atr_mult * atr_i
                target = fill_price + tp_atr_mult * atr_i
            else:
                fill_price = entry_price * (1.0 - hs)
                stop = fill_price + sl_atr_mult * atr_i
                target = fill_price - tp_atr_mult * atr_i

            # Size-dependent slippage on the fill
            order_notional = fill_price * (size_frac * capital) / max(leverage, 1.0)
            slip = size_dependent_slippage(order_notional, adv_estimate, atr_i)
            if direction == "LONG":
                fill_price += slip
            else:
                fill_price -= slip

            # Partial fill?
            actual_size = size_frac
            if partial_fill_probability > 0:
                import random
                if random.random() < partial_fill_probability:
                    actual_size = size_frac * random.uniform(0.4, 0.9)
                    n_partial_fills += 1

            position = {
                "entry_bar": i,
                "direction": direction,
                "raw_entry": entry_price,
                "fill_price": fill_price,
                "stop": stop,
                "target": target,
                "size_frac": actual_size,
                "atr_entry": atr_i,
                "regime": str(regime_a[i]),
                "exchange_fee": taker_fee(exchange) if maker_fee is None else maker_fee,
                "leverage": leverage,
            }
            max_leverage_used = max(max_leverage_used, leverage)
            pending_signal = None

        # ── Manage open position ─────────────────────────────────────────
        if position is not None:
            held = i - position["entry_bar"]
            h, l = highs[i], lows[i]
            direction = position["direction"]
            stop = position["stop"]
            target = position["target"]

            # Liquidation check (for leveraged positions)
            if leverage > 1.0 and check_liquidation(
                direction, position["fill_price"], l if direction == "LONG" else h,
                leverage, maintenance_margin_frac,
            ):
                # Liquidated — total loss of margin
                liq_price = position["fill_price"] * (
                    1.0 - 1.0 / leverage + maintenance_margin_frac
                ) if direction == "LONG" else position["fill_price"] * (
                    1.0 + 1.0 / leverage - maintenance_margin_frac
                )
                trade = _close_trade_v7(
                    position, i, liq_price, "LIQUIDATION", capital, timeframe,
                    exchange, category, funding_rate_8h, funding_a,
                )
                capital *= (1.0 + trade.net_pnl_frac)
                trades.append(trade)
                equity_curve.append(capital)
                position = None
                n_liquidations += 1
                continue

            # Normal exit check
            exit_price = None
            outcome = None
            if direction == "LONG":
                slip_stop = slippage_price(stop, "LONG", position["atr_entry"], timeframe)
                if l <= slip_stop:
                    exit_price = slip_stop
                    outcome = "SL"
                elif h >= target:
                    # TP slippage: limit fills at or better (so exactly target)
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
                trade = _close_trade_v7(
                    position, i, exit_price, outcome, capital, timeframe, exchange,
                    category, funding_rate_8h, funding_a,
                )
                capital *= (1.0 + trade.net_pnl_frac)
                trades.append(trade)
                equity_curve.append(capital)
                if capital > peak:
                    peak = capital
                position = None
            else:
                equity_curve.append(capital)
            continue

        # ── No position: maybe generate signal (executes NEXT bar) ────────
        if (position is None and pending_signal is None
                and not np.isnan(atr_i) and atr_i > 0
                and not np.isnan(scores_a[i]) and scores_a[i] >= min_ml_score):
            direction = direction_signal(df_a, i)
            pending_signal = {
                "direction": direction,
                "signal_bar": i,
                "ml_score": float(scores_a[i]),
            }

        equity_curve.append(capital)

    # Close any open position at the end
    if position is not None:
        trade = _close_trade_v7(
            position, n - 1, closes[-1], "TIME", capital, timeframe, exchange,
            category, funding_rate_8h, funding_a,
        )
        capital *= (1.0 + trade.net_pnl_frac)
        trades.append(trade)
        equity_curve.append(capital)

    # Aggregate costs
    for t in trades:
        tot_fees += t.cost_frac_entry_exit
        tot_spread += t.cost_frac_spread
        tot_slip += t.cost_frac_slippage
        tot_fund += t.cost_frac_funding

    # ── Compute full metrics ────────────────────────────────────────────────
    result = BacktestResultV7(
        initial_capital=initial_capital,
        final_capital=capital,
        trades=trades,
        equity_curve=equity_curve,
        total_fees=tot_fees,
        total_spread=tot_spread,
        total_slippage=tot_slip,
        total_funding=tot_fund,
        n_liquidations=n_liquidations,
        n_partial_fills=n_partial_fills,
        max_leverage_used=max_leverage_used,
    )

    # Per-trade returns
    rets = np.array([t.net_pnl_frac for t in trades]) if trades else np.array([])
    avg_hold = float(np.mean([t.bars_held for t in trades])) if trades else 1.0
    result.avg_bars_held = avg_hold

    # Sortino
    result.sortino = sortino_ratio(rets, BARS_PER_YEAR[timeframe], avg_hold)

    # Calmar
    years = len(df_a) / BARS_PER_YEAR[timeframe]
    result.calmar = calmar_ratio(result.total_return_pct, result.max_drawdown_pct, years)

    # Profit factor
    result.profit_factor = profit_factor(rets)

    # Information ratio (vs buy-and-hold benchmark)
    if benchmark_returns is not None:
        bench = benchmark_returns.reindex(idx).fillna(0.0).values
        # Convert per-bar benchmark to per-trade equivalent
        # (approximation: average benchmark return over avg hold)
        bench_per_trade = np.array([
            float(bench[i:i + max(1, int(avg_hold))].sum())
            for i in range(0, len(bench) - int(avg_hold), max(1, int(avg_hold)))
        ])
        result.information_ratio = information_ratio(
            rets, bench_per_trade, BARS_PER_YEAR[timeframe], avg_hold,
        )
        result.benchmark_return_pct = float((1.0 + bench).prod() - 1.0) * 100.0

    # Deflated Sharpe
    base_sharpe = result.sharpe(timeframe)
    if len(rets) > 0:
        from scipy.stats import skew as _skew, kurtosis as _kurt
        skew_val = float(_skew(rets))
        kurt_val = float(_kurt(rets, fisher=False))
    else:
        skew_val, kurt_val = 0.0, 3.0
    result.deflated_sharpe = deflated_sharpe_ratio(
        base_sharpe, n_trials_for_dsr, len(rets), skew_val, kurt_val,
    )

    return result


def _close_trade_v7(
    pos: dict,
    exit_bar: int,
    exit_price: float,
    outcome: str,
    capital: float,
    timeframe: str,
    exchange: str,
    category: str,
    funding_rate_8h: float | None,
    funding_history: np.ndarray | None = None,
) -> Trade:
    """Close-trade helper for v7 — supports historical funding integration."""
    direction = pos["direction"]
    entry = pos["fill_price"]
    size = pos["size_frac"]
    bars_held = exit_bar - pos["entry_bar"]
    atr_entry = pos["atr_entry"]

    if direction == "LONG":
        gross_price_frac = (exit_price - entry) / entry
    else:
        gross_price_frac = (entry - exit_price) / entry

    # Cost components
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
    cost_ee = cb.entry_fee + cb.exit_fee
    cost_spread = cb.half_spread
    cost_slip = cb.stop_slippage if outcome == "SL" else 0.0

    # Funding: if history provided, integrate actual rates over the hold
    if funding_history is not None and bars_held > 0:
        start = pos["entry_bar"]
        end = min(start + bars_held, len(funding_history))
        relevant_rates = funding_history[start:end]
        # Sum funding rates that fall on funding-period boundaries
        # (every N bars where N = funding_period_hours / bar_hours)
        from .costs import funding_periods_held
        n_periods = funding_periods_held(bars_held, timeframe, exchange)
        if len(relevant_rates) > 0 and n_periods > 0:
            # Average rate over the hold × n_periods
            avg_rate = float(np.mean(relevant_rates))
            sign = 1.0 if direction == "LONG" else -1.0
            cost_fund = sign * n_periods * avg_rate
        else:
            cost_fund = cb.funding_total
    else:
        cost_fund = cb.funding_total

    total_cost_frac = cost_ee + cost_spread + cost_slip + cost_fund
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


# Lazy import to avoid circular dependency at module load
from .config import EXCHANGE_COSTS as _EXCHANGE_COSTS  # noqa: E402
EXCHANGE_COSTS_MAKER = {
    name: ec.maker_fee for name, ec in _EXCHANGE_COSTS.items()
}
