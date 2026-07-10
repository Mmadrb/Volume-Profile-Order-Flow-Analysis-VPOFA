"""
V8 Domain Services — stateless business logic that doesn't belong to a
single entity.

Domain services operate on multiple entities or value objects. They have
NO state of their own and NO side effects (no I/O, no logging, no
notifications). They're pure functions over domain objects.

Examples:
  - PricingService: compute mid/spread/vwap from a list of fills
  - PnlCalculator: compute realized vs unrealized P&L for a portfolio
  - RiskCalculator: compute VaR/ES/exposure from positions + returns
  - PortfolioRebalancer: compute target weights from current + desired
  - ModelPromotionPolicy: decide if a challenger should replace champion
  - DriftPolicy: decide if drift warrants retraining
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .entities import Order, Fill, Position, Portfolio, ModelArtifact, Signal
from .value_objects import (
    Symbol, Side, Price, Quantity, Money, Percentage, Timeframe,
    AssetClass, ModelVersion, Confidence,
)


# ─────────────────────────────────────────────────────────────────────────────
# PRICING SERVICE
# ─────────────────────────────────────────────────────────────────────────────

class PricingService:
    """Pure pricing calculations from fills / order book snapshots."""

    @staticmethod
    def vwap(fills: Sequence[Fill]) -> Optional[Price]:
        """Volume-Weighted Average Price of a list of fills."""
        if not fills:
            return None
        total_notional = sum(f.quantity.value * f.price.value for f in fills if f.quantity and f.price)
        total_qty = sum(f.quantity.value for f in fills if f.quantity)
        if total_qty <= 0:
            return None
        currency = next((f.price.currency for f in fills if f.price), "USDT")
        return Price(total_notional / total_qty, currency)

    @staticmethod
    def twap(fills: Sequence[Fill]) -> Optional[Price]:
        """Time-Weighted Average Price (simple average of fill prices)."""
        if not fills:
            return None
        prices = [f.price.value for f in fills if f.price]
        if not prices:
            return None
        currency = next((f.price.currency for f in fills if f.price), "USDT")
        return Price(sum(prices) / len(prices), currency)

    @staticmethod
    def mid(bid: Price, ask: Price) -> Price:
        """Mid price from bid/ask."""
        if bid.currency != ask.currency:
            raise ValueError("Bid/ask must be in same currency")
        return Price((bid.value + ask.value) / 2, bid.currency)

    @staticmethod
    def spread(bid: Price, ask: Price) -> Price:
        """Bid-ask spread."""
        if bid.currency != ask.currency:
            raise ValueError("Bid/ask must be in same currency")
        return Price(ask.value - bid.value, ask.currency)

    @staticmethod
    def spread_bps(bid: Price, ask: Price) -> float:
        """Spread in basis points."""
        mid = PricingService.mid(bid, ask)
        if mid.value == 0:
            return 0.0
        return (ask.value - bid.value) / mid.value * 10_000

    @staticmethod
    def slippage(expected: Price, actual: Price) -> float:
        """Slippage in basis points between expected and actual fill price."""
        if expected.value == 0:
            return 0.0
        return (actual.value - expected.value) / expected.value * 10_000


# ─────────────────────────────────────────────────────────────────────────────
# PNL CALCULATOR
# ─────────────────────────────────────────────────────────────────────────────

class PnlCalculator:
    """P&L calculations for positions and portfolios."""

    @staticmethod
    def realized_pnl(position: Position) -> Money:
        """Realized P&L of a position."""
        return position.realized_pnl

    @staticmethod
    def unrealized_pnl(position: Position, current_price: Price) -> Money:
        """Unrealized P&L given a current market price."""
        if position.is_flat or not position.avg_entry_price:
            return Money(0.0, current_price.currency)
        if position.is_long:
            pnl = (current_price.value - position.avg_entry_price.value) * position.quantity.value
        else:
            pnl = (position.avg_entry_price.value - current_price.value) * abs(position.quantity.value)
        return Money(pnl, current_price.currency)

    @staticmethod
    def total_pnl(portfolio: Portfolio, current_prices: dict[str, Price]) -> Money:
        """Total P&L of a portfolio given current prices."""
        if not portfolio.positions:
            return Money(0.0)
        currency = next(iter(current_prices.values())).currency if current_prices else "USDT"
        total = Money(0.0, currency)
        for key, pos in portfolio.positions.items():
            total = total + pos.realized_pnl
            if key in current_prices:
                total = total + PnlCalculator.unrealized_pnl(pos, current_prices[key])
        return total

    @staticmethod
    def pnl_pct(position: Position, current_price: Price) -> Percentage:
        """P&L as a percentage of initial margin (notional at entry)."""
        if position.is_flat or not position.avg_entry_price:
            return Percentage(0.0)
        initial_notional = abs(position.quantity.value) * position.avg_entry_price.value
        if initial_notional == 0:
            return Percentage(0.0)
        if position.is_long:
            pnl = (current_price.value - position.avg_entry_price.value) * position.quantity.value
        else:
            pnl = (position.avg_entry_price.value - current_price.value) * abs(position.quantity.value)
        return Percentage(max(0.0, min(1.0, pnl / initial_notional)))

    @staticmethod
    def roi(portfolio: Portfolio, initial_capital: Money) -> Percentage:
        """Return on investment given initial capital."""
        if initial_capital.amount == 0:
            return Percentage(0.0)
        total_pnl = portfolio.total_pnl
        if total_pnl.currency != initial_capital.currency:
            raise ValueError("Currency mismatch")
        roi = total_pnl.amount / initial_capital.amount
        return Percentage(max(0.0, min(1.0, roi)))


# ─────────────────────────────────────────────────────────────────────────────
# RISK CALCULATOR (domain-level; full Risk Engine lives in vpofa6_v8.risk)
# ─────────────────────────────────────────────────────────────────────────────

class RiskCalculator:
    """Domain-level risk calculations (the heavy VaR/MC live in vpofa6_v8.risk)."""

    @staticmethod
    def gross_exposure(portfolio: Portfolio) -> Money:
        """Sum of |position notional| across all positions."""
        return portfolio.gross_exposure

    @staticmethod
    def net_exposure(portfolio: Portfolio) -> Money:
        """Sum of signed position notional."""
        return portfolio.net_exposure

    @staticmethod
    def net_bias(portfolio: Portfolio) -> Percentage:
        """|net| / gross — 0 = perfectly hedged, 1 = fully directional."""
        gross = portfolio.gross_exposure.amount
        net = abs(portfolio.net_exposure.amount)
        if gross == 0:
            return Percentage(0.0)
        return Percentage(min(1.0, net / gross))

    @staticmethod
    def concentration(portfolio: Portfolio) -> dict[str, Percentage]:
        """Per-symbol fraction of gross exposure."""
        gross = portfolio.gross_exposure.amount
        if gross == 0:
            return {}
        return {
            symbol: Percentage(min(1.0, pos.notional.amount / gross))
            for symbol, pos in portfolio.positions.items()
            if not pos.is_flat
        }

    @staticmethod
    def drawdown(equity_series: pd.Series) -> tuple[float, datetime, datetime]:
        """Max drawdown of an equity curve. Returns (max_dd_pct, peak_ts, trough_ts)."""
        if equity_series.empty:
            return (0.0, datetime.now(timezone.utc), datetime.now(timezone.utc))
        running_max = equity_series.cummax()
        drawdown = (equity_series - running_max) / running_max.replace(0, np.nan)
        max_dd = float(drawdown.min())
        trough_idx = drawdown.idxmin()
        peak_idx = equity_series[:trough_idx].idxmax()
        return (max_dd, peak_idx, trough_idx)


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO REBALANCER (domain-level; full optimizers live in vpofa6_v8.risk.portfolio)
# ─────────────────────────────────────────────────────────────────────────────

class PortfolioRebalancer:
    """Compute rebalancing trades from current + target weights."""

    @staticmethod
    def compute_target_positions(
        target_weights: dict[str, Percentage],
        total_capital: Money,
        current_prices: dict[str, Price],
    ) -> dict[str, Quantity]:
        """Convert target weights + capital + prices → target quantities."""
        target_positions: dict[str, Quantity] = {}
        for symbol, weight in target_weights.items():
            if symbol not in current_prices:
                continue
            target_value = total_capital.amount * weight.value
            qty = target_value / current_prices[symbol].value
            target_positions[symbol] = Quantity(qty, "contracts")
        return target_positions

    @staticmethod
    def compute_rebalance_trades(
        current_positions: dict[str, Position],
        target_positions: dict[str, Quantity],
    ) -> list[tuple[Symbol, Side, Quantity]]:
        """Compute the trades needed to move from current to target."""
        trades: list[tuple[Symbol, Side, Quantity]] = []
        all_symbols = set(current_positions.keys()) | set(target_positions.keys())
        for symbol_str in all_symbols:
            current_qty = current_positions.get(symbol_str, Position()).quantity.value
            target_qty = target_positions.get(symbol_str, Quantity(0.0)).value
            diff = target_qty - current_qty
            if abs(diff) < 1e-10:
                continue
            # We need a Symbol object — synthesize from the string for now
            # In real use, the caller should pass Symbol objects.
            sym = Symbol(symbol_str, AssetClass.CRYPTO_PERP)  # default
            side = Side.BUY if diff > 0 else Side.SELL
            trades.append((sym, side, Quantity(abs(diff), "contracts")))
        return trades


# ─────────────────────────────────────────────────────────────────────────────
# MODEL PROMOTION POLICY
# ─────────────────────────────────────────────────────────────────────────────

class ModelPromotionPolicy:
    """Decide whether a challenger should replace the champion.

    Pure business rules — no I/O. The actual promotion (mutating the
    ModelArtifact) is done by the application layer.
    """

    @staticmethod
    def should_promote(
        challenger: ModelArtifact,
        champion: ModelArtifact,
        min_ic_margin: float = 0.005,
        min_sharpe_margin: float = 0.2,
        max_drawdown: float = 0.15,
        require_bias_audit: bool = True,
    ) -> tuple[bool, str]:
        """Return (should_promote, reason)."""
        if require_bias_audit and not challenger.bias_audit_passed:
            return (False, "Challenger has not passed bias audit")
        challenger_ic = challenger.training_metrics.get("avg_ic", 0.0)
        champion_ic = champion.training_metrics.get("avg_ic", 0.0)
        if challenger_ic < champion_ic + min_ic_margin:
            return (False, f"IC margin insufficient: {challenger_ic:.4f} vs {champion_ic:.4f} + {min_ic_margin}")
        challenger_sharpe = challenger.training_metrics.get("oos_sharpe", 0.0)
        champion_sharpe = champion.training_metrics.get("oos_sharpe", 0.0)
        if challenger_sharpe < champion_sharpe + min_sharpe_margin:
            return (False, f"Sharpe margin insufficient: {challenger_sharpe:.4f} vs {champion_sharpe:.4f} + {min_sharpe_margin}")
        challenger_dd = challenger.training_metrics.get("max_drawdown", 1.0)
        if challenger_dd > max_drawdown:
            return (False, f"Max drawdown too high: {challenger_dd:.4f} > {max_drawdown}")
        return (True, f"Challenger beats champion by IC margin +{challenger_ic - champion_ic:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# DRIFT POLICY
# ─────────────────────────────────────────────────────────────────────────────

class DriftPolicy:
    """Decide whether detected drift warrants retraining.

    The actual drift detection (PSI, KS, ADWIN, etc.) lives in vpofa6_v8.drift.
    This service applies the business policy on top of those scores.
    """

    @staticmethod
    def should_retrain(
        data_drift_score: float,
        data_drift_threshold: float,
        concept_drift_detected: bool,
        performance_drift_score: float,
        performance_drift_threshold: float,
        model_age_hours: float,
        max_model_age_hours: float,
        min_retrain_interval_hours: float,
        last_retrain_hours_ago: float,
    ) -> tuple[bool, str]:
        """Return (should_retrain, reason). Multiple triggers OR'd together."""
        if last_retrain_hours_ago < min_retrain_interval_hours:
            return (False, f"Retrained too recently ({last_retrain_hours_ago:.1f}h < {min_retrain_interval_hours}h)")
        triggers = []
        if data_drift_score > data_drift_threshold:
            triggers.append(f"data drift {data_drift_score:.3f} > {data_drift_threshold}")
        if concept_drift_detected:
            triggers.append("concept drift detected")
        if performance_drift_score > performance_drift_threshold:
            triggers.append(f"performance drift {performance_drift_score:.3f} > {performance_drift_threshold}")
        if model_age_hours > max_model_age_hours:
            triggers.append(f"model age {model_age_hours:.1f}h > {max_model_age_hours}h")
        if triggers:
            return (True, " | ".join(triggers))
        return (False, "No drift triggers")
