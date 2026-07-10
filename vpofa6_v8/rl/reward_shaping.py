"""
Reward shaping for RL trading agents.

All methods return a `pd.Series` of per-step rewards (same length as input).
The agent picks one at config time (`RLConfig.reward_shaping`).

References:
  - Moody & Saffell (2001): "Learning to Trade via Direct Reinforcement"
    — introduced the differential Sharpe ratio.
  - Polyak (1964), Moody et al. (1998) — exponential moving averages for
    online incremental reward statistics.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RewardShaper:
    """
    Stateless reward transformations.

    All methods are pure functions on `pd.Series` of returns (and optional
    trade sizes). The agent keeps no internal state — episodic statistics
    are recomputed from the entire returns history on every call. For
    long episodes, prefer passing a rolling window externally.
    """

    # ── Moody's differential Sharpe ────────────────────────────────────────
    @staticmethod
    def differential_sharpe(returns: pd.Series, eta: float = 0.5) -> pd.Series:
        """
        Moody's differential Sharpe ratio (online, smoothed).

        Let A_n, B_n be EWMAs of return and squared return:
            A_n = (1 - eta) * A_{n-1} + eta * R_n
            B_n = (1 - eta) * B_{n-1} + eta * R_n^2

        Then D_n = (B_{n-1} * dA_n - 0.5 * A_{n-1} * dB_n) / (B_{n-1} - A_{n-1}^2)^{3/2}

        where dA_n = eta * (R_n - A_{n-1}), dB_n = eta * (R_n^2 - B_{n-1}).

        Returns a Series of D_n aligned to `returns`.
        """
        r = returns.astype(float).fillna(0.0).values
        n = len(r)
        if n == 0:
            return pd.Series([], dtype=float)
        A = 0.0
        B = 0.0
        out = np.zeros(n, dtype=float)
        for i in range(n):
            dA = eta * (r[i] - A)
            dB = eta * (r[i] * r[i] - B)
            denom = (B - A * A) ** 1.5
            if abs(denom) < 1e-12:
                out[i] = 0.0
            else:
                out[i] = (B * dA - 0.5 * A * dB) / denom
            A += dA
            B += dB
        # Clip to avoid explosion on the first few steps
        return pd.Series(np.clip(out, -10.0, 10.0), index=returns.index)

    # ── plain P&L ──────────────────────────────────────────────────────────
    @staticmethod
    def pnl(returns: pd.Series) -> pd.Series:
        """Per-step P&L — identity."""
        return returns.astype(float).fillna(0.0)

    # ── Sortino ────────────────────────────────────────────────────────────
    @staticmethod
    def sortino(returns: pd.Series, target: float = 0.0) -> pd.Series:
        """
        Online differential Sortino ratio. Same as differential_sharpe but
        uses downside deviation (only returns < target) in the denominator.
        """
        r = returns.astype(float).fillna(0.0).values
        n = len(r)
        if n == 0:
            return pd.Series([], dtype=float)
        eta = 0.5
        A = 0.0  # EMA of return
        D = 0.0  # EMA of downside squared deviation
        out = np.zeros(n, dtype=float)
        for i in range(n):
            dA = eta * (r[i] - A)
            downside = max(0.0, target - r[i]) ** 2
            dD = eta * (downside - D)
            denom = (D ** 1.5) if D > 1e-12 else 1e-6
            out[i] = dA / denom * math.sqrt(252) if denom > 1e-6 else 0.0
            A += dA
            D += dD
        return pd.Series(np.clip(out, -10.0, 10.0), index=returns.index)

    # ── risk-adjusted P&L with VaR penalty ─────────────────────────────────
    @staticmethod
    def risk_adjusted_pnl(returns: pd.Series, var_threshold: float = 0.02) -> pd.Series:
        """
        P&L penalized when the rolling 95% VaR exceeds `var_threshold`.

        Penalty = -1 * (VaR - threshold) when VaR > threshold, else 0.
        """
        r = returns.astype(float).fillna(0.0)
        if len(r) < 20:
            return r
        rolling_var = r.rolling(window=20, min_periods=1).quantile(0.05).abs()
        penalty = -(rolling_var - var_threshold).clip(lower=0.0) * 10.0
        return r + penalty.fillna(0.0)

    # ── transaction-cost-aware reward ──────────────────────────────────────
    @staticmethod
    def transaction_cost_aware(returns: pd.Series, trades: Sequence[float],
                                cost_per_trade: float = 0.0005) -> pd.Series:
        """
        Subtract realized transaction costs from each step's return.

        `trades` is a sequence of |Δposition| values aligned to `returns`.
        """
        r = returns.astype(float).fillna(0.0).copy()
        if len(trades) != len(r):
            # broadcast: assume same trade size every step
            trades_arr = np.full(len(r), float(np.mean(trades)) if trades else 0.0)
        else:
            trades_arr = np.asarray(trades, dtype=float)
        cost = trades_arr * cost_per_trade
        return r - pd.Series(cost, index=r.index)

    # ── dispatcher ─────────────────────────────────────────────────────────
    def shape(self, returns: pd.Series, method: str = "differential_sharpe",
              **kwargs: Any) -> pd.Series:
        """Dispatch to the configured reward-shaping method."""
        method = method.lower()
        if method == "differential_sharpe":
            return self.differential_sharpe(returns, eta=kwargs.get("eta", 0.5))
        if method == "pnl":
            return self.pnl(returns)
        if method == "sortino":
            return self.sortino(returns, target=kwargs.get("target", 0.0))
        if method == "risk_adjusted_pnl":
            return self.risk_adjusted_pnl(returns, var_threshold=kwargs.get("var_threshold", 0.02))
        if method == "transaction_cost_aware":
            return self.transaction_cost_aware(
                returns,
                trades=kwargs.get("trades", []),
                cost_per_trade=kwargs.get("cost_per_trade", 0.0005),
            )
        logger.warning("unknown reward method %r — falling back to pnl", method)
        return self.pnl(returns)


__all__ = ["RewardShaper"]
