"""
Position Sizing — Kelly, vol targeting, risk parity, optimal-f, and more.

The position sizer decides *how big* each trade should be. V8 supports
eight sizing methodologies, each grounded in a specific quantitative
finance result:

  1. ``kelly``               — closed-form Kelly criterion with a
                               fractional safety multiplier.
  2. ``kelly_from_returns``  — Kelly estimated from a realized returns
                               distribution (mean / variance form).
  3. ``volatility_target``   — vol-targeted sizing: w = σ_target / σ.
  4. ``risk_parity``         — equal-risk-contribution weights.
  5. ``fixed_fractional``    — risk-per-trade × stop-distance.
  6. ``optimal_f``           — Ralph Vince's optimal-f via grid search.
  7. ``dynamic_size``        — signal- and regime-aware scaling.
  8. ``martingale_adjustment``— anti-martingale loss-stepdown.

All methods return a position size as a fraction of equity (0 … 1 for
long-only; can exceed 1 if leverage is permitted by the caller).

References
----------
* Kelly, J.L. (1956). "A New Interpretation of Information Rate,"
  *Bell System Technical Journal*, 35(4), 917–926.
* Vince, R. (1990). *Portfolio Management Formulas*, Wiley.
* Maillard, Roncalli & Teïletche (2010). "The Properties of Equally
  Weighted Risk Contribution Portfolios," *Journal of Portfolio
  Management*, 36(4), 60–70.
* Thorp, E.O. (1969). "Optimal Gambling Systems for Favorable Games,"
  *Review of the International Statistical Institute*, 37(3).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class PositionSizer:
    """Multi-method position sizing for institutional trade sizing.

    Parameters
    ----------
    kelly_fraction : float, default 0.25
        Default fractional-Kelly multiplier (quarter-Kelly is the
        industry standard; see MacLean, Thorp & Ziemba 2010).
    max_position_size_pct : float, default 0.30
        Hard cap on any single position as a fraction of equity.
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_size_pct: float = 0.30,
        min_position_size_pct: float = 0.001,
        annualization_factor: int = 252,
    ) -> None:
        if not (0.0 < kelly_fraction <= 1.0):
            raise ValueError(f"kelly_fraction must be in (0, 1], got {kelly_fraction}")
        self.kelly_fraction = float(kelly_fraction)
        self.max_position_size_pct = float(max_position_size_pct)
        self.min_position_size_pct = float(min_position_size_pct)
        self.annualization_factor = int(annualization_factor)

    # ───────────────────────────────────────────────────────────────────
    # 1. Kelly criterion (closed form, binary outcome)
    # ───────────────────────────────────────────────────────────────────
    def kelly(
        self,
        win_prob: float,
        win_loss_ratio: float,
        fraction: float | None = None,
    ) -> float:
        """Full-Kelly then fractional Kelly sizing.

        Closed-form Kelly for a binary bet:

            f* = p - (1 - p) / b

        where ``p`` is the win probability and ``b = win/loss`` is the
        payoff ratio. The returned size is ``fraction × f*`` (default
        ``fraction = kelly_fraction``, i.e. quarter-Kelly).

        Returns a position size as a fraction of equity in [0, 1].

        References
        ----------
        * Kelly (1956).
        * Thorp (1969).
        * MacLean, Thorp & Ziemba (2010), *The Kelly Capital Growth
          Investment Criterion*.
        """
        if not (0.0 < win_prob < 1.0):
            raise ValueError(f"win_prob must be in (0, 1), got {win_prob}")
        if win_loss_ratio <= 0:
            raise ValueError(f"win_loss_ratio must be > 0, got {win_loss_ratio}")
        frac = self.kelly_fraction if fraction is None else float(fraction)
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"fraction must be in (0, 1], got {frac}")
        f_star = win_prob - (1.0 - win_prob) / win_loss_ratio
        # Negative Kelly ⇒ no bet.
        f_fractional = max(0.0, frac * f_star)
        return self._clip(f_fractional)

    # ───────────────────────────────────────────────────────────────────
    # 2. Kelly from realized returns distribution
    # ───────────────────────────────────────────────────────────────────
    def kelly_from_returns(
        self,
        returns: pd.Series | Sequence[float],
        fraction: float | None = None,
        annualize: bool = False,
    ) -> float:
        """Kelly estimated from a realized returns sample.

        For continuously-compounded returns, the Kelly-optimal fraction
        of equity to risk per period is

            f* = μ / σ²

        (the maximum-likelihood estimate under a Normal return
        assumption). The returned size is ``fraction × f*``.

        Parameters
        ----------
        returns : Series or 1-D array
            Periodic returns (e.g. daily).
        fraction : float, optional
            Override the instance default.
        annualize : bool, default False
            If True, scale μ to annual and σ² to annual → annual Kelly
            fraction.

        References
        ----------
        * Thorp (1969), §3.
        """
        arr = self._as_1d(returns)
        if arr.size < 2:
            return 0.0
        mu = float(np.mean(arr))
        var = float(np.var(arr, ddof=1))
        if var <= 0:
            return 0.0
        if annualize:
            af = float(self.annualization_factor)
            mu = mu * af
            var = var * af
        f_star = mu / var
        frac = self.kelly_fraction if fraction is None else float(fraction)
        return self._clip(max(0.0, frac * f_star))

    # ───────────────────────────────────────────────────────────────────
    # 3. Volatility targeting
    # ───────────────────────────────────────────────────────────────────
    def volatility_target(
        self,
        returns: pd.Series | Sequence[float],
        target_vol: float,
        leverage_cap: float = 2.0,
        annualize: bool = True,
    ) -> float:
        """Volatility-targeted sizing.

        Scale the position so the resulting portfolio has the desired
        annualized volatility:

            w = (σ_target / σ_strategy)

        where ``σ_strategy`` is the realized strategy vol (annualized
        if ``annualize=True``). The position is clipped to
        ``[0, leverage_cap]``.

        References
        ----------
        * Moreira & Muir (2017). "Volatility-Managed Portfolios,"
          *Journal of Finance*, 72(4), 1611–1644.
        """
        arr = self._as_1d(returns)
        if arr.size < 2:
            return 0.0
        sigma = float(np.std(arr, ddof=1))
        if sigma <= 0:
            return 0.0
        if annualize:
            sigma = sigma * np.sqrt(self.annualization_factor)
            target = target_vol
        else:
            target = target_vol
        if target <= 0:
            return 0.0
        w = target / sigma
        return float(max(0.0, min(w, leverage_cap)))

    # ───────────────────────────────────────────────────────────────────
    # 4. Risk parity (equal risk contribution)
    # ───────────────────────────────────────────────────────────────────
    def risk_parity(
        self,
        cov_matrix: np.ndarray | pd.DataFrame,
        max_iter: int = 500,
        tol: float = 1e-8,
    ) -> np.ndarray:
        """Equal-risk-contribution (risk parity) weights.

        Finds weights ``w`` such that each asset contributes the same
        amount to total portfolio variance:

            w_i · (Σ w)_i = w_j · (Σ w)_j   ∀ i, j

        We solve via the convex formulation of Maillard, Roncalli &
        Teïletche (2010):

            minimize  ½ w' Σ w − b' log(w)
            s.t.      w > 0

        (with ``b = 1/N · 1`` for equal-risk). After convergence the
        weights are normalized to sum to 1.

        Returns
        -------
        ndarray
            Risk-parity weights summing to 1.
        """
        if isinstance(cov_matrix, pd.DataFrame):
            sigma = cov_matrix.to_numpy(dtype=float)
        else:
            sigma = np.asarray(cov_matrix, dtype=float)
        n = sigma.shape[0]
        if n == 1:
            return np.array([1.0])
        sigma = 0.5 * (sigma + sigma.T) + 1e-10 * np.eye(n)
        b = np.ones(n) / n

        def obj(w: np.ndarray) -> float:
            var = w @ sigma @ w
            if var <= 0:
                return 1e10
            return 0.5 * var - b @ np.log(w)

        def grad(w: np.ndarray) -> np.ndarray:
            return sigma @ w - b / w

        w0 = np.ones(n) / n
        bounds = [(1e-8, None)] * n
        res = minimize(
            obj, w0, jac=grad, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": max_iter, "ftol": tol},
        )
        w = res.x
        return w / w.sum()

    # ───────────────────────────────────────────────────────────────────
    # 5. Fixed fractional
    # ───────────────────────────────────────────────────────────────────
    def fixed_fractional(
        self,
        equity: float,
        risk_per_trade: float,
        stop_distance: float,
    ) -> float:
        """Classic fixed-fractional position sizing.

        Risk a fixed fraction of equity per trade:

            size_$ = equity · risk_per_trade
            units  = size_$ / stop_distance

        Returns the position size as a fraction of equity
        (``units · stop_distance / equity``).

        References
        ----------
        * Williams, L. (1973). *How I Made One Million Dollars…
          Trading Commodities*.
        """
        if equity <= 0:
            raise ValueError(f"equity must be > 0, got {equity}")
        if not (0.0 < risk_per_trade < 1.0):
            raise ValueError(f"risk_per_trade must be in (0, 1), got {risk_per_trade}")
        if stop_distance <= 0:
            raise ValueError(f"stop_distance must be > 0, got {stop_distance}")
        # Risk-dollar per trade.
        risk_dollars = equity * risk_per_trade
        # Notional exposure = risk_dollars / stop_distance_pct.
        # Position size as fraction of equity:
        size_frac = risk_dollars / (equity * stop_distance)
        return self._clip(size_frac)

    # ───────────────────────────────────────────────────────────────────
    # 6. Optimal-f (Ralph Vince)
    # ───────────────────────────────────────────────────────────────────
    def optimal_f(
        self,
        returns: pd.Series | Sequence[float],
        n_grid: int = 100,
    ) -> float:
        """Ralph Vince's optimal-f via grid search.

        Finds the fraction ``f ∈ [0, 1)`` that maximizes the terminal
        wealth of a constant-fraction betting system applied to the
        historical return sequence. Terminal wealth (TWR) is

            TWR(f) = ∏_t (1 + f · r_t / |max_loss|)

        where ``r_t`` is the period return and ``max_loss`` is the
        worst single-period loss (a normalization due to Vince).

        Returns the optimal f as a fraction in [0, 1).

        References
        ----------
        * Vince, R. (1990). *Portfolio Management Formulas*, Wiley.
        * Vince, R. (2009). *The Handbook of Portfolio Mathematics*,
          Wiley.
        """
        arr = self._as_1d(returns)
        if arr.size < 2:
            return 0.0
        max_loss = float(-arr.min())
        if max_loss <= 0:
            # No losing trades — return a sane maximum.
            return 0.5
        # Normalize returns to "betting units" by dividing by max_loss.
        bets = arr / max_loss
        f_grid = np.linspace(0.001, 0.999, n_grid)
        best_f, best_twr = 0.0, -np.inf
        for f in f_grid:
            growth = np.prod(1.0 + f * bets)
            if growth > best_twr:
                best_twr = growth
                best_f = float(f)
        return self._clip(best_f)

    # ───────────────────────────────────────────────────────────────────
    # 7. Dynamic sizing (signal + regime)
    # ───────────────────────────────────────────────────────────────────
    def dynamic_size(
        self,
        signal_strength: float,
        base_size: float,
        regime: str = "neutral",
    ) -> float:
        """Scale a base size by signal strength and market regime.

        ``signal_strength`` is the |z-score| of the alpha signal
        (typically 0–3). The size is scaled linearly with signal
        strength and clipped by a regime multiplier:

            size = base_size · clip(signal_strength, 0, 3) / 1.5 · regime_mult

        Regime multipliers:
            ``trending``    → 1.20  (lean in)
            ``neutral``     → 1.00
            ``choppy``      → 0.60  (size down)
            ``high_vol``    → 0.40  (defensive)
            ``crisis``      → 0.20  (near-flat)
        """
        regime_mult = {
            "trending": 1.20,
            "neutral": 1.00,
            "choppy": 0.60,
            "high_vol": 0.40,
            "crisis": 0.20,
        }.get(regime.lower(), 1.0)
        if signal_strength < 0:
            signal_strength = 0.0
        signal_scale = float(np.clip(signal_strength, 0.0, 3.0)) / 1.5
        size = base_size * signal_scale * regime_mult
        return self._clip(size)

    # ───────────────────────────────────────────────────────────────────
    # 8. Anti-martingale adjustment
    # ───────────────────────────────────────────────────────────────────
    def martingale_adjustment(
        self,
        returns: pd.Series | Sequence[float],
        base_size: float,
        lookback: int = 10,
        decay: float = 0.5,
    ) -> float:
        """Anti-martingale (reduce size after a run of losses).

        After a losing streak, position size is reduced by an
        exponential decay factor based on the cumulative loss over
        the trailing ``lookback`` periods:

            size = base_size · exp(-decay · |cum_loss|)

        Losses are clipped to a maximum 50% drawdown before scaling
        (so size never drops below ``base_size · exp(-0.5·decay)``).

        This is the *anti-martingale* rule — the inverse of the
        classic (and dangerous) martingale doubling-down strategy.

        References
        ----------
        * Tharp, V.K. (2007). *Trade Your Way to Financial Freedom*,
          2nd ed., McGraw-Hill (position sizing rules).
        """
        arr = self._as_1d(returns)
        if arr.size == 0:
            return self._clip(base_size)
        tail = arr[-lookback:] if arr.size >= lookback else arr
        cum_loss = float(tail.sum())
        # Only adjust if cumulative loss is negative.
        if cum_loss >= 0:
            return self._clip(base_size)
        # Clip magnitude at 50% to avoid flooring the size to ~0.
        magnitude = min(abs(cum_loss), 0.50)
        size = base_size * float(np.exp(-decay * magnitude))
        return self._clip(size)

    # ───────────────────────────────────────────────────────────────────
    # Helpers
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _as_1d(returns: pd.Series | Sequence[float]) -> np.ndarray:
        if isinstance(returns, pd.Series):
            arr = returns.to_numpy(dtype=float)
        else:
            arr = np.asarray(returns, dtype=float)
        return arr[np.isfinite(arr)]

    def _clip(self, size: float) -> float:
        """Clip a fraction-of-equity size to [min, max] position pct."""
        if not np.isfinite(size):
            return 0.0
        if size < 0:
            return 0.0
        return float(min(size, self.max_position_size_pct))
