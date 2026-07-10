"""
Markowitz Mean-Variance Optimization.

Classical portfolio optimization in the spirit of Markowitz (1952).
Two objective modes are supported:

  * Minimum variance subject to a target expected return.
  * Maximum Sharpe ratio (tangency portfolio) when ``target_return=None``.

Constraints are handled by SLSQP via :func:`scipy.optimize.minimize`.
The default constraint set is fully-invested long-only with optional
short-selling permitted by passing ``long_only=False``.

References
----------
* Markowitz, H. (1952). "Portfolio Selection," *Journal of Finance*,
  7(1), 77–91.
* Cornuejols & Tütüncü (2007). *Optimization Methods in Finance*,
  Cambridge University Press.
* Bailey & Lopez de Prado (2013). "An Open-Source Implementation of the
  Critical-Line Algorithm for Portfolio Optimization," *SSRN*.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class MarkowitzOptimizer:
    """Mean-variance portfolio optimizer (SLSQP).

    Parameters
    ----------
    long_only : bool, default True
        If True, weights are constrained to ``w_i ≥ 0``. If False,
        short-selling is allowed (default bounds ``[-1, 1]``).
    risk_free_rate : float, default 0.0
        Risk-free rate for the Sharpe-ratio computation.
    annualization_factor : int, default 252
        Used to annualize μ and σ for the Sharpe objective.
    """

    def __init__(
        self,
        long_only: bool = True,
        risk_free_rate: float = 0.0,
        annualization_factor: int = 252,
        max_weight: float = 1.0,
    ) -> None:
        self.long_only = bool(long_only)
        self.risk_free_rate = float(risk_free_rate)
        self.annualization_factor = int(annualization_factor)
        self.max_weight = float(max_weight)

    # ───────────────────────────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────────────────────────
    def optimize(
        self,
        returns: pd.DataFrame,
        target_return: float | None = None,
    ) -> np.ndarray:
        """Optimize weights.

        Parameters
        ----------
        returns : DataFrame
            Asset returns sample (one column per asset).
        target_return : float, optional
            Required expected (periodic) return.

            * If None → max-Sharpe (tangency) portfolio.
            * If a number → min-variance subject to ``w'μ = target_return``.

        Returns
        -------
        ndarray
            Optimal weights summing to 1.
        """
        arr, mu, cov, labels = self._prepare(returns)
        n = arr.shape[1]
        bounds = self._bounds(n)

        if target_return is None:
            # Max Sharpe: minimize negative Sharpe.
            def neg_sharpe(w: np.ndarray) -> float:
                port_ret = w @ mu
                port_vol = np.sqrt(w @ cov @ w)
                if port_vol <= 0:
                    return 1e10
                annual_ret = port_ret * self.annualization_factor
                annual_vol = port_vol * np.sqrt(self.annualization_factor)
                return -(annual_ret - self.risk_free_rate) / annual_vol

            obj = neg_sharpe
            constraints: list[dict] = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            ]
            logger.debug("Markowitz: max-Sharpe optimization.")
        else:
            # Min variance s.t. w'μ = target_return, sum(w) = 1.
            def portfolio_var(w: np.ndarray) -> float:
                return float(w @ cov @ w)

            obj = portfolio_var
            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w: float(w @ mu) - float(target_return)},
            ]
            logger.debug("Markowitz: min-variance s.t. return=%.6f", target_return)

        w0 = np.ones(n) / n
        res = minimize(
            obj, w0, method="SLSQP", bounds=bounds,
            constraints=constraints, options={"maxiter": 500, "ftol": 1e-9},
        )
        if not res.success:
            logger.warning("Markowitz SLSQP did not converge: %s", res.message)
        w = res.x
        # Final clip to remove tiny negatives from numerical drift.
        w = np.clip(w, 0.0 if self.long_only else None, self.max_weight)
        if w.sum() > 0:
            w = w / w.sum()
        logger.debug("Markowitz weights: %s", np.round(w, 4))
        return w

    def efficient_frontier(
        self,
        returns: pd.DataFrame,
        n_points: int = 50,
    ) -> pd.DataFrame:
        """Compute the efficient frontier.

        Sweeps the target return from the minimum-return asset to the
        maximum-return asset, computing the min-variance portfolio at
        each level.

        Returns
        -------
        DataFrame
            Columns: ``return``, ``volatility``, ``sharpe``.
        """
        arr, mu, cov, labels = self._prepare(returns)
        r_min = float(mu.min())
        r_max = float(mu.max())
        targets = np.linspace(r_min, r_max, n_points)
        rows: list[dict[str, float]] = []
        for t in targets:
            try:
                w = self.optimize(returns, target_return=t)
                port_ret = float(w @ mu)
                port_vol = float(np.sqrt(w @ cov @ w))
                if port_vol > 0:
                    ann_ret = port_ret * self.annualization_factor
                    ann_vol = port_vol * np.sqrt(self.annualization_factor)
                    sharpe = (ann_ret - self.risk_free_rate) / ann_vol
                else:
                    sharpe = 0.0
                rows.append({
                    "return": port_ret,
                    "volatility": port_vol,
                    "sharpe": sharpe,
                })
            except Exception as exc:  # noqa: BLE001
                logger.debug("Frontier point at r=%.6f failed: %s", t, exc)
        return pd.DataFrame(rows)

    # ───────────────────────────────────────────────────────────────────
    # Helpers
    # ───────────────────────────────────────────────────────────────────
    def _prepare(self, returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(returns)
        arr = returns.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError(f"Insufficient returns matrix: {arr.shape}")
        mu = arr.mean(axis=0)
        cov = np.cov(arr, rowvar=False)
        cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(cov.shape[0])
        labels = list(returns.columns)
        return arr, mu, cov, labels

    def _bounds(self, n: int) -> list[tuple[float, float]]:
        if self.long_only:
            return [(0.0, self.max_weight)] * n
        return [(-self.max_weight, self.max_weight)] * n
