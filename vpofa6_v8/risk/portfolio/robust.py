"""
Robust Portfolio Optimization — worst-case optimization under box
uncertainty on expected returns.

Classic Markowitz is notoriously sensitive to estimation error in μ.
Robust optimization explicitly models that uncertainty: instead of
optimizing the Markowitz objective at the point estimate ``μ̂``, we
optimize against the **worst-case** μ inside an uncertainty set:

    minimize_w  max_{μ ∈ U}  (portfolio risk − γ · w'μ)

For a *box* uncertainty set ``U = { μ : |μ_i − μ̂_i| ≤ δ_i }`` the
inner max has a closed form (Tütüncü & Koenig 2004):

    worst-case μ_i = μ̂_i − sign(w_i) · δ_i

so the robust objective becomes

    minimize_w  w' Σ w  −  γ · ( w'μ̂ − δ' |w| )

where ``δ' |w|`` is the worst-case loss from estimation error. The
L1-style penalty shrinks weights toward zero on assets whose expected
return is uncertain — the hallmark of robust portfolio construction.

References
----------
* Ben-Tal, A. & Nemirovski, A. (1998). "Robust Convex Optimization,"
  *Mathematics of Operations Research*, 23(4), 769–805.
* Tütüncü, R.H. & Koenig, M. (2004). "Robust Asset Allocation,"
  *Annals of Operations Research*, 132, 157–187.
* Cornuejols & Tütüncü (2007), *Optimization Methods in Finance*,
  ch. 19 (Robust Optimization).
* Goldfarb & Iyengar (2003). "Robust Portfolio Selection Problems,"
  *IEEE Transactions on Automatic Control*, 48(1).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class RobustOptimizer:
    """Worst-case mean-variance optimizer with box uncertainty on μ.

    Parameters
    ----------
    uncertainty_factor : float, default 0.1
        Box half-width ``δ_i`` as a fraction of ``σ_i`` — so
        ``δ_i = uncertainty_factor · σ_i``. Larger values ⇒ more
        robust (and more conservative) portfolios.
    risk_aversion : float, default 1.0
        The γ in the objective ``w' Σ w − γ · (w'μ̂ − δ'|w|)``.
    long_only : bool, default True
    max_weight : float, default 1.0
    """

    def __init__(
        self,
        uncertainty_factor: float = 0.1,
        risk_aversion: float = 1.0,
        long_only: bool = True,
        max_weight: float = 1.0,
    ) -> None:
        if uncertainty_factor < 0:
            raise ValueError(f"uncertainty_factor must be >= 0, got {uncertainty_factor}")
        self.uncertainty_factor = float(uncertainty_factor)
        self.risk_aversion = float(risk_aversion)
        self.long_only = bool(long_only)
        self.max_weight = float(max_weight)

    def optimize(
        self,
        returns: pd.DataFrame,
        uncertainty_factor: float | None = None,
    ) -> np.ndarray:
        """Compute robust optimal weights.

        Parameters
        ----------
        returns : DataFrame
            Asset returns sample.
        uncertainty_factor : float, optional
            Override the instance uncertainty factor.

        Returns
        -------
        ndarray
            Robust optimal weights summing to 1.
        """
        uf = self.uncertainty_factor if uncertainty_factor is None else float(uncertainty_factor)
        arr, mu, cov, _ = self._prepare(returns)
        n = arr.shape[1]
        # Box half-widths: δ_i = uf · σ_i
        sigma = np.sqrt(np.diag(cov))
        delta = uf * sigma

        def neg_robust_objective(w: np.ndarray) -> float:
            risk = float(w @ cov @ w)
            ret = float(w @ mu)
            # Worst-case μ: μ_i - sign(w_i)·δ_i. For long-only (w >= 0),
            # this reduces to μ_i - δ_i.
            worst_ret = float(w @ (mu - np.where(w >= 0, delta, -delta)))
            # Maximize robust objective ⇒ minimize its negative.
            return -(worst_ret - 0.5 * self.risk_aversion * risk)

        if self.long_only:
            bounds = [(0.0, self.max_weight)] * n
        else:
            bounds = [(-self.max_weight, self.max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        w0 = np.ones(n) / n

        res = minimize(
            neg_robust_objective, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-9},
        )
        if not res.success:
            logger.warning("Robust SLSQP did not converge: %s", res.message)
        w = res.x
        if self.long_only:
            w = np.clip(w, 0.0, self.max_weight)
        if w.sum() > 0:
            w = w / w.sum()
        logger.debug("Robust weights (uf=%.3f γ=%.2f): %s",
                     uf, self.risk_aversion, np.round(w, 4))
        return w

    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _prepare(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(returns)
        arr = returns.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if arr.shape[0] < 2:
            raise ValueError("Need ≥ 2 historical observations")
        mu = arr.mean(axis=0)
        cov = np.cov(arr, rowvar=False)
        cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(cov.shape[0])
        return arr, mu, cov, list(returns.columns)
