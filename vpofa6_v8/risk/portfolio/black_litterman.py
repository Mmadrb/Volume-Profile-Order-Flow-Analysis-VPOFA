"""
Black-Litterman Portfolio Optimization.

The Black-Litterman (1991, 1992) model combines an investor's prior
views with the market-implied equilibrium returns to produce a
posterior expected-return vector that is then fed into a mean-variance
optimizer. Compared with raw Markowitz on sample means, BL produces
much more stable portfolio weights that are less sensitive to
estimation error in μ.

Model
-----
1. **Prior**: The market-implied equilibrium excess returns are

       Π = δ · Σ · w_mkt

   where ``δ = (μ_mkt - r_f) / σ_mkt²`` is the market risk-aversion
   coefficient and ``w_mkt`` are the market-capitalization weights.

2. **Views**: An investor expresses ``k`` views via a ``P (k×n)``
   picking matrix and ``Q (k×1)`` view-return vector. The view
   uncertainty is captured by ``Ω (k×k)``, diagonal by convention.

3. **Posterior expected returns** (the canonical Black-Litterman
   formula):

       E[R] = [(τΣ)^-1 + P' Ω^-1 P]^-1 · [(τΣ)^-1 Π + P' Ω^-1 Q]

4. **Posterior covariance**:

       Σ_BL = Σ + [(τΣ)^-1 + P' Ω^-1 P]^-1

5. The posterior ``E[R]`` and ``Σ_BL`` are passed to a Markowitz
   optimizer to produce the final weights.

View specification
------------------
Views are dicts of either form:

* Absolute view: ``{"asset": "BTC", "value": 0.10, "confidence": 0.5}``
  ⇒ "BTC will return 10% over the horizon" with confidence 0.5.

* Relative view: ``{"assets": ["BTC", "ETH"], "outperform": "BTC",
  "value": 0.05, "confidence": 0.6}`` ⇒ "BTC will outperform ETH by
  5%".

References
----------
* Black, F. & Litterman, R. (1991). "Global Asset Allocation with
  Equities, Bonds, and Currencies," *Goldman Sachs Fixed Income
  Research*.
* Black, F. & Litterman, R. (1992). "Global Portfolio Optimization,"
  *Financial Analysts Journal*, 48(5), 28–43.
* Idzorek, T. (2007). "A Step-by-Step Guide to the Black-Litterman
  Model," in *Incorporating User Views in Investments*, Wiley.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class BlackLittermanOptimizer:
    """Black-Litterman optimizer with absolute and relative views.

    Parameters
    ----------
    risk_free_rate : float, default 0.0
        Risk-free rate used to derive equilibrium excess returns.
    tau : float, default 0.025
        Black-Litterman uncertainty scaling on the prior. The standard
        value is 0.025 (Lee 2000); values in [0.01, 0.05] are typical.
    delta : float, default 2.5
        Market risk-aversion coefficient. Default 2.5 (Black-Litterman
        recommended range 2.0–4.0).
    long_only : bool, default True
        Constrain weights to be non-negative.
    annualization_factor : int, default 252
        For annualization when computing Sharpe in the inner optimizer.
    """

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        tau: float = 0.025,
        delta: float = 2.5,
        long_only: bool = True,
        annualization_factor: int = 252,
        max_weight: float = 1.0,
    ) -> None:
        self.risk_free_rate = float(risk_free_rate)
        self.tau = float(tau)
        self.delta = float(delta)
        self.long_only = bool(long_only)
        self.annualization_factor = int(annualization_factor)
        self.max_weight = float(max_weight)

    # ───────────────────────────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────────────────────────
    def optimize(
        self,
        returns: pd.DataFrame,
        market_weights: Sequence[float] | np.ndarray,
        views: Sequence[dict],
        tau: float | None = None,
    ) -> np.ndarray:
        """Compute Black-Litterman optimal weights.

        Parameters
        ----------
        returns : DataFrame
            Historical returns sample (used to estimate Σ).
        market_weights : array-like
            Market-cap (or benchmark) weights. Length must equal number
            of assets in ``returns``.
        views : list of dict
            Each dict is an absolute or relative view (see module
            docstring).
        tau : float, optional
            Override the instance ``tau``.

        Returns
        -------
        ndarray
            Posterior-based optimal weights summing to 1.
        """
        arr, cov, labels, label_to_idx = self._prepare(returns)
        n = arr.shape[1]
        w_mkt = np.asarray(market_weights, dtype=float).ravel()
        if w_mkt.shape[0] != n:
            raise ValueError(
                f"market_weights length {w_mkt.shape[0]} != n_assets {n}"
            )
        if abs(w_mkt.sum() - 1.0) > 1e-6:
            logger.warning("market_weights do not sum to 1 (sum=%.4f); normalizing.",
                           w_mkt.sum())
            w_mkt = w_mkt / max(w_mkt.sum(), 1e-12)

        tau_eff = self.tau if tau is None else float(tau)

        # ── 1. Prior: equilibrium excess returns Π = δ Σ w_mkt ──
        pi = self.delta * cov @ w_mkt
        logger.debug("BL prior Π: %s", np.round(pi, 4))

        # ── 2. Build P (k×n) and Q (k×1) from views ──
        P, Q, omega_diag = self._build_views(views, labels, label_to_idx, cov, tau_eff)

        # ── 3. Posterior E[R] = [(τΣ)^-1 + P' Ω^-1 P]^-1 [(τΣ)^-1 Π + P' Ω^-1 Q] ──
        posterior_returns, posterior_cov = self._posterior(
            pi, cov, P, Q, omega_diag, tau_eff
        )
        logger.debug("BL posterior E[R]: %s", np.round(posterior_returns, 4))

        # ── 4. Markowitz on posterior ──
        w = self._mean_variance(posterior_returns, posterior_cov)
        logger.debug("BL weights: %s", np.round(w, 4))
        return w

    # ───────────────────────────────────────────────────────────────────
    # View parsing
    # ───────────────────────────────────────────────────────────────────
    def _build_views(
        self,
        views: Sequence[dict],
        labels: list[str],
        label_to_idx: dict[str, int],
        cov: np.ndarray,
        tau: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct the picking matrix P, view vector Q, and Ω diagonal.

        Confidence is interpreted per Idzorek (2007): a confidence of
        ``c`` produces a view variance of ``(1-c)/c · (P τΣ P')_ii`` so
        that ``c → 1`` ⇒ Ω → 0 (certain view), ``c → 0`` ⇒ Ω → ∞
        (view ignored). This makes the prior-vs-views blend intuitive
        and parameter-free.
        """
        if not views:
            # No views — pure prior.
            return (
                np.zeros((0, len(labels))),
                np.zeros(0),
                np.zeros(0),
            )
        k = len(views)
        n = len(labels)
        P = np.zeros((k, n))
        Q = np.zeros(k)
        omega_diag = np.zeros(k)

        for i, view in enumerate(views):
            conf = float(view.get("confidence", 0.5))
            if not (0.0 < conf <= 1.0):
                raise ValueError(
                    f"View {i}: confidence must be in (0, 1], got {conf}"
                )
            value = float(view["value"])
            view_type = str(view.get("type", "absolute")).lower()

            if view_type == "absolute":
                asset = str(view["asset"])
                if asset not in label_to_idx:
                    raise KeyError(f"View {i}: asset {asset!r} not in returns columns")
                P[i, label_to_idx[asset]] = 1.0
                Q[i] = value
            elif view_type == "relative":
                assets = list(view["assets"])
                outperform = str(view["outperform"])
                if outperform not in assets:
                    raise ValueError(
                        f"View {i}: outperform asset {outperform!r} must be in assets list"
                    )
                # Long the outperformer, short the others equally.
                long_idx = label_to_idx[outperform]
                shorts = [a for a in assets if a != outperform]
                if not shorts:
                    raise ValueError(f"View {i}: relative view needs ≥ 2 assets")
                P[i, long_idx] = 1.0
                for s in shorts:
                    if s not in label_to_idx:
                        raise KeyError(f"View {i}: asset {s!r} not in returns columns")
                    P[i, label_to_idx[s]] = -1.0 / len(shorts)
                Q[i] = value
            else:
                raise ValueError(f"View {i}: unknown type {view_type!r}")

            # Idzorek confidence → Ω_ii.
            var_view = float(P[i] @ (tau * cov) @ P[i])
            # (1 - c) / c ⇒ c=0.5 → Ω = var_view (matches prior
            # uncertainty). c=1 → Ω=0 (certain view).
            omega_diag[i] = max((1.0 - conf) / conf * var_view, 1e-12)

        return P, Q, omega_diag

    @staticmethod
    def _posterior(
        pi: np.ndarray,
        cov: np.ndarray,
        P: np.ndarray,
        Q: np.ndarray,
        omega_diag: np.ndarray,
        tau: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute BL posterior expected returns and covariance.

        E[R] = [(τΣ)^-1 + P' Ω^-1 P]^-1 · [(τΣ)^-1 Π + P' Ω^-1 Q]
        Σ_BL = Σ + [(τΣ)^-1 + P' Ω^-1 P]^-1
        """
        tau_sigma = tau * cov
        if P.shape[0] == 0:
            # No views — return prior and Σ.
            return pi.copy(), cov.copy()
        omega_inv = np.diag(1.0 / omega_diag)
        # Use solve rather than explicit inverse for numerical stability.
        # A = (τΣ)^-1 + P' Ω^-1 P
        A = np.linalg.inv(tau_sigma) + P.T @ omega_inv @ P
        # b = (τΣ)^-1 Π + P' Ω^-1 Q
        b = np.linalg.solve(tau_sigma, pi) + P.T @ omega_inv @ Q
        A_inv = np.linalg.inv(A)
        posterior_mu = A_inv @ b
        posterior_cov = cov + A_inv
        return posterior_mu, posterior_cov

    # ───────────────────────────────────────────────────────────────────
    # Inner mean-variance optimizer
    # ───────────────────────────────────────────────────────────────────
    def _mean_variance(self, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Max-Sharpe Markowitz on the BL posterior (long-only by default)."""
        n = mu.shape[0]
        if self.long_only:
            bounds = [(0.0, self.max_weight)] * n
        else:
            bounds = [(-self.max_weight, self.max_weight)] * n

        def neg_sharpe(w: np.ndarray) -> float:
            ret = float(w @ mu)
            vol = float(np.sqrt(w @ cov @ w))
            if vol <= 0:
                return 1e10
            return -(ret - self.risk_free_rate) / vol

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        w0 = np.ones(n) / n
        res = minimize(
            neg_sharpe, w0, method="SLSQP", bounds=bounds,
            constraints=constraints, options={"maxiter": 500, "ftol": 1e-9},
        )
        w = res.x
        if self.long_only:
            w = np.clip(w, 0.0, self.max_weight)
        if w.sum() > 0:
            w = w / w.sum()
        return w

    # ───────────────────────────────────────────────────────────────────
    def _prepare(
        self, returns: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(returns)
        arr = returns.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if arr.shape[0] < 2:
            raise ValueError("Need ≥ 2 historical observations for Σ estimation")
        cov = np.cov(arr, rowvar=False)
        cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(cov.shape[0])
        labels = list(returns.columns)
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        return arr, cov, labels, label_to_idx
