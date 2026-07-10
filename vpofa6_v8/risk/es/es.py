"""
Expected Shortfall (ES / CVaR) — institutional implementations.

Expected Shortfall is the **average loss conditional on exceeding the
VaR threshold**. Unlike VaR it is a *coherent* risk measure in the
Artzner et al. (1999) sense: sub-additive, monotone, positively
homogeneous, and translation-invariant. It is therefore the preferred
tail-risk measure under Basel III / FRTB.

Formally, for a loss ``L = -R`` with confidence ``c``:

    ES_c = E[ L | L ≥ VaR_c ]

This module implements four methodologies:

  1. ``historical`` — empirical average of the worst ``(1-c)`` returns.
  2. ``parametric`` — closed-form ES under Normality.
  3. ``monte_carlo`` — simulation-based ES.
  4. ``spectral_es`` — exponentially weighted (Acerbi 2002) spectral
     risk measure generalizing ES.

All methods return ES as a POSITIVE number representing the average
loss.

References
----------
* Artzner, P., Delbaen, F., Eber, J.-M., Heath, D. (1999). "Coherent
  Measures of Risk," *Mathematical Finance*, 9(3), 203–228.
* Acerbi, C. (2002). "Spectral Measures of Risk: A Coherent
  Representation of Subjective Risk Aversion," *Journal of Banking &
  Finance*, 26(7), 1505–1518.
* Rockafellar, R.T. & Uryasev, S. (2000). "Optimization of Conditional
  Value-at-Risk," *Journal of Risk*, 2(3), 21–41.
* Basel Committee on Banking Supervision (2019). *Minimum Capital
  Requirements for Market Risk* (FRTB).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class ExpectedShortfall:
    """Compute Expected Shortfall via four methodologies.

    Each method takes a returns object, a confidence level (e.g. 0.95
    or 0.99), and a horizon in trading days. Returns are interpreted
    as **periodic returns** (e.g. daily); horizon scaling uses the
    square-root-of-time rule for the parametric and Monte Carlo
    methods, while the historical method aggregates by block.

    All returned values are POSITIVE numbers representing average loss.
    """

    # ───────────────────────────────────────────────────────────────────
    # Helpers
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _as_1d(returns: pd.DataFrame | pd.Series | Sequence[float]) -> np.ndarray:
        if isinstance(returns, pd.DataFrame):
            if returns.shape[1] == 1:
                arr = returns.iloc[:, 0].to_numpy(dtype=float)
            else:
                arr = returns.mean(axis=1).to_numpy(dtype=float)
        elif isinstance(returns, pd.Series):
            arr = returns.to_numpy(dtype=float)
        else:
            arr = np.asarray(returns, dtype=float)
        return arr[np.isfinite(arr)]

    @staticmethod
    def _validate(confidence: float, horizon: int) -> None:
        if not (0.0 < confidence < 1.0):
            raise ValueError(f"confidence must be in (0, 1), got {confidence}")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

    # ───────────────────────────────────────────────────────────────────
    # 1. Historical ES
    # ───────────────────────────────────────────────────────────────────
    def historical(
        self,
        returns: pd.DataFrame | pd.Series | Sequence[float],
        confidence: float,
        horizon: int,
    ) -> float:
        """Historical ES — average of the worst (1-c) historical returns.

        For a confidence level ``c``, the ES is the mean of all returns
        in the empirical ``(1-c)`` tail:

            ES_h = -mean( r : r ≤ quantile_{1-c}(r) ) · √h

        Under i.i.d. this is unbiased for the true conditional mean of
        the tail.

        Returns the ES as a positive number (loss).
        """
        self._validate(confidence, horizon)
        arr = self._as_1d(returns)
        if arr.size < 30:
            logger.warning("Historical ES on only %d obs.", arr.size)
        alpha = 1.0 - confidence
        threshold = float(np.quantile(arr, alpha, method="linear"))
        tail = arr[arr <= threshold]
        if tail.size == 0:
            # Degenerate: all returns above the (rare) cutoff.
            es_1d = -threshold
        else:
            es_1d = -float(np.mean(tail))
        es_h = es_1d * float(np.sqrt(horizon))
        logger.debug(
            "historical ES c=%.3f h=%d → %.6f (threshold=%.6f, n_tail=%d)",
            confidence, horizon, es_h, threshold, tail.size,
        )
        return es_h

    # ───────────────────────────────────────────────────────────────────
    # 2. Parametric (Normal) ES
    # ───────────────────────────────────────────────────────────────────
    def parametric(
        self,
        returns: pd.DataFrame | pd.Series | Sequence[float],
        confidence: float,
        horizon: int,
    ) -> float:
        """Parametric ES under Normality.

        Closed form for the ES of a Normal random variable R ~ N(μ, σ²):

            ES_c = -μ + σ · φ(z) / (1-c) · √h

        where ``z = Φ^{-1}(1-c)`` is the VaR z-score, ``φ`` is the
        standard Normal PDF, and ``√h`` applies square-root-of-time
        scaling. The factor ``φ(z) / (1-c)`` is the inverse Mills ratio
        for the standard Normal lower tail.

        Returns the ES as a positive number (loss).

        Reference
        ---------
        * Alexander, C. (2008), *Market Risk Analysis IV*, eq. (2.13).
        """
        self._validate(confidence, horizon)
        arr = self._as_1d(returns)
        mu = float(np.mean(arr))
        sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        z = float(stats.norm.ppf(1.0 - confidence))  # negative
        pdf_z = float(stats.norm.pdf(z))
        # ES_1d in *return* units (negative number = loss). The formula:
        #   E[R | R ≤ μ + zσ] = μ - σ · φ(z)/(1-c)
        es_1d_return = mu - sigma * pdf_z / (1.0 - confidence)
        es_h = -es_1d_return * float(np.sqrt(horizon))
        logger.debug(
            "parametric ES c=%.3f h=%d → %.6f (μ=%.6f σ=%.6f z=%.4f φ(z)=%.6f)",
            confidence, horizon, es_h, mu, sigma, z, pdf_z,
        )
        return es_h

    # ───────────────────────────────────────────────────────────────────
    # 3. Monte Carlo ES
    # ───────────────────────────────────────────────────────────────────
    def monte_carlo(
        self,
        returns: pd.DataFrame | pd.Series | Sequence[float],
        confidence: float,
        horizon: int,
        n_sims: int = 10_000,
        seed: int = 42,
        distribution: str = "normal",
    ) -> float:
        """Monte Carlo ES — average of the simulated tail losses.

        Simulates ``n_sims`` returns from a fitted Normal or Student-t
        (matching the VaR module's MVN/MVT generators) and reports the
        mean of the worst ``(1-c)`` fraction.

        Returns the ES as a positive number (loss).
        """
        self._validate(confidence, horizon)
        if n_sims < 100:
            raise ValueError(f"n_sims too small: {n_sims}")
        if distribution not in ("normal", "t"):
            raise ValueError(
                f"distribution must be 'normal' or 't', got {distribution!r}"
            )
        rng = np.random.default_rng(seed)

        if isinstance(returns, pd.DataFrame) and returns.shape[1] > 1:
            arr = returns.to_numpy(dtype=float)
            mu = arr.mean(axis=0)
            cov = np.cov(arr, rowvar=False)
            cov = 0.5 * (cov + cov.T) + 1e-10 * np.eye(cov.shape[0])
            if distribution == "normal":
                sims = rng.multivariate_normal(mu, cov, size=n_sims)
            else:
                nu = self._fit_t_df(arr)
                sims = self._mv_t(mu, cov, df=nu, size=n_sims, rng=rng)
            portfolio_sims = sims.mean(axis=1)
        else:
            arr = self._as_1d(returns)
            mu = float(np.mean(arr))
            sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            if distribution == "normal":
                portfolio_sims = rng.normal(loc=mu, scale=sigma, size=n_sims)
            else:
                nu = self._fit_t_df(arr.reshape(-1, 1))
                portfolio_sims = mu + sigma * rng.standard_t(df=nu, size=n_sims)

        if horizon > 1:
            portfolio_sims = portfolio_sims * float(np.sqrt(horizon))

        alpha = 1.0 - confidence
        threshold = float(np.quantile(portfolio_sims, alpha, method="linear"))
        tail = portfolio_sims[portfolio_sims <= threshold]
        if tail.size == 0:
            es_h = -threshold
        else:
            es_h = -float(np.mean(tail))
        logger.debug(
            "monte_carlo ES c=%.3f h=%d dist=%s n=%d → %.6f",
            confidence, horizon, distribution, n_sims, es_h,
        )
        return es_h

    # ───────────────────────────────────────────────────────────────────
    # 4. Spectral ES
    # ───────────────────────────────────────────────────────────────────
    def spectral_es(
        self,
        returns: pd.DataFrame | pd.Series | Sequence[float],
        confidence: float,
        lambda_param: float = 1.0,
        horizon: int = 1,
    ) -> float:
        """Spectral (exponentially weighted) Expected Shortfall.

        Generalizes ES to a weighted integral over the tail (Acerbi
        2002). For an exponential weighting kernel with risk-aversion
        parameter ``λ > 0``,

            φ(p; λ) = (λ · e^{-λ(1-p)}) / (1 - e^{-λ})   for p ∈ [0,1]

        the spectral risk measure is

            M_φ = ∫_0^1 φ(p; λ) · VaR_p dp

        We evaluate this by integrating over a grid of confidence
        levels ``p ∈ [c, 1]`` (the tail). Setting ``λ → 0`` recovers
        the uniform weighting — i.e. plain ES at confidence ``c``.

        Returns the spectral ES as a positive number (loss).

        References
        ----------
        * Acerbi, C. (2002). "Spectral Measures of Risk," *JBF*, 26(7).
        * Dowd, K. (2005). *Measuring Market Risk*, 2nd ed., Wiley.
        """
        self._validate(confidence, horizon)
        if lambda_param <= 0:
            raise ValueError(f"lambda_param must be > 0, got {lambda_param}")
        arr = self._as_1d(returns)
        if arr.size < 30:
            logger.warning("Spectral ES on only %d obs.", arr.size)

        # Grid of tail probabilities (denser near the extreme tail).
        n_grid = 200
        # p in (1-c, 1): levels we integrate the spectral kernel over.
        p_grid = np.linspace(confidence, 0.999, n_grid)
        # Spectral kernel weights, normalized to sum to 1 on the grid.
        kernel = lambda_param * np.exp(-lambda_param * (1.0 - p_grid))
        kernel = kernel / np.trapezoid(kernel, p_grid)

        # VaR at each p (loss as positive). Use empirical quantile.
        var_grid = np.array(
            [-float(np.quantile(arr, 1.0 - p, method="linear")) for p in p_grid]
        )
        spectral_es_1d = float(np.trapezoid(kernel * var_grid, p_grid))
        spectral_es_h = spectral_es_1d * float(np.sqrt(horizon))
        logger.debug(
            "spectral ES c=%.3f λ=%.3f h=%d → %.6f",
            confidence, lambda_param, horizon, spectral_es_h,
        )
        return spectral_es_h

    # ───────────────────────────────────────────────────────────────────
    # Internal helpers
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _fit_t_df(arr: np.ndarray) -> float:
        try:
            mu = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1)
            std[std == 0] = 1.0
            z = (arr - mu) / std
            z = z[np.isfinite(z)].ravel()
            if z.size < 50:
                return 5.0
            with np.errstate(all="ignore"):
                df, _, _ = stats.t.fit(z)
            if not np.isfinite(df) or df <= 1.0:
                return 5.0
            return float(min(max(df, 2.5), 60.0))
        except Exception as exc:  # noqa: BLE001
            logger.debug("t-df fit failed (%s); defaulting to ν=5", exc)
            return 5.0

    @staticmethod
    def _mv_t(
        mean: np.ndarray,
        cov: np.ndarray,
        df: float,
        size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        dim = mean.shape[0]
        normal = rng.multivariate_normal(np.zeros(dim), cov, size=size)
        g = rng.chisquare(df, size=size) / df
        return mean + normal / np.sqrt(g)[:, None]
