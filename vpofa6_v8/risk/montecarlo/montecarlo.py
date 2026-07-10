"""
Monte Carlo Simulation Engine — portfolio paths and risk metrics.

The Monte Carlo simulator is the workhorse of V8's risk system. It
underpins the Monte Carlo VaR, Monte Carlo ES, the path-dependent
risk metrics (max loss over horizon, probability of loss), and the
tail-shock stress engine.

Four return-generating processes are supported:

  1. ``normal``   — multivariate Normal (μ̂, Σ̂) estimated from history.
  2. ``t``        — multivariate Student-t with ML-fitted ν for fat tails.
  3. ``bootstrap``— stationary block bootstrap of historical returns
                    (preserves cross-sectional correlation and the
                    empirical marginal distributions).
  4. ``gbm``      — Geometric Brownian Motion with per-asset μ and σ
                    (useful for long-horizon, multi-step paths).

All simulation paths accept a ``seed`` (or use the package-level RNG)
for full reproducibility — this is a hard V8 requirement for audit
trails.

References
----------
* Glasserman, P. (2003). *Monte Carlo Methods in Financial
  Engineering*, Springer.
* Efron, B. & Tibshirani, R.J. (1993). *An Introduction to the
  Bootstrap*, Chapman & Hall (block bootstrap).
* Hull, J. (2018). *Options, Futures, and Other Derivatives*, 10th ed.,
  Pearson (GBM).
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class MonteCarloSimulator:
    """Monte Carlo portfolio simulator with multiple return models.

    Parameters
    ----------
    seed : int, default 42
        Default RNG seed. Each public method also accepts ``seed``
        as a keyword argument for explicit reproducibility.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    # ───────────────────────────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────────────────────────
    def simulate_portfolio(
        self,
        returns: pd.DataFrame | pd.Series,
        weights: np.ndarray,
        n_sims: int,
        horizon_days: int,
        method: str = "normal",
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate ``n_sims`` terminal portfolio returns.

        Returns a 1-D array of length ``n_sims`` containing the
        cumulative portfolio return over ``horizon_days``.

        Parameters
        ----------
        returns : DataFrame or Series
            Historical returns sample (used to estimate μ, Σ).
        weights : ndarray
            Portfolio weight vector. Length must equal the number of
            assets in ``returns``.
        n_sims : int
            Number of Monte Carlo paths.
        horizon_days : int
            Holding period in trading days.
        method : str
            ``"normal"``, ``"t"``, ``"bootstrap"``, or ``"gbm"``.
        seed : int, optional
            Override the instance seed.

        Returns
        -------
        ndarray of shape (n_sims,)
            Simulated cumulative portfolio returns.
        """
        self._validate_method(method)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        w = np.asarray(weights, dtype=float).ravel()
        arr, mu, sigma = self._prepare_returns(returns)

        if arr.ndim == 1:
            # Single-asset series → simulate directly.
            path_sims = self._simulate_1d(
                arr, mu, sigma, n_sims, horizon_days, method, rng
            )
        else:
            if w.shape[0] != arr.shape[1]:
                raise ValueError(
                    f"weights length {w.shape[0]} != n_assets {arr.shape[1]}"
                )
            asset_sims = self._simulate_nd(
                arr, mu, sigma, n_sims, horizon_days, method, rng
            )
            # Aggregate to portfolio returns.
            path_sims = asset_sims @ w

        logger.debug(
            "simulate_portfolio: n_sims=%d h=%d method=%s → shape %s",
            n_sims, horizon_days, method, path_sims.shape,
        )
        return path_sims

    def simulate_paths(
        self,
        returns: pd.DataFrame | pd.Series,
        weights: np.ndarray,
        n_sims: int,
        horizon_days: int,
        n_steps: int | None = None,
        method: str = "normal",
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate full portfolio return paths for path-dependent analysis.

        Returns an array of shape ``(n_sims, n_steps)`` where each row
        is a realized path of cumulative portfolio returns over
        ``n_steps`` equally-spaced points spanning ``horizon_days``.

        For ``method="gbm"`` this is exact (geometric Brownian increments).
        For ``method="normal"`` and ``"t"`` we simulate daily increments
        and accumulate. For ``"bootstrap"`` we resample with replacement.
        """
        self._validate_method(method)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        w = np.asarray(weights, dtype=float).ravel()
        arr, mu, sigma = self._prepare_returns(returns)
        if n_steps is None:
            n_steps = max(horizon_days, 1)
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        if arr.ndim == 1:
            paths = self._simulate_paths_1d(
                arr, mu, sigma, n_sims, n_steps, method, rng
            )
        else:
            if w.shape[0] != arr.shape[1]:
                raise ValueError(
                    f"weights length {w.shape[0]} != n_assets {arr.shape[1]}"
                )
            asset_paths = self._simulate_paths_nd(
                arr, mu, sigma, n_sims, n_steps, method, rng
            )  # shape (n_sims, n_steps, n_assets)
            paths = asset_paths @ w  # shape (n_sims, n_steps)

        # Scale by horizon / n_steps to match total horizon_days.
        # Each step covers horizon_days / n_steps; daily step model
        # already produces per-step returns, so we rescale only for the
        # GBM case where dt is explicit.
        return paths

    def compute_risk_metrics(self, simulated_returns: np.ndarray) -> dict:
        """Compute a comprehensive risk-metric dictionary from simulations.

        Returns
        -------
        dict with keys:
            ``var_95``, ``var_99``   — 1-day VaR at 95/99% (positive loss)
            ``es_95``,  ``es_99``    — 1-day ES  at 95/99% (positive loss)
            ``mean``, ``std``        — first two moments
            ``skew``, ``kurtosis``   — sample skew & excess kurtosis
            ``max_loss``, ``max_gain``
            ``prob_loss``            — P(R < 0)
            ``prob_breach_5pct``     — P(loss > 5%)
        """
        arr = np.asarray(simulated_returns, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("simulated_returns is empty")
        var95 = -float(np.quantile(arr, 0.05, method="linear"))
        var99 = -float(np.quantile(arr, 0.01, method="linear"))
        es95 = -float(arr[arr <= np.quantile(arr, 0.05)].mean()) if np.any(
            arr <= np.quantile(arr, 0.05)
        ) else var95
        es99 = -float(arr[arr <= np.quantile(arr, 0.01)].mean()) if np.any(
            arr <= np.quantile(arr, 0.01)
        ) else var99
        return {
            "var_95": var95,
            "var_99": var99,
            "es_95": es95,
            "es_99": es99,
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "skew": float(stats.skew(arr, bias=False)) if arr.size > 2 else 0.0,
            "kurtosis": (
                float(stats.kurtosis(arr, fisher=True, bias=False))
                if arr.size > 3 else 0.0
            ),
            "max_loss": float(-arr.max()),
            "max_gain": float(arr.max()),
            "prob_loss": float(np.mean(arr < 0.0)),
            "prob_breach_5pct": float(np.mean(arr < -0.05)),
            "n_simulations": int(arr.size),
        }

    def stress_paths(
        self,
        returns: pd.DataFrame | pd.Series,
        weights: np.ndarray,
        shock_magnitude: float = 3.0,
        shock_direction: str = "both",
        n_sims: int = 10_000,
        seed: int | None = None,
    ) -> np.ndarray:
        """Apply a correlated tail shock to simulated portfolio returns.

        Generates ``n_sims`` baseline portfolio returns under a fitted
        Normal model, then overlays an idiosyncratic tail shock by
        shifting the mean of every asset by ``±shock_magnitude`` standard
        deviations. ``shock_direction`` controls the sign:

            ``"down"``  — purely adverse (mean shifted DOWN)
            ``"up"``    — purely favorable (mean shifted UP)
            ``"both"``  — split simulations, half adverse / half favorable

        Returns
        -------
        ndarray of shape (n_sims,)
            Stressed portfolio returns (negative = loss).
        """
        if shock_magnitude < 0:
            raise ValueError(f"shock_magnitude must be >= 0, got {shock_magnitude}")
        if shock_direction not in ("both", "up", "down"):
            raise ValueError(
                f"shock_direction must be 'both', 'up', or 'down', got {shock_direction!r}"
            )
        rng = np.random.default_rng(self.seed if seed is None else seed)
        w = np.asarray(weights, dtype=float).ravel()
        arr, mu, sigma = self._prepare_returns(returns)

        if arr.ndim == 1:
            mu_vec = np.array([mu])
            sigma_vec = np.array([sigma])
            cov = np.array([[sigma ** 2]])
        else:
            mu_vec = mu
            cov = sigma
            sigma_vec = np.sqrt(np.diag(cov))

        if w.shape[0] != mu_vec.shape[0]:
            raise ValueError("weights length mismatch with n_assets")

        # Allocate sims across shock directions.
        if shock_direction == "both":
            n_down = n_sims // 2
            n_up = n_sims - n_down
            sims_down = self._draw_normal(mu_vec, cov, n_down, rng, shift_sign=-1, shock=shock_magnitude, sigma_vec=sigma_vec)
            sims_up = self._draw_normal(mu_vec, cov, n_up, rng, shift_sign=+1, shock=shock_magnitude, sigma_vec=sigma_vec)
            sims = np.vstack([sims_down, sims_up])
        elif shock_direction == "down":
            sims = self._draw_normal(mu_vec, cov, n_sims, rng, shift_sign=-1, shock=shock_magnitude, sigma_vec=sigma_vec)
        else:  # up
            sims = self._draw_normal(mu_vec, cov, n_sims, rng, shift_sign=+1, shock=shock_magnitude, sigma_vec=sigma_vec)

        portfolio_sims = sims @ w
        logger.debug(
            "stress_paths: n_sims=%d shock=%.2fσ dir=%s → mean=%.6f std=%.6f",
            n_sims, shock_magnitude, shock_direction,
            float(portfolio_sims.mean()), float(portfolio_sims.std(ddof=1)),
        )
        return portfolio_sims

    # ───────────────────────────────────────────────────────────────────
    # Private simulation kernels
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _validate_method(method: str) -> None:
        if method not in ("normal", "t", "bootstrap", "gbm"):
            raise ValueError(
                f"method must be one of normal/t/bootstrap/gbm, got {method!r}"
            )

    @staticmethod
    def _prepare_returns(
        returns: pd.DataFrame | pd.Series,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coerce returns to ndarray, estimate mean and covariance.

        Returns
        -------
        arr : ndarray
            1-D or 2-D array of returns.
        mu : ndarray or float
            Mean vector (or scalar for 1-D).
        sigma : ndarray or float
            Covariance matrix (or scalar variance) for 2-D / 1-D.
        """
        if isinstance(returns, pd.DataFrame):
            arr = returns.to_numpy(dtype=float)
            arr = arr[np.isfinite(arr).all(axis=1)]
            mu = arr.mean(axis=0)
            cov = np.cov(arr, rowvar=False)
            cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(cov.shape[0])
            return arr, mu, cov
        if isinstance(returns, pd.Series):
            arr = returns.to_numpy(dtype=float)
        else:
            arr = np.asarray(returns, dtype=float)
        arr = arr[np.isfinite(arr)]
        mu = float(np.mean(arr))
        sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        return arr, mu, sigma

    def _simulate_1d(
        self,
        arr: np.ndarray,
        mu: float,
        sigma: float,
        n_sims: int,
        horizon: int,
        method: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate 1-D terminal returns."""
        if method == "normal":
            sims = rng.normal(loc=mu, scale=sigma, size=n_sims)
        elif method == "t":
            nu = self._fit_t_df(arr.reshape(-1, 1))
            sims = mu + sigma * rng.standard_t(df=nu, size=n_sims)
        elif method == "bootstrap":
            sims = self._block_bootstrap_1d(arr, n_sims, horizon, rng)
            return sims  # already horizon-aware
        elif method == "gbm":
            # GBM log-return: r = (μ - 0.5σ²)·dt + σ·√dt·Z ; dt = horizon years
            # We use trading-day convention: dt per day = 1/252 year.
            dt = horizon / 252.0
            sims = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_sims)
        if horizon > 1:
            sims = sims * float(np.sqrt(horizon))
        return sims

    def _simulate_nd(
        self,
        arr: np.ndarray,
        mu: np.ndarray,
        cov: np.ndarray,
        n_sims: int,
        horizon: int,
        method: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate (n_sims, n_assets) terminal asset returns."""
        if method == "normal":
            sims = rng.multivariate_normal(mu, cov, size=n_sims)
        elif method == "t":
            nu = self._fit_t_df(arr)
            sims = self._mv_t(mu, cov, df=nu, size=n_sims, rng=rng)
        elif method == "bootstrap":
            sims = self._block_bootstrap_nd(arr, n_sims, horizon, rng)
            return sims  # already horizon-aware
        elif method == "gbm":
            dt = horizon / 252.0
            drift = (mu - 0.5 * np.diag(cov)) * dt
            normal = rng.multivariate_normal(np.zeros_like(mu), cov, size=n_sims)
            sims = drift + normal * np.sqrt(dt)
        if horizon > 1:
            sims = sims * float(np.sqrt(horizon))
        return sims

    def _simulate_paths_1d(
        self,
        arr: np.ndarray,
        mu: float,
        sigma: float,
        n_sims: int,
        n_steps: int,
        method: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate (n_sims, n_steps) cumulative 1-D return paths."""
        dt = 1.0 / 252.0  # daily
        if method in ("normal", "gbm"):
            z = rng.standard_normal((n_sims, n_steps))
            if method == "gbm":
                increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
            else:
                increments = mu + sigma * z
            paths = np.cumsum(increments, axis=1)
        elif method == "t":
            nu = self._fit_t_df(arr.reshape(-1, 1))
            increments = mu + sigma * rng.standard_t(df=nu, size=(n_sims, n_steps))
            paths = np.cumsum(increments, axis=1)
        else:  # bootstrap
            increments = self._block_bootstrap_1d_paths(arr, n_sims, n_steps, rng)
            paths = np.cumsum(increments, axis=1)
        return paths

    def _simulate_paths_nd(
        self,
        arr: np.ndarray,
        mu: np.ndarray,
        cov: np.ndarray,
        n_sims: int,
        n_steps: int,
        method: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate (n_sims, n_steps, n_assets) cumulative asset paths."""
        n_assets = mu.shape[0]
        dt = 1.0 / 252.0
        out = np.zeros((n_sims, n_steps, n_assets))
        if method in ("normal", "gbm"):
            # Vectorized MVN draw: shape (n_sims, n_steps, n_assets)
            z = rng.standard_normal((n_sims, n_steps, n_assets))
            # Apply Cholesky factor to introduce cross-asset correlation.
            try:
                L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(cov + 1e-10 * np.eye(n_assets))
            correlated = z @ L.T  # (n_sims, n_steps, n_assets)
            if method == "gbm":
                drift = (mu - 0.5 * np.diag(cov)) * dt
                increments = drift + correlated * np.sqrt(dt)
            else:
                increments = mu + correlated
            out = np.cumsum(increments, axis=1)
        elif method == "t":
            nu = self._fit_t_df(arr)
            try:
                L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(cov + 1e-10 * np.eye(n_assets))
            z = rng.standard_normal((n_sims, n_steps, n_assets))
            correlated = z @ L.T
            g = rng.chisquare(nu, size=(n_sims, n_steps)) / nu
            increments = mu + correlated / np.sqrt(g)[:, :, None]
            out = np.cumsum(increments, axis=1)
        else:  # bootstrap
            increments = self._block_bootstrap_nd_paths(arr, n_sims, n_steps, rng)
            out = np.cumsum(increments, axis=1)
        return out

    # ───────────────────────────────────────────────────────────────────
    # Block bootstrap kernels
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _block_bootstrap_1d(
        arr: np.ndarray,
        n_sims: int,
        horizon: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Stationary block bootstrap of 1-D returns (Politis & Romano 1994).

        Block length is geometric with mean √n (optimal for stationary
        processes). We resample ``horizon`` blocks per simulation.
        """
        n = arr.shape[0]
        if n < horizon + 5:
            # Fall back to plain iid resampling for tiny samples.
            idx = rng.integers(0, n, size=(n_sims, horizon))
            return arr[idx].sum(axis=1)
        mean_block = max(int(np.sqrt(n)), 2)
        # Sample block lengths ~ Geometric(1/mean_block).
        out = np.empty(n_sims, dtype=float)
        for i in range(n_sims):
            total = 0.0
            count = 0
            while count < horizon:
                block_len = max(1, int(rng.geometric(1.0 / mean_block)))
                start = rng.integers(0, n)
                end = min(start + block_len, n)
                # Circular wrap-around (stationary bootstrap).
                block = np.concatenate([arr[start:end], arr[: max(0, start + block_len - n)]])
                total += block[: horizon - count].sum()
                count += block.shape[0]
            out[i] = total
        return out

    @staticmethod
    def _block_bootstrap_nd(
        arr: np.ndarray,
        n_sims: int,
        horizon: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Block bootstrap for multivariate returns (preserves cross-corr)."""
        n, k = arr.shape
        mean_block = max(int(np.sqrt(n)), 2)
        out = np.zeros((n_sims, k), dtype=float)
        for i in range(n_sims):
            count = 0
            while count < horizon:
                block_len = max(1, int(rng.geometric(1.0 / mean_block)))
                start = rng.integers(0, n)
                idx = [(start + j) % n for j in range(block_len)]
                take = min(block_len, horizon - count)
                out[i] += arr[idx[:take]].sum(axis=0)
                count += take
        return out

    @staticmethod
    def _block_bootstrap_1d_paths(
        arr: np.ndarray,
        n_sims: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = arr.shape[0]
        idx = rng.integers(0, n, size=(n_sims, n_steps))
        return arr[idx]

    @staticmethod
    def _block_bootstrap_nd_paths(
        arr: np.ndarray,
        n_sims: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n, k = arr.shape
        idx = rng.integers(0, n, size=(n_sims, n_steps))
        return arr[idx]

    # ───────────────────────────────────────────────────────────────────
    # Distribution helpers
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

    @staticmethod
    def _draw_normal(
        mu: np.ndarray,
        cov: np.ndarray,
        n: int,
        rng: np.random.Generator,
        shift_sign: int,
        shock: float,
        sigma_vec: np.ndarray,
    ) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, mu.shape[0]))
        shifted_mu = mu + shift_sign * shock * sigma_vec
        sims = rng.multivariate_normal(shifted_mu, cov, size=n)
        return sims
