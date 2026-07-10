"""Constrained weight optimization for V8 ensembles.

Provides :class:`WeightOptimizer` which solves the weight-optimization
problem underlying several ensemble strategies:

  * ``"ic"`` — maximize the Pearson correlation (Information Coefficient)
    between the ensemble output and the target.
  * ``"sharpe"`` — maximize the Sharpe ratio of the strategy that trades
    on the ensemble signal.
  * ``"shrinkage"`` — Ledoit-Wolf shrinkage estimator of the covariance
    matrix, used to compute inverse-volatility weights.
  * ``"equal"`` — uniform weights (1/N).

All methods produce weights that sum to 1 and (by default) are non-negative
(long-only).  ``allow_short=True`` lifts the non-negativity constraint for
methods that support it (ic, sharpe, equal).

The optimizers use only NumPy + SciPy (no torch), so they're fast and
deterministic.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from scipy.optimize import minimize
    from scipy.linalg import pinvh
    SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    SCIPY_AVAILABLE = False


class WeightOptimizer:
    """Optimizer for ensemble base-model weights.

    Parameters
    ----------
    method : str
        One of ``{"ic", "sharpe", "shrinkage", "equal"}``.
    allow_short : bool
        If ``True`` weights may be negative.  Default ``False`` (long-only).
    max_weight : float
        Cap on any single model's weight (helps regularisation).  Default 1.0.
    """

    _VALID_METHODS = {"ic", "sharpe", "shrinkage", "equal"}

    def __init__(
        self,
        method: str = "ic",
        allow_short: bool = False,
        max_weight: float = 1.0,
        risk_free_rate: float = 0.0,
        annualization_factor: float = 252.0,
    ) -> None:
        if method not in self._VALID_METHODS:
            raise ValueError(
                f"Unknown method '{method}'. Valid: {sorted(self._VALID_METHODS)}"
            )
        self.method = method
        self.allow_short = allow_short
        self.max_weight = float(max_weight)
        self.risk_free_rate = float(risk_free_rate)
        self.annualization_factor = float(annualization_factor)
        self.weights_: np.ndarray | None = None
        self.metrics_: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(
        self,
        base_predictions: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "WeightOptimizer":
        """Solve for the optimal weights.

        Parameters
        ----------
        base_predictions : np.ndarray, shape (N, M)
            Matrix of base-model predictions: each column is one model's
            predictions for ``N`` samples.
        y : np.ndarray, shape (N,)
            Target values.
        sample_weight : np.ndarray, optional
            Per-sample weight (e.g., recency weighting).
        """
        P = np.asarray(base_predictions, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if P.ndim != 2:
            raise ValueError(
                f"base_predictions must be 2-D (N, M); got shape {P.shape}."
            )
        if P.shape[0] != y.shape[0]:
            raise ValueError(
                f"Mismatch: {P.shape[0]} predictions vs {y.shape[0]} targets."
            )
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64).ravel()
            if sw.shape[0] != P.shape[0]:
                raise ValueError("sample_weight length mismatch.")
        else:
            sw = np.ones(P.shape[0], dtype=np.float64)
        n_models = P.shape[1]
        if self.method == "equal":
            w = np.ones(n_models) / n_models
        elif self.method == "shrinkage":
            w = self._shrinkage_weights(P, sw)
        elif self.method == "ic":
            w = self._optimize_correlation(P, y, sw)
        elif self.method == "sharpe":
            w = self._optimize_sharpe(P, y, sw)
        else:  # pragma: no cover — guarded by constructor
            raise ValueError(f"Unhandled method: {self.method}")
        # Clip & renormalise.
        w = np.clip(w, -self.max_weight if self.allow_short else 0.0, self.max_weight)
        s = w.sum()
        if abs(s) < 1e-12:
            w = np.ones(n_models) / n_models
        else:
            w = w / s
        self.weights_ = w
        # Metrics
        ensemble_pred = P @ w
        self.metrics_ = {
            "ensemble_ic": _safe_corr(ensemble_pred, y),
            "ensemble_sharpe": _sharpe(ensemble_pred * y, self.annualization_factor),
            "n_models": float(n_models),
            "effective_n": float(1.0 / np.sum(w ** 2)),
        }
        logger.info(
            "WeightOptimizer(%s): weights=%s metrics=%s",
            self.method, np.round(w, 4), self.metrics_,
        )
        return self

    def transform(self, base_predictions: np.ndarray) -> np.ndarray:
        """Apply learned weights to ``base_predictions``."""
        if self.weights_ is None:
            raise RuntimeError("WeightOptimizer has not been fitted yet.")
        P = np.asarray(base_predictions, dtype=np.float64)
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        return P @ self.weights_

    def fit_transform(
        self, base_predictions: np.ndarray, y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.fit(base_predictions, y, sample_weight).transform(base_predictions)

    @property
    def weights(self) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("WeightOptimizer has not been fitted yet.")
        return self.weights_.copy()

    # ------------------------------------------------------------------ #
    # Method implementations
    # ------------------------------------------------------------------ #
    def _shrinkage_weights(self, P: np.ndarray, sw: np.ndarray) -> np.ndarray:
        """Ledoit-Wolf shrinkage covariance → inverse-volatility weights.

        Falls back to equal weights if shrinkage fails numerically.
        """
        # Centre each column.
        P_c = P - (P * sw[:, None]).sum(axis=0) / sw.sum()
        # Sample covariance.
        cov = np.cov(P_c, rowvar=False, aweights=sw, ddof=1)
        if cov.ndim == 0:
            # Single-model case — degenerate.
            return np.array([1.0])
        # Ledoit-Wolf-style shrinkage toward diagonal.
        try:
            target = np.diag(np.diag(cov))
            mu = np.trace(cov) / cov.shape[0]
            d = np.diag(cov)
            # Shrinkage intensity (simplified — uses Frobenius norm).
            cov_norm = np.linalg.norm(cov - target, "fro") ** 2
            shrink = 0.5 if cov_norm < 1e-12 else 1.0 / (1.0 + cov_norm)
            cov_shrunk = shrink * target + (1 - shrink) * cov
            # Inverse-volatility weights.
            inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov_shrunk), 1e-12))
            w = inv_vol / inv_vol.sum()
            return w
        except Exception as exc:  # noqa: BLE001
            logger.warning("WeightOptimizer.shrinkage failed: %s — using equal weights.", exc)
            return np.ones(P.shape[1]) / P.shape[1]

    def _optimize_correlation(self, P: np.ndarray, y: np.ndarray, sw: np.ndarray) -> np.ndarray:
        """Maximise Pearson correlation between ensemble and target."""
        if not SCIPY_AVAILABLE:
            logger.warning("scipy not available — falling back to equal weights for 'ic'.")
            return np.ones(P.shape[1]) / P.shape[1]
        n = P.shape[1]
        # Weighted correlation loss.
        def neg_corr(w: np.ndarray) -> float:
            pred = P @ w
            # Weighted correlation.
            wsum = sw.sum()
            pm = (pred * sw).sum() / wsum
            ym = (y * sw).sum() / wsum
            pc = (pred - pm) * np.sqrt(sw)
            yc = (y - ym) * np.sqrt(sw)
            denom = np.linalg.norm(pc) * np.linalg.norm(yc)
            if denom < 1e-12:
                return 0.0
            corr = float(np.dot(pc, yc) / denom)
            return -corr
        # Constraints.
        bounds = (
            [(-self.max_weight, self.max_weight) if self.allow_short
             else (0.0, self.max_weight)] * n
        )
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        x0 = np.ones(n) / n
        res = minimize(
            neg_corr, x0, method="SLSQP", bounds=bounds,
            constraints=constraints, options={"maxiter": 500, "ftol": 1e-8},
        )
        if not res.success:
            logger.warning("IC optimizer failed (%s) — using equal weights.", res.message)
            return np.ones(n) / n
        return res.x

    def _optimize_sharpe(self, P: np.ndarray, y: np.ndarray, sw: np.ndarray) -> np.ndarray:
        """Maximise the Sharpe ratio of trading ``sign(ensemble_pred) * y``."""
        if not SCIPY_AVAILABLE:
            logger.warning("scipy not available — falling back to equal weights for 'sharpe'.")
            return np.ones(P.shape[1]) / P.shape[1]
        n = P.shape[1]
        # Daily returns = sign(pred) * y (long/flat, no shorts unless allowed).
        def neg_sharpe(w: np.ndarray) -> float:
            pred = P @ w
            if self.allow_short:
                positions = np.sign(pred)
            else:
                positions = np.where(pred > 0, 1.0, 0.0)
            rets = positions * y
            # Weighted mean / std.
            wsum = sw.sum()
            mu = (rets * sw).sum() / wsum
            var = ((rets - mu) ** 2 * sw).sum() / wsum
            if var < 1e-12:
                return 0.0
            sharpe = mu / np.sqrt(var) * np.sqrt(self.annualization_factor)
            return -sharpe
        bounds = (
            [(-self.max_weight, self.max_weight) if self.allow_short
             else (0.0, self.max_weight)] * n
        )
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        x0 = np.ones(n) / n
        res = minimize(
            neg_sharpe, x0, method="SLSQP", bounds=bounds,
            constraints=constraints, options={"maxiter": 500, "ftol": 1e-8},
        )
        if not res.success:
            logger.warning("Sharpe optimizer failed (%s) — using equal weights.", res.message)
            return np.ones(n) / n
        return res.x


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2:
        return 0.0
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _sharpe(returns: np.ndarray, annualization_factor: float = 252.0) -> float:
    r = np.asarray(returns, dtype=np.float64).ravel()
    if r.size < 2:
        return 0.0
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(mu / sd * np.sqrt(annualization_factor))
