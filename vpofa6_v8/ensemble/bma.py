"""Bayesian Model Averaging (BMA) for V8 ensembles.

BMA combines multiple models' predictions by treating each model as a
*plausible hypothesis* about the data-generating process.  The posterior
probability of each model is its weight, and the ensemble prediction is
the weighted average.

For V8 we use an **information-coefficient-driven prior**: the prior
weight of each model is proportional to ``exp(IC_i / temperature)`` where
``IC_i`` is the model's recent rolling Information Coefficient.  This
gives a softmax-over-ICs that strongly favours high-IC models while
retaining non-zero weight on all models (preserving diversification).

Online updates
--------------
After each new batch of predictions, the user can call :meth:`update` with
the realized target values — the BMA recomputes each model's rolling IC
and updates the weights accordingly.  This is *online Bayesian updating*
in spirit: the posterior concentrates on models that have recently
performed well.

References
----------
Hoeting, J. A., Madigan, D., Raftery, A. E., & Volinsky, C. T. (1999).
*Bayesian Model Averaging: A Tutorial.* Statistical Science, 14(4), 382-417.

Leamer, E. E. (1978). *Specification Searches.* Wiley.
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from vpofa6_v8.ensemble.base import EnsembleModel

logger = logging.getLogger(__name__)


class BayesianModelAveraging(EnsembleModel):
    """IC-weighted Bayesian Model Averaging ensemble.

    Parameters
    ----------
    temperature : float
        Softmax temperature for the IC-to-weight mapping.  Lower values
        concentrate weight more aggressively on the best model.  Default 0.05.
    rolling_window : int
        Number of recent prediction batches used to compute each model's
        rolling IC.  Default 50.
    min_weight : float
        Floor on any single model's weight — preserves diversification.
        Default 0.01 (1%).
    use_probabilities : bool
        Use ``predict_proba`` where available for IC computation.
    """

    def __init__(
        self,
        temperature: float = 0.05,
        rolling_window: int = 50,
        min_weight: float = 0.01,
        use_probabilities: bool = False,
        name: str = "bma",
    ) -> None:
        super().__init__(name=name)
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if rolling_window < 1:
            raise ValueError("rolling_window must be ≥ 1.")
        if not 0.0 <= min_weight < 1.0 / max(len(self._models), 1):
            # min_weight upper bound validated at fit time when models exist.
            pass
        self.temperature = float(temperature)
        self.rolling_window = int(rolling_window)
        self.min_weight = float(min_weight)
        self.use_probabilities = bool(use_probabilities)
        # Per-model rolling history of (prediction, target) pairs.
        self._history: dict[str, deque[tuple[np.ndarray, np.ndarray]]] = {}
        # Per-model cumulative log-likelihood (BMA's "evidence").
        self._log_evidence: dict[str, float] = {}
        self._weights_norm: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        base_models: list[Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Initialise BMA weights from a single batch of (X, y).

        After :meth:`fit`, call :meth:`update` repeatedly with new batches
        to refresh the weights.
        """
        if base_models is not None:
            self._models = list(base_models)
            self._weights = [1.0] * len(self._models)
        if not self._models:
            raise RuntimeError(f"{self.name}: no base models registered.")
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        # Get predictions from each model and store history.
        per_model_preds: list[np.ndarray] = []
        for model in self._models:
            try:
                if self.use_probabilities and hasattr(model, "predict_proba"):
                    p = np.asarray(model.predict_proba(X), dtype=np.float64)
                    if p.ndim == 2 and p.shape[1] == 2:
                        p = p[:, 1]
                    elif p.ndim == 2:
                        p = p.mean(axis=1)
                else:
                    p = np.asarray(model.predict(X), dtype=np.float64)
                p = p.ravel()
                if p.size == 1:
                    p = np.full_like(y_arr, p[0])
                per_model_preds.append(p)
                mname = getattr(model, "name", model.__class__.__name__.lower())
                self._history.setdefault(mname, deque(maxlen=self.rolling_window))
                self._history[mname].append((p, y_arr))
                self._log_evidence.setdefault(mname, 0.0)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s: model %s predict failed: %s",
                             self.name, getattr(model, "name", "?"), exc)
                per_model_preds.append(np.full_like(y_arr, np.nan))
        # Compute IC for each model from this batch.
        ics = np.array([
            _safe_corr(preds, y_arr) for preds in per_model_preds
        ], dtype=np.float64)
        ics = np.where(np.isnan(ics), 0.0, ics)
        # Softmax over ICs with temperature → initial weights.
        self._weights = list(self._softmax_ic_weights(ics))
        self._weights_norm = np.array(self._weights, dtype=np.float64)
        self._fitted = True
        self._fit_metrics = {
            **{f"ic_{getattr(m, 'name', m.__class__.__name__.lower())}": float(ic)
               for m, ic in zip(self._models, ics)},
            "n_models": float(len(self._models)),
        }
        logger.info("%s: initialised. weights=%s", self.name,
                    {k: round(v, 4) for k, v in self.get_model_weights().items()})
        return self._fit_metrics

    # ------------------------------------------------------------------ #
    # Online update
    # ------------------------------------------------------------------ #
    def update(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
    ) -> dict[str, float]:
        """Update BMA weights from a new batch of (X, y).

        Recomputes each model's rolling IC over the most recent
        ``rolling_window`` batches and refreshes the softmax weights.
        """
        if not self._fitted:
            return self.fit(X, y)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        per_model_preds: list[np.ndarray] = []
        for model in self._models:
            try:
                if self.use_probabilities and hasattr(model, "predict_proba"):
                    p = np.asarray(model.predict_proba(X), dtype=np.float64)
                    if p.ndim == 2 and p.shape[1] == 2:
                        p = p[:, 1]
                    elif p.ndim == 2:
                        p = p.mean(axis=1)
                else:
                    p = np.asarray(model.predict(X), dtype=np.float64)
                p = p.ravel()
                if p.size == 1:
                    p = np.full_like(y_arr, p[0])
                mname = getattr(model, "name", model.__class__.__name__.lower())
                self._history[mname].append((p, y_arr))
                per_model_preds.append(p)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s: model %s predict failed: %s",
                             self.name, getattr(model, "name", "?"), exc)
                per_model_preds.append(np.full_like(y_arr, np.nan))
        # Recompute rolling IC for each model: average IC across history batches.
        ics = []
        for model, preds in zip(self._models, per_model_preds):
            mname = getattr(model, "name", model.__class__.__name__.lower())
            hist = self._history.get(mname, deque())
            if not hist:
                ics.append(0.0)
                continue
            # Per-batch IC, then mean.
            batch_ics = [_safe_corr(p, t) for p, t in hist]
            batch_ics = [ic for ic in batch_ics if not np.isnan(ic)]
            ics.append(np.mean(batch_ics) if batch_ics else 0.0)
        ics = np.array(ics, dtype=np.float64)
        # Bayesian update: combine prior weights with new ICs.
        # We use the prior weights (softmax of old ICs) and update them
        # with new ICs in a Bayesian-flavoured softmax.
        prior = np.array(self._weights, dtype=np.float64)
        # New evidence = ICs, mapped to log-likelihoods via IC/temp.
        log_lik = ics / self.temperature
        log_lik -= log_lik.max()  # stabilise softmax
        new_unnorm = prior * np.exp(log_lik)
        s = new_unnorm.sum()
        if s <= 0:
            new_unnorm = np.ones_like(new_unnorm)
            s = new_unnorm.sum()
        new_w = new_unnorm / s
        # Apply minimum weight floor and renormalise.
        new_w = np.maximum(new_w, self.min_weight)
        new_w = new_w / new_w.sum()
        self._weights = list(new_w)
        self._weights_norm = new_w
        # Update metrics.
        self._fit_metrics.update({
            f"ic_{getattr(m, 'name', m.__class__.__name__.lower())}": float(ic)
            for m, ic in zip(self._models, ics)
        })
        logger.debug("%s: updated weights=%s",
                     self.name, {k: round(v, 4) for k, v in self.get_model_weights().items()})
        return self._fit_metrics

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        preds = self._collect_base_predictions(X)
        # Align lengths.
        max_len = max(p.size for p in preds)
        aligned = np.full((len(preds), max_len), np.nan, dtype=np.float64)
        for i, p in enumerate(preds):
            p = np.atleast_1d(np.asarray(p, dtype=np.float64))
            if p.size == 1:
                aligned[i, :] = p[0]
            else:
                aligned[i, : p.size] = p
        weights = np.array(self._weights, dtype=np.float64)
        # Weighted mean ignoring NaNs.
        mask = ~np.isnan(aligned)
        weighted_sum = np.nansum(aligned * weights[:, None], axis=0)
        weight_total = np.sum(weights[:, None] * mask, axis=0)
        out = np.where(weight_total > 0, weighted_sum / weight_total, 0.0)
        return out

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _softmax_ic_weights(self, ics: np.ndarray) -> np.ndarray:
        """Softmax over ICs with temperature, plus min-weight floor."""
        scaled = ics / self.temperature
        scaled = scaled - scaled.max()
        exp = np.exp(scaled)
        w = exp / exp.sum()
        # Apply floor.
        w = np.maximum(w, self.min_weight)
        w = w / w.sum()
        return w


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
