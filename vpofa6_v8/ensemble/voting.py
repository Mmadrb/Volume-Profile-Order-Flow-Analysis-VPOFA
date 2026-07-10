"""Voting ensemble — hard / soft majority voting.

The simplest ensemble strategy: collect each base model's prediction and
combine them via:

  * **Hard voting** (classification) — return the modal class across
    models.  Ties broken randomly.
  * **Soft voting** (classification or regression) — weighted average of
    the models' probability outputs (classification) or their direct
    predictions (regression).

Weights can be set in four ways via :meth:`set_weights_from_metrics`:

  * ``"equal"`` — 1/N for each model.
  * ``"ic"`` — proportional to ``softmax(IC / temperature)``.
  * ``"sharpe"`` — proportional to ``softmax(Sharpe / temperature)``.
  * ``"brier"`` — proportional to ``softmax(-Brier / temperature)``
    (lower Brier = higher weight).

Voting is fast (no meta-learner training) and a strong baseline when
base models are diverse but uncorrelated.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from vpofa6_v8.ensemble.base import EnsembleModel

logger = logging.getLogger(__name__)


_VALID_METRICS = {"equal", "ic", "sharpe", "brier"}


class VotingEnsemble(EnsembleModel):
    """Hard / soft voting ensemble.

    Parameters
    ----------
    voting : str
        ``"hard"`` (majority class) or ``"soft"`` (weighted average of
        probabilities / predictions).  Default ``"soft"``.
    weights_method : str
        How to set weights — ``"equal"`` | ``"ic"`` | ``"sharpe"`` | ``"brier"``.
    temperature : float
        Softmax temperature for metric-derived weights.  Default 0.05.
    task : str
        ``"regression"`` or ``"classification"``.
    """

    def __init__(
        self,
        voting: str = "soft",
        weights_method: str = "equal",
        temperature: float = 0.05,
        task: str = "regression",
        name: str = "voting",
        random_state: int = 42,
    ) -> None:
        super().__init__(name=name)
        if voting not in ("hard", "soft"):
            raise ValueError(f"voting must be 'hard' or 'soft'; got '{voting}'.")
        if weights_method not in _VALID_METRICS:
            raise ValueError(
                f"weights_method '{weights_method}' invalid. "
                f"Valid: {sorted(_VALID_METRICS)}"
            )
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.voting = voting
        self.weights_method = weights_method
        self.temperature = float(temperature)
        self.task = task
        self.random_state = int(random_state)

    # ------------------------------------------------------------------ #
    # Fit — for voting this is essentially a no-op; weights are derived
    # from metrics the caller supplies via set_weights_from_metrics.
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        base_models: list[Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        if base_models is not None:
            self._models = list(base_models)
            self._weights = [1.0] * len(self._models)
        if not self._models:
            raise RuntimeError(f"{self.name}: no base models registered.")
        # Fit each base model on the supplied data.  Dispatch to the right
        # API (TimeSeriesModel-style vs sklearn-style).
        y_arr = None if y is None else np.asarray(y, dtype=np.float64).ravel()
        for model in self._models:
            try:
                self._fit_one(model, X, y_arr)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "%s: base model %s.fit failed: %s",
                    self.name, getattr(model, "name", "?"), exc,
                )
        # If metrics were provided in kwargs, derive weights from them.
        metrics = kwargs.get("metrics")
        if metrics is not None:
            self.set_weights_from_metrics(metrics)
        # If y is provided, compute simple equal-weight ensemble IC.
        if y_arr is not None:
            preds = self._collect_base_predictions(X)
            aligned = self._align_predictions(preds)
            weights = np.array(self._weights, dtype=np.float64)
            weights = weights / weights.sum()
            ens = (aligned * weights[:, None]).sum(axis=0)
            self._fit_metrics = {
                "ensemble_ic": float(_safe_corr(ens, y_arr)),
                "n_models": float(len(self._models)),
            }
        else:
            self._fit_metrics = {"n_models": float(len(self._models))}
        self._fitted = True
        logger.info("%s: ready. weights=%s", self.name,
                    {k: round(v, 4) for k, v in self.get_model_weights().items()})
        return self._fit_metrics

    # ------------------------------------------------------------------ #
    # Per-model fit helper — handles both TimeSeriesModel and sklearn APIs
    # ------------------------------------------------------------------ #
    def _fit_one(
        self,
        model: Any,
        X: pd.DataFrame,
        y: np.ndarray | None,
    ) -> Any:
        """Fit ``model`` on the training data, dispatching to the right API."""
        if not hasattr(model, "fit"):
            return None
        target_col = getattr(model, "_target_col", None) or getattr(
            getattr(model, "config", None), "target_col", None
        )
        is_ts_model = target_col is not None or hasattr(model, "_build_sequences")
        if is_ts_model:
            try:
                model.fit(X)
            except Exception:  # noqa: BLE001
                pass
            return model
        if y is not None:
            try:
                model.fit(X, y)
            except TypeError:
                model.fit(X)
        else:
            model.fit(X)
        return model

    # ------------------------------------------------------------------ #
    # Weight management
    # ------------------------------------------------------------------ #
    def set_weights_from_metrics(
        self,
        metrics: dict[str, dict[str, float]],
    ) -> "VotingEnsemble":
        """Update model weights from a per-model metric dict.

        Parameters
        ----------
        metrics : dict[str, dict[str, float]]
            ``{model_name: {"ic": 0.05, "sharpe": 1.2, "brier": 0.18, ...}}``
            The metric used to derive weights is chosen by
            ``self.weights_method``.  Models not present in ``metrics``
            keep their current weight.
        """
        if self.weights_method == "equal":
            self._weights = [1.0] * len(self._models)
            return self
        # Extract the chosen metric for each model.
        metric_key = self.weights_method
        # For "brier" we want to MINIMISE the metric (lower is better).
        minimize = metric_key == "brier"
        names_vals: list[tuple[str, float]] = []
        for model in self._models:
            mname = getattr(model, "name", model.__class__.__name__.lower())
            vals = metrics.get(mname, {})
            v = float(vals.get(metric_key, 0.0))
            names_vals.append((mname, v))
        raw = np.array([v for _, v in names_vals], dtype=np.float64)
        if minimize:
            raw = -raw
        # Softmax with temperature.
        scaled = raw / self.temperature
        scaled = scaled - scaled.max()
        exp = np.exp(scaled)
        w = exp / exp.sum()
        # Apply weights.
        for i, model in enumerate(self._models):
            pass
        self._weights = list(w)
        logger.info("%s: weights updated from %s metrics: %s",
                    self.name, metric_key,
                    {n: round(float(wv), 4) for (n, _), wv in zip(names_vals, w)})
        return self

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        preds = self._collect_base_predictions(X)
        aligned = self._align_predictions(preds)  # (M, N)
        weights = np.array(self._weights, dtype=np.float64)
        weights = weights / max(weights.sum(), 1e-12)
        if self.voting == "hard":
            # Majority vote — round each prediction to a class then take
            # the weighted mode.
            return self._weighted_mode(aligned, weights)
        # Soft voting — weighted average.
        # Use nan-aware weighting.
        mask = ~np.isnan(aligned)
        weighted_sum = np.nansum(aligned * weights[:, None], axis=0)
        weight_total = np.sum(weights[:, None] * mask, axis=0)
        out = np.where(weight_total > 0, weighted_sum / weight_total, 0.0)
        return out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Soft-vote over each base model's ``predict_proba`` output."""
        self._ensure_fitted()
        if self.voting == "hard":
            raise NotImplementedError(
                "predict_proba not supported for hard voting — use predict()."
            )
        # Collect probability outputs.
        probs: list[np.ndarray] = []
        for m in self._models:
            if not hasattr(m, "predict_proba"):
                raise NotImplementedError(
                    f"Model {getattr(m, 'name', '?')} does not implement predict_proba."
                )
            try:
                p = np.asarray(m.predict_proba(X), dtype=np.float64)
                probs.append(p)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s: predict_proba failed for %s: %s",
                             self.name, getattr(m, "name", "?"), exc)
                probs.append(np.full_like(np.zeros((len(X), 2)), np.nan))
        weights = np.array(self._weights, dtype=np.float64)
        weights = weights / max(weights.sum(), 1e-12)
        # Assume all probs have the same shape (N, K).
        K = probs[0].shape[1] if probs and probs[0].ndim == 2 else 2
        stacked = np.stack([
            p if (p.ndim == 2 and p.shape[1] == K) else np.repeat(p.reshape(-1, 1), K, axis=1)
            for p in probs
        ], axis=0)  # (M, N, K)
        weights_b = weights[:, None, None]
        out = np.nansum(stacked * weights_b, axis=0)  # (N, K)
        # Renormalise rows.
        row_sums = out.sum(axis=1, keepdims=True)
        out = np.where(row_sums > 0, out / row_sums, 1.0 / K)
        return out

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _align_predictions(self, preds: list[np.ndarray]) -> np.ndarray:
        """Align variable-length predictions to a (M, N) matrix."""
        max_len = max(p.size for p in preds)
        aligned = np.full((len(preds), max_len), np.nan, dtype=np.float64)
        for i, p in enumerate(preds):
            p = np.atleast_1d(np.asarray(p, dtype=np.float64))
            if p.size == 1:
                aligned[i, :] = p[0]
            else:
                aligned[i, : p.size] = p
        return aligned

    def _weighted_mode(self, aligned: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Per-column weighted mode of base-model class predictions."""
        n = aligned.shape[1]
        out = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        for col in range(n):
            col_vals = aligned[:, col]
            mask = ~np.isnan(col_vals)
            if not mask.any():
                out[col] = 0.0
                continue
            classes = np.unique(col_vals[mask])
            best_score = -np.inf
            best_cls: float = float(classes[0])
            for cls in classes:
                score = float(weights[mask][col_vals[mask] == cls].sum())
                if score > best_score or (
                    abs(score - best_score) < 1e-12 and rng.random() < 0.5
                ):
                    best_score = score
                    best_cls = float(cls)
            out[col] = best_cls
        return out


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
