"""Abstract base class for V8 ensemble models.

Defines the uniform contract that all ensemble variants (stacking,
blending, BMA, voting) implement, so callers can swap ensemble strategies
without changing their training / inference code.
"""
from __future__ import annotations

import abc
import logging
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Duck-typed base-model protocol — anything that predicts works.
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class _BaseModelLike(Protocol):
    """Structural type — any object with a ``predict`` method is acceptable."""

    name: str

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


class EnsembleModel(abc.ABC):
    """Abstract base class for all V8 ensemble models.

    Subclasses must implement :meth:`fit` and :meth:`predict`.  The base
    class provides:

      * ``add_model`` — register a base model with an optional weight.
      * ``get_model_weights`` — return current model → weight mapping.
      * ``predict_with_uncertainty`` — mean & std prediction across base
        models (epistemic uncertainty).
      * Common bookkeeping (logging, fitted state, base-model registry).
    """

    def __init__(self, name: str = "ensemble") -> None:
        self.name: str = name
        self._models: list[Any] = []
        self._weights: list[float] = []
        self._fitted: bool = False
        self._fit_metrics: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Base-model management
    # ------------------------------------------------------------------ #
    def add_model(self, model: Any, weight: float = 1.0) -> "EnsembleModel":
        """Register a base model.

        Parameters
        ----------
        model : Any
            Anything that exposes ``predict(X) -> np.ndarray``.  Either a
            :class:`TimeSeriesModel` instance or a CatBoost / sklearn model
            wrapper.
        weight : float
            Initial weight (used by voting / BMA; ignored by stacking).
        """
        if weight < 0:
            raise ValueError(f"Model weight must be non-negative; got {weight}.")
        # Synthesize a name if missing.
        mname = getattr(model, "name", None) or model.__class__.__name__.lower()
        # Ensure name uniqueness across the ensemble.
        existing_names = {getattr(m, "name", None) or m.__class__.__name__.lower() for m in self._models}
        if mname in existing_names:
            mname = f"{mname}_{len(self._models)}"
        try:
            # Try to set the name back onto the model (TimeSeriesModel supports this).
            setattr(model, "name", mname)
        except Exception:  # noqa: BLE001 — non-writable model is fine
            pass
        self._models.append(model)
        self._weights.append(float(weight))
        logger.debug("%s: added model %s (weight=%.3f)", self.name, mname, weight)
        return self

    def remove_model(self, name: str) -> "EnsembleModel":
        """Remove a base model by name.  No-op if not found."""
        for i, m in enumerate(self._models):
            if (getattr(m, "name", None) or m.__class__.__name__.lower()) == name:
                self._models.pop(i)
                self._weights.pop(i)
                logger.debug("%s: removed model %s", self.name, name)
                return self
        logger.warning("%s: model %s not found — nothing removed.", self.name, name)
        return self

    def get_model_weights(self) -> dict[str, float]:
        """Return ``{model_name: weight}`` for every registered model."""
        out: dict[str, float] = {}
        for m, w in zip(self._models, self._weights):
            name = getattr(m, "name", None) or m.__class__.__name__.lower()
            out[name] = float(w)
        return out

    def set_model_weights(self, weights: dict[str, float]) -> "EnsembleModel":
        """Bulk-update model weights from a name → weight mapping."""
        names_to_idx = {
            (getattr(m, "name", None) or m.__class__.__name__.lower()): i
            for i, m in enumerate(self._models)
        }
        for k, v in weights.items():
            if k in names_to_idx:
                self._weights[names_to_idx[k]] = float(v)
            else:
                logger.warning("%s: weight for unknown model %s ignored.", self.name, k)
        return self

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def n_models(self) -> int:
        return len(self._models)

    @property
    def models(self) -> list[Any]:
        return list(self._models)

    def get_metrics(self) -> dict[str, float]:
        return dict(self._fit_metrics)

    # ------------------------------------------------------------------ #
    # Abstract API
    # ------------------------------------------------------------------ #
    @abc.abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Fit the ensemble.  Subclasses define what fitting means."""
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return ensemble predictions for ``X``."""
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Concrete shared helpers
    # ------------------------------------------------------------------ #
    def predict_with_uncertainty(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean, std)`` of base-model predictions.

        The standard deviation across base-model outputs is a coarse
        measure of *epistemic* (model) uncertainty — useful for risk-aware
        position sizing.

        For ensembles that have not yet been fitted, this just averages the
        registered base models' raw outputs.
        """
        if not self._models:
            raise RuntimeError(f"{self.name}: no base models registered.")
        preds = self._collect_base_predictions(X)
        # preds: list of arrays, one per base model.
        # Align lengths (some models may produce a single scalar).
        max_len = max(p.size for p in preds)
        aligned = np.full((len(preds), max_len), np.nan, dtype=np.float64)
        for i, p in enumerate(preds):
            p = np.atleast_1d(np.asarray(p, dtype=np.float64))
            if p.size == 1:
                aligned[i, :] = p[0]
            else:
                aligned[i, : p.size] = p
        mean = np.nanmean(aligned, axis=0)
        std = np.nanstd(aligned, axis=0, ddof=1) if aligned.shape[0] > 1 else np.zeros_like(mean)
        return mean, std

    def predict_proba_with_uncertainty(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Like :meth:`predict_with_uncertainty` but using ``predict_proba`` when available."""
        preds: list[np.ndarray] = []
        for m in self._models:
            if hasattr(m, "predict_proba"):
                try:
                    p = np.asarray(m.predict_proba(X), dtype=np.float64)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("%s: predict_proba failed for %s — falling back to predict: %s",
                                   self.name, getattr(m, "name", "?"), exc)
                    p = np.asarray(m.predict(X), dtype=np.float64)
            else:
                p = np.asarray(m.predict(X), dtype=np.float64)
            preds.append(p.ravel())
        max_len = max(p.size for p in preds)
        aligned = np.full((len(preds), max_len), np.nan, dtype=np.float64)
        for i, p in enumerate(preds):
            if p.size == 1:
                aligned[i, :] = p[0]
            else:
                aligned[i, : p.size] = p
        mean = np.nanmean(aligned, axis=0)
        std = np.nanstd(aligned, axis=0, ddof=1) if aligned.shape[0] > 1 else np.zeros_like(mean)
        return mean, std

    # ------------------------------------------------------------------ #
    # Internal utilities
    # ------------------------------------------------------------------ #
    def _collect_base_predictions(self, X: pd.DataFrame) -> list[np.ndarray]:
        """Run each base model's ``predict`` and collect outputs."""
        preds: list[np.ndarray] = []
        for m in self._models:
            try:
                p = np.asarray(m.predict(X), dtype=np.float64)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "%s: model %s.predict failed: %s — substituting NaN.",
                    self.name, getattr(m, "name", "?"), exc,
                )
                p = np.array([np.nan], dtype=np.float64)
            preds.append(p)
        return preds

    def _normalize_weights(self, weights: list[float] | np.ndarray | None = None) -> np.ndarray:
        """Return L1-normalised weights that sum to 1."""
        w = np.asarray(self._weights if weights is None else weights, dtype=np.float64)
        if w.sum() <= 0:
            w = np.ones_like(w) / len(w)
        else:
            w = w / w.sum()
        return w

    def _ensure_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.name} is not fitted — call .fit() first.")
        if not self._models:
            raise RuntimeError(f"{self.name} has no base models registered.")

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} name={self.name!r} "
            f"n_models={len(self._models)} fitted={self._fitted}>"
        )
