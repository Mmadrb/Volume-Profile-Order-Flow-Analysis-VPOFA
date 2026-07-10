"""Blending ensemble — holdout-based meta-learner.

Blending is the simpler cousin of stacking: instead of K-fold OOF
predictions, the training data is split *once* into a train set (used to
fit base models) and a holdout set (used to generate meta-features for the
meta-learner).  This is faster than stacking at the cost of using less
data to train both layers.

The Netflix Prize popularised this approach; it's a strong baseline when
K-fold cross-validation is expensive (e.g., for large deep-learning models).

Reference
---------
https://www.netflixprize.com/assets/GrandPrize2009_BPC_BigChaos.pdf (Netflix)
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split

from vpofa6_v8.ensemble.base import EnsembleModel

logger = logging.getLogger(__name__)

try:
    from catboost import CatBoostRegressor, CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    CATBOOST_AVAILABLE = False


_META_LEARNERS = {
    "ridge": Ridge,
    "lasso": Lasso,
    "elasticnet": ElasticNet,
}


class BlendingEnsemble(EnsembleModel):
    """Holdout-based blending ensemble.

    Parameters
    ----------
    meta_model : str
        ``"ridge"`` | ``"lasso"`` | ``"elasticnet"`` | ``"catboost"``.
    holdout_ratio : float
        Fraction of training data to use as the holdout (default 0.2).
    use_probabilities : bool
        Whether to use ``predict_proba`` (when available) for meta-features.
    task : str
        ``"regression"`` (default) or ``"classification"``.
    """

    def __init__(
        self,
        meta_model: str = "ridge",
        holdout_ratio: float = 0.2,
        use_probabilities: bool = False,
        task: str = "regression",
        name: str = "blending",
        random_state: int = 42,
        meta_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name)
        if meta_model not in (*_META_LEARNERS.keys(), "catboost"):
            raise ValueError(
                f"Unknown meta_model '{meta_model}'. Valid: "
                f"{sorted(_META_LEARNERS.keys()) + ['catboost']}"
            )
        if meta_model == "catboost" and not CATBOOST_AVAILABLE:
            logger.warning("catboost not installed — falling back to 'ridge'.")
            meta_model = "ridge"
        if not 0.05 < holdout_ratio < 0.5:
            raise ValueError(f"holdout_ratio must be in (0.05, 0.5); got {holdout_ratio}.")
        self.meta_model_name = meta_model
        self.holdout_ratio = float(holdout_ratio)
        self.use_probabilities = bool(use_probabilities)
        self.task = task
        self.random_state = random_state
        self.meta_kwargs = dict(meta_kwargs or {})
        self._meta_learner: Any = None
        self._holdout_predictions: np.ndarray | None = None
        self._holdout_target: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Meta-learner construction
    # ------------------------------------------------------------------ #
    def _build_meta_learner(self) -> Any:
        if self.meta_model_name == "catboost":
            kwargs = dict(self.meta_kwargs)
            kwargs.setdefault("iterations", 500)
            kwargs.setdefault("depth", 4)
            kwargs.setdefault("learning_rate", 0.05)
            kwargs.setdefault("verbose", False)
            kwargs.setdefault("random_seed", self.random_state)
            return CatBoostClassifier(**kwargs) if self.task == "classification" else CatBoostRegressor(**kwargs)
        cls = _META_LEARNERS[self.meta_model_name]
        kwargs = dict(self.meta_kwargs)
        kwargs.setdefault("alpha", 1.0)
        kwargs.setdefault("random_state", self.random_state)
        if self.meta_model_name == "elasticnet":
            kwargs.setdefault("l1_ratio", 0.5)
        return cls(**kwargs)

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        base_models: list[Any] | None = None,
        sample_weight: np.ndarray | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        if base_models is not None:
            self._models = list(base_models)
            self._weights = [1.0] * len(self._models)
        if not self._models:
            raise RuntimeError(f"{self.name}: no base models registered.")
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(X)
        m = len(self._models)
        # Stratify-by-default for classification; for time-series we use
        # a sequential tail holdout to avoid leakage.
        if kwargs.get("sequential_holdout", True):
            split_idx = int(n * (1.0 - self.holdout_ratio))
            X_tr, X_hold = X.iloc[:split_idx], X.iloc[split_idx:]
            y_tr, y_hold = y_arr[:split_idx], y_arr[split_idx:]
            sw_tr = None if sample_weight is None else sample_weight[:split_idx]
            sw_hold = None if sample_weight is None else sample_weight[split_idx:]
        else:
            X_tr, X_hold, y_tr, y_hold, sw_tr, sw_hold = self._random_split(
                X, y_arr, sample_weight,
            )
        logger.info(
            "%s: fitting %d base models — train=%d, holdout=%d (meta=%s).",
            self.name, m, len(X_tr), len(X_hold), self.meta_model_name,
        )
        # Train base models on the train split.
        for model in self._models:
            try:
                self._fit_one(model, X_tr, y_tr, None)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "%s: base model %s.fit failed: %s",
                    self.name, getattr(model, "name", "?"), exc,
                )
        # Generate holdout predictions → meta-features.
        holdout_mat = np.full((len(X_hold), m), np.nan, dtype=np.float64)
        for j, model in enumerate(self._models):
            try:
                if self.use_probabilities and hasattr(model, "predict_proba"):
                    preds = np.asarray(model.predict_proba(X_hold), dtype=np.float64)
                    if preds.ndim == 2 and preds.shape[1] == 2:
                        preds = preds[:, 1]
                    elif preds.ndim == 2:
                        preds = preds.mean(axis=1)
                else:
                    preds = np.asarray(model.predict(X_hold), dtype=np.float64)
                holdout_mat[:, j] = preds.ravel()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "%s: model %s holdout predict failed: %s",
                    self.name, getattr(model, "name", "?"), exc,
                )
        # Drop NaN rows.
        valid = ~np.isnan(holdout_mat).any(axis=1)
        if valid.sum() < max(2 * m, 10):
            raise RuntimeError(
                f"{self.name}: too few valid holdout rows ({valid.sum()})."
            )
        X_meta = holdout_mat[valid]
        y_meta = y_hold[valid]
        sw_meta = None if sw_hold is None else sw_hold[valid]
        # Fit meta-learner.
        self._meta_learner = self._build_meta_learner()
        fit_kwargs: dict[str, Any] = {}
        if sw_meta is not None and self.meta_model_name == "catboost":
            fit_kwargs["sample_weight"] = sw_meta
        try:
            if self.meta_model_name == "catboost":
                df_meta = pd.DataFrame(X_meta, columns=[f"m{i}" for i in range(m)])
                self._meta_learner.fit(df_meta, y_meta, **fit_kwargs)
            else:
                self._meta_learner.fit(X_meta, y_meta, **fit_kwargs)
        except TypeError:
            self._meta_learner.fit(X_meta, y_meta)
        self._holdout_predictions = X_meta
        self._holdout_target = y_meta
        # Refit base models on the FULL training set.
        for model in self._models:
            try:
                self._fit_one(model, X, y_arr, None)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "%s: refit-on-full failed for %s: %s",
                    self.name, getattr(model, "name", "?"), exc,
                )
        # Weights = meta-learner coefficients (for interpretability).
        try:
            if hasattr(self._meta_learner, "coef_"):
                self._weights = list(np.asarray(self._meta_learner.coef_, dtype=np.float64).ravel())
            elif hasattr(self._meta_learner, "feature_importances_"):
                self._weights = list(np.asarray(self._meta_learner.feature_importances_, dtype=np.float64))
        except Exception:  # noqa: BLE001
            pass
        meta_pred = self._meta_predict(X_meta)
        self._fit_metrics = {
            "holdout_ic": float(_safe_corr(meta_pred, y_meta)),
            "holdout_mse": float(np.mean((meta_pred - y_meta) ** 2)),
            "holdout_sharpe": float(_sharpe(np.sign(meta_pred) * y_meta)),
            "n_holdout_samples": float(valid.sum()),
            "n_base_models": float(m),
        }
        self._fitted = True
        logger.info("%s: fit complete. metrics=%s", self.name, self._fit_metrics)
        return self._fit_metrics

    def _random_split(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sw: np.ndarray | None,
    ) -> tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        indices = np.arange(len(X))
        idx_tr, idx_hold = train_test_split(
            indices, test_size=self.holdout_ratio, random_state=self.random_state,
        )
        if hasattr(X, "iloc"):
            X_tr, X_hold = X.iloc[idx_tr], X.iloc[idx_hold]
        else:
            X_tr, X_hold = X[idx_tr], X[idx_hold]
        y_tr, y_hold = y[idx_tr], y[idx_hold]
        sw_tr = None if sw is None else sw[idx_tr]
        sw_hold = None if sw is None else sw[idx_hold]
        return X_tr, X_hold, y_tr, y_hold, sw_tr, sw_hold

    # ------------------------------------------------------------------ #
    # Per-model fit helper — handles both TimeSeriesModel and sklearn APIs
    # ------------------------------------------------------------------ #
    def _fit_one(
        self,
        model: Any,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        X_val: pd.DataFrame | None,
    ) -> Any:
        """Fit ``model`` on the training split, dispatching to the right API.

        Returns the fitted model (usually ``model`` itself) or ``None`` if
        no fit was performed.
        """
        if not hasattr(model, "fit"):
            return None
        target_col = getattr(model, "_target_col", None) or getattr(
            getattr(model, "config", None), "target_col", None
        )
        is_ts_model = target_col is not None or hasattr(model, "_build_sequences")
        if is_ts_model:
            try:
                model.fit(X_tr, X_val)
            except TypeError:
                model.fit(X_tr)
            return model
        try:
            model.fit(X_tr, y_tr)
        except TypeError:
            model.fit(X_tr)
        return model

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        P = self._base_matrix(X)
        return self._meta_predict(P)

    def _base_matrix(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        m = len(self._models)
        P = np.full((n, m), np.nan, dtype=np.float64)
        for j, model in enumerate(self._models):
            try:
                if self.use_probabilities and hasattr(model, "predict_proba"):
                    preds = np.asarray(model.predict_proba(X), dtype=np.float64)
                    if preds.ndim == 2 and preds.shape[1] == 2:
                        preds = preds[:, 1]
                    elif preds.ndim == 2:
                        preds = preds.mean(axis=1)
                else:
                    preds = np.asarray(model.predict(X), dtype=np.float64)
                P[:, j] = preds.ravel()
            except Exception as exc:  # noqa: BLE001
                logger.error("%s: predict failed for %s: %s", self.name,
                             getattr(model, "name", "?"), exc)
        col_mean = np.nanmean(P, axis=0)
        for j in range(m):
            mask = np.isnan(P[:, j])
            P[mask, j] = col_mean[j] if not np.isnan(col_mean[j]) else 0.0
        return P

    def _meta_predict(self, P: np.ndarray) -> np.ndarray:
        if self.meta_model_name == "catboost":
            df = pd.DataFrame(P, columns=[f"m{i}" for i in range(P.shape[1])])
            return np.asarray(self._meta_learner.predict(df), dtype=np.float64).ravel()
        return np.asarray(self._meta_learner.predict(P), dtype=np.float64).ravel()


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


def _sharpe(returns: np.ndarray, annualization: float = 252.0) -> float:
    r = np.asarray(returns, dtype=np.float64).ravel()
    if r.size < 2:
        return 0.0
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(mu / sd * np.sqrt(annualization))
