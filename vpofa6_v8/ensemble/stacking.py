"""Stacking ensemble — K-fold out-of-fold meta-learner.

Implements the classic Wolpert (1992) stacking procedure:

  1. Split the training data into K folds.
  2. For each base model, train on K-1 folds and predict on the held-out
     fold.  Concatenate the K out-of-fold (OOF) predictions to form a
     new ``(N, M)`` design matrix where each column is one base model's
     OOF predictions.
  3. Train a meta-learner (Ridge / Lasso / ElasticNet / CatBoost) on the
     OOF matrix → the target.  This meta-learner learns how to
     *combine* the base models' outputs.

At inference time, each base model (now retrained on the full training
set, or simply the K-fold-trained copies) predicts on the test set, and
the meta-learner combines those predictions.

Why OOF?  Training the meta-learner on the *same* predictions the base
models were trained on would leak the target — OOF predictions give an
honest estimate of base-model quality on unseen data, which is what the
meta-learner needs to learn the optimal combination.

References
----------
Wolpert, D. H. (1992). *Stacked generalization.* Neural Networks, 5(2), 241-259.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, TimeSeriesSplit

from vpofa6_v8.ensemble.base import EnsembleModel

logger = logging.getLogger(__name__)

# Optional CatBoost meta-learner.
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


class StackingEnsemble(EnsembleModel):
    """K-fold stacking with a linear (or CatBoost) meta-learner.

    Parameters
    ----------
    meta_model : str
        ``"ridge"`` | ``"lasso"`` | ``"elasticnet"`` | ``"catboost"``.
    cv_folds : int
        Number of cross-validation folds.  Default 5.
    use_probabilities : bool
        If ``True``, use ``predict_proba`` (where available) for OOF
        features instead of ``predict``.  Useful for classification.
    cv_scheme : str
        ``"kfold"`` (random shuffle) or ``"timeseries"`` (TimeSeriesSplit,
        no future leakage).  Default ``"timeseries"`` for trading safety.
    task : str
        ``"regression"`` (default) or ``"classification"``.  Selects the
        meta-learner class for ``catboost``.
    """

    def __init__(
        self,
        meta_model: str = "ridge",
        cv_folds: int = 5,
        use_probabilities: bool = False,
        cv_scheme: str = "timeseries",
        task: str = "regression",
        name: str = "stacking",
        random_state: int = 42,
        meta_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name)
        if meta_model not in (*_META_LEARNERS.keys(), "catboost"):
            raise ValueError(
                f"Unknown meta_model '{meta_model}'. "
                f"Valid: {sorted(_META_LEARNERS.keys()) + ['catboost']}"
            )
        if meta_model == "catboost" and not CATBOOST_AVAILABLE:
            logger.warning(
                "catboost not installed — falling back to 'ridge' meta-learner."
            )
            meta_model = "ridge"
        self.meta_model_name = meta_model
        self.cv_folds = int(cv_folds)
        self.use_probabilities = bool(use_probabilities)
        self.cv_scheme = cv_scheme
        self.task = task
        self.random_state = random_state
        self.meta_kwargs = dict(meta_kwargs or {})
        self._meta_learner: Any = None
        self._oof_predictions: np.ndarray | None = None  # (N, M)
        self._oof_target: np.ndarray | None = None
        # Stored base-model state for refit-on-full at the end of fit.
        self._refitted: bool = False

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
            if self.task == "classification":
                return CatBoostClassifier(**kwargs)
            return CatBoostRegressor(**kwargs)
        cls = _META_LEARNERS[self.meta_model_name]
        kwargs = dict(self.meta_kwargs)
        kwargs.setdefault("alpha", 1.0)
        kwargs.setdefault("random_state", self.random_state)
        if self.meta_model_name == "elasticnet":
            kwargs.setdefault("l1_ratio", 0.5)
        return cls(**kwargs)

    # ------------------------------------------------------------------ #
    # CV splitter
    # ------------------------------------------------------------------ #
    def _make_splitter(self, n_samples: int):
        if self.cv_scheme == "kfold":
            return KFold(
                n_splits=self.cv_folds, shuffle=True, random_state=self.random_state,
            )
        if self.cv_scheme == "timeseries":
            n_splits = min(self.cv_folds, max(2, n_samples - 1))
            return TimeSeriesSplit(n_splits=n_splits)
        raise ValueError(f"Unknown cv_scheme: {self.cv_scheme}")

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
        """Fit the stacking ensemble.

        Parameters
        ----------
        X, y : training data.  ``X`` may include the target column.
        base_models : list, optional
            If provided, replaces the currently registered base models.
        sample_weight : optional per-sample weights for the meta-learner.
        """
        if base_models is not None:
            self._models = list(base_models)
            self._weights = [1.0] * len(self._models)
        if not self._models:
            raise RuntimeError(f"{self.name}: no base models registered.")
        # Ensure target column isn't double-counted as a feature.
        # Heuristic: callers can pass the full DataFrame including the target;
        # the base models themselves are responsible for picking features.
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(X)
        m = len(self._models)
        logger.info(
            "%s: fitting %d base models × %d folds on %d samples (meta=%s).",
            self.name, m, self.cv_folds, n, self.meta_model_name,
        )
        # Allocate OOF prediction matrix.
        oof = np.full((n, m), np.nan, dtype=np.float64)
        splitter = self._make_splitter(n)
        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X)):
            X_tr = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
            X_val = X.iloc[val_idx] if hasattr(X, "iloc") else X[val_idx]
            y_tr = y_arr[train_idx]
            for j, model in enumerate(self._models):
                # Clone the model so we don't overwrite state.  Models that
                # implement ``__copy__`` / ``get_params`` (sklearn-style) can
                # be deep-cloned; otherwise we fall back to a fresh fit and
                # restore from backup at the end.
                cloned = self._clone_model(model)
                try:
                    cloned = self._fit_one(cloned, X_tr, y_tr, X_val)
                    if cloned is None:
                        continue
                    # Build OOF predictions.
                    if self.use_probabilities and hasattr(cloned, "predict_proba"):
                        preds = np.asarray(cloned.predict_proba(X_val), dtype=np.float64)
                        # Use the "positive class" probability for binary tasks.
                        if preds.ndim == 2 and preds.shape[1] == 2:
                            preds = preds[:, 1]
                        elif preds.ndim == 2:
                            preds = preds.mean(axis=1)
                    else:
                        preds = np.asarray(cloned.predict(X_val), dtype=np.float64)
                    oof[val_idx, j] = preds.ravel()
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "%s: model %s failed on fold %d: %s — filling OOF with NaN.",
                        self.name, getattr(model, "name", "?"), fold_idx, exc,
                    )
        # Drop rows where any model produced NaN.
        valid_mask = ~np.isnan(oof).any(axis=1)
        if valid_mask.sum() < max(2 * m, 10):
            raise RuntimeError(
                f"{self.name}: too few valid OOF rows ({valid_mask.sum()}). "
                "Check base models — they may be failing on all folds."
            )
        oof_v = oof[valid_mask]
        y_v = y_arr[valid_mask]
        sw_v = None if sample_weight is None else np.asarray(sample_weight)[valid_mask]
        # Fit the meta-learner.
        self._meta_learner = self._build_meta_learner()
        fit_kwargs: dict[str, Any] = {}
        if sw_v is not None and self.meta_model_name == "catboost":
            fit_kwargs["sample_weight"] = sw_v
        try:
            if self.meta_model_name == "catboost":
                cat_X = pd.DataFrame(oof_v, columns=[f"m{i}" for i in range(m)])
                self._meta_learner.fit(cat_X, y_v, **fit_kwargs)
            else:
                self._meta_learner.fit(oof_v, y_v, **fit_kwargs)
        except TypeError:
            # Some learners don't accept sample_weight — retry without.
            self._meta_learner.fit(oof_v, y_v)
        # Store OOF for diagnostics.
        self._oof_predictions = oof_v
        self._oof_target = y_v
        # Now refit every base model on the FULL training set so they're
        # ready for production inference.  Wrap in try/except per model so
        # a single failure doesn't kill the whole ensemble.
        X_full = X if hasattr(X, "iloc") else pd.DataFrame(X)
        for model in self._models:
            try:
                refit = self._fit_one(model, X_full, y_arr, None)
                if refit is not None:
                    self._refitted = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "%s: refit-on-full failed for %s: %s — using fold-trained state.",
                    self.name, getattr(model, "name", "?"), exc,
                )
        # Meta-learner coefficients become the ensemble's "weights" for
        # interpretability (not used for prediction — the meta-learner
        # itself is used for prediction).
        try:
            if hasattr(self._meta_learner, "coef_"):
                coefs = np.asarray(self._meta_learner.coef_, dtype=np.float64).ravel()
                self._weights = list(coefs)
            elif hasattr(self._meta_learner, "feature_importances_"):
                fi = np.asarray(self._meta_learner.feature_importances_, dtype=np.float64)
                self._weights = list(fi)
        except Exception:  # noqa: BLE001
            pass
        # Metrics on the OOF set.
        meta_pred = self._meta_predict(oof_v)
        self._fit_metrics = {
            "oof_ic": float(_safe_corr(meta_pred, y_v)),
            "oof_mse": float(np.mean((meta_pred - y_v) ** 2)),
            "oof_sharpe": float(_sharpe(np.sign(meta_pred) * y_v)),
            "n_oof_samples": float(valid_mask.sum()),
            "n_base_models": float(m),
        }
        self._fitted = True
        logger.info("%s: fit complete. metrics=%s", self.name, self._fit_metrics)
        return self._fit_metrics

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
        no fit was performed.  Two signatures are supported:

          1. ``TimeSeriesModel``-style: ``model.fit(train_df, val_df=None)``
             — the model pulls targets from a ``target_col`` inside the
             DataFrame.
          2. ``sklearn``-style: ``model.fit(X, y)`` — explicit X and y.
        """
        if not hasattr(model, "fit"):
            return None
        # Heuristic: TimeSeriesModel subclasses store a ``config`` attribute
        # with a ``target_col`` field (or the model itself has one).
        target_col = getattr(model, "_target_col", None) or getattr(
            getattr(model, "config", None), "target_col", None
        )
        is_ts_model = target_col is not None or hasattr(model, "_build_sequences")
        if is_ts_model:
            # TimeSeriesModel-style: pass DataFrame only.
            try:
                model.fit(X_tr, X_val)
            except TypeError:
                # Some TSMs only accept (train_df,).
                model.fit(X_tr)
            return model
        # sklearn-style — pass y explicitly.
        try:
            model.fit(X_tr, y_tr)
        except TypeError:
            # Maybe the model ignores y (e.g., it pulls target from X).
            model.fit(X_tr)
        return model

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        # Get each base model's predictions.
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
        # Replace NaNs with column means (best-effort).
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

    # ------------------------------------------------------------------ #
    # Cloning
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clone_model(model: Any) -> Any:
        """Best-effort clone of a base model.

        For sklearn-style models we use ``sklearn.base.clone``.  For V8
        :class:`TimeSeriesModel` instances we instantiate a fresh copy
        with the same config.  As a last resort we return the model itself
        — this risks contamination between folds, so we log a warning.
        """
        try:
            from sklearn.base import clone as sk_clone
            return sk_clone(model)
        except Exception:  # noqa: BLE001
            pass
        # Try the dataclass-config reconstruction pattern for V8 models.
        cfg = getattr(model, "config", None)
        cls = type(model)
        if cfg is not None:
            try:
                return cls(config=cfg, name=getattr(model, "name", cls.__name__.lower()),
                           device=getattr(model, "device", "auto"))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not clone %s (%s) — using same instance across folds (risk of contamination).",
                    cls.__name__, exc,
                )
        return model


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
