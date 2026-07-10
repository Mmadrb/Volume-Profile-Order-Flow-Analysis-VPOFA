"""
SHAP explainer wrapper.

Lazy-imports `shap` so this module is importable without shap installed.

Supported methods:
  - "tree":     TreeExplainer — fast, exact for tree models (XGBoost, LightGBM,
                CatBoost, sklearn trees).
  - "kernel":   KernelExplainer — model-agnostic, slow.
  - "deep":     DeepExplainer — for PyTorch / TF NN.
  - "gradient": GradientExplainer — for differentiable models.

If the requested method is incompatible with the model, the wrapper falls
back to KernelExplainer with a logged warning.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.xai.explanation_types import DecisionExplanation, GlobalExplanation

logger = logging.getLogger(__name__)

# Lazy
shap = None
_HAS_SHAP: Optional[bool] = None


def _ensure_shap():
    global shap, _HAS_SHAP
    if _HAS_SHAP is None:
        try:
            import shap as _shap  # type: ignore
            shap = _shap
            _HAS_SHAP = True
        except Exception:
            shap = None
            _HAS_SHAP = False
    if not _HAS_SHAP:
        raise ImportError(
            "shap is required for SHAP explanations. Install with: pip install shap"
        )
    return shap


class ShapExplainer:
    """
    Wraps `shap.Explainer` with a uniform API.

    Args:
        model: the trained model (any sklearn / xgboost / lightgbm / catboost / torch NN).
        background_data: pd.DataFrame of background samples (used by Kernel / Tree).
        method: "tree" | "kernel" | "deep" | "gradient".
    """

    def __init__(self, model: Any, background_data: pd.DataFrame,
                 method: str = "tree",
                 n_background_samples: int = 100) -> None:
        self.model: Any = model
        self.method: str = method.lower()
        if len(background_data) > n_background_samples:
            # Subsample for speed (SHAP recommends ~100 background rows).
            background_data = background_data.sample(
                n_background_samples, random_state=0,
            )
        self.background: pd.DataFrame = background_data
        self._explainer: Any = None
        self._feature_names: list[str] = list(background_data.columns)

    # ── lazy build ─────────────────────────────────────────────────────────
    def _build(self):
        if self._explainer is not None:
            return self._explainer
        shap_mod = _ensure_shap()
        try:
            if self.method == "tree":
                self._explainer = shap_mod.TreeExplainer(self.model)
            elif self.method == "kernel":
                self._explainer = shap_mod.KernelExplainer(
                    self._predict_fn, self.background,
                )
            elif self.method == "deep":
                self._explainer = shap_mod.DeepExplainer(
                    self.model, self.background.values,
                )
            elif self.method == "gradient":
                self._explainer = shap_mod.GradientExplainer(
                    self.model, self.background.values,
                )
            else:
                raise ValueError(f"unknown SHAP method: {self.method}")
        except Exception as exc:
            logger.warning(
                "SHAP method %s failed (%s); falling back to KernelExplainer",
                self.method, exc,
            )
            self.method = "kernel"
            self._explainer = shap_mod.KernelExplainer(
                self._predict_fn, self.background,
            )
        return self._explainer

    def _predict_fn(self, X: Any) -> np.ndarray:
        """Predict wrapper — handles DataFrame, ndarray, and list inputs."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self._feature_names)
        preds = self.model.predict(X)
        arr = np.asarray(preds).reshape(-1)
        return arr

    # ── global ─────────────────────────────────────────────────────────────
    def explain_global(self, X: pd.DataFrame) -> dict[str, float]:
        """
        Mean |SHAP| per feature — global feature importance.

        Returns {feature_name: float} sorted descending.
        """
        explainer = self._build()
        try:
            shap_values = explainer.shap_values(X, check_additivity=False) \
                if self.method == "tree" else explainer.shap_values(X)
        except TypeError:
            shap_values = explainer.shap_values(X)

        # shap_values can be a list (multi-class) or ndarray
        sv = shap_values
        if isinstance(sv, list):
            # Pick the first class (binary classification) or aggregate.
            sv = sv[0] if len(sv) == 1 else np.mean(np.abs(sv), axis=0)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            # Multi-class or multi-output — average over the last axis.
            sv = np.abs(sv).mean(axis=-1)

        mean_abs = np.abs(sv).mean(axis=0)
        importance = {
            self._feature_names[i]: float(mean_abs[i])
            for i in range(min(len(self._feature_names), len(mean_abs)))
        }
        return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))

    # ── local ──────────────────────────────────────────────────────────────
    def explain_local(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row SHAP values — DataFrame indexed like X, columns = features."""
        explainer = self._build()
        try:
            shap_values = explainer.shap_values(X, check_additivity=False) \
                if self.method == "tree" else explainer.shap_values(X)
        except TypeError:
            shap_values = explainer.shap_values(X)
        sv = shap_values
        if isinstance(sv, list):
            sv = sv[0] if len(sv) == 1 else np.mean(np.abs(sv), axis=0)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv.mean(axis=-1)
        return pd.DataFrame(sv, columns=self._feature_names, index=X.index)

    # ── single-decision ────────────────────────────────────────────────────
    def explain_decision(self, X: pd.Series) -> DecisionExplanation:
        """
        Explain one prediction: top-5 contributing features + direction.

        Args:
            X: a single row (pd.Series) with feature names as index.
        """
        X_df = X.to_frame().T if isinstance(X, pd.Series) else pd.DataFrame([X])
        explainer = self._build()
        try:
            pred = float(np.asarray(self._predict_fn(X_df)).flatten()[0])
        except Exception:
            pred = float("nan")
        # Base value = mean prediction over background
        try:
            base = float(np.mean(self._predict_fn(self.background)))
        except Exception:
            base = 0.0

        local_df = self.explain_local(X_df)
        if local_df.empty:
            return DecisionExplanation(prediction=pred, base_value=base)
        contributions = local_df.iloc[0].to_dict()
        sorted_feats = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top = []
        for feat, val in sorted_feats[:5]:
            direction = "positive" if val > 0 else ("negative" if val < 0 else "neutral")
            top.append((feat, float(val), direction))
        return DecisionExplanation(
            prediction=pred,
            base_value=base,
            feature_contributions={k: float(v) for k, v in contributions.items()},
            top_features=top,
        )


__all__ = ["ShapExplainer"]
