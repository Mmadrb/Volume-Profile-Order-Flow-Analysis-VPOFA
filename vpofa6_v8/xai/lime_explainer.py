"""
LIME explainer wrapper.

Lazy-imports `lime` so this module is importable without lime installed.

LIME (Local Interpretable Model-agnostic Explanations) explains individual
predictions by fitting a sparse linear model on perturbed samples around
the instance of interest.

Reference: Ribeiro et al. (2016), "Why Should I Trust You?: Explaining the
Predictions of Any Classifier".
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.xai.explanation_types import DecisionExplanation

logger = logging.getLogger(__name__)

lime_tabular = None
_HAS_LIME: Optional[bool] = None


def _ensure_lime():
    global lime_tabular, _HAS_LIME
    if _HAS_LIME is None:
        try:
            from lime import lime_tabular as _lt  # type: ignore
            lime_tabular = _lt
            _HAS_LIME = True
        except Exception:
            lime_tabular = None
            _HAS_LIME = False
    if not _HAS_LIME:
        raise ImportError(
            "lime is required for LIME explanations. Install with: pip install lime"
        )
    return lime_tabular


class LimeExplainer:
    """
    Wraps `lime.lime_tabular.LimeTabularExplainer` with a uniform API.

    Args:
        model: trained model with a `predict` or `predict_proba` method.
        training_data: pd.DataFrame used to compute LIME's statistics.
        mode: "classification" | "regression".
        predict_fn: optional override; otherwise we infer from the model.
    """

    def __init__(self, model: Any, training_data: pd.DataFrame,
                 mode: str = "regression",
                 feature_names: Optional[list[str]] = None,
                 discretize_continuous: bool = False,
                 random_state: int = 42,
                 predict_fn: Any = None) -> None:
        self.model: Any = model
        self.mode: str = mode
        self.training_data: pd.DataFrame = training_data
        self.feature_names: list[str] = feature_names or list(training_data.columns)
        self.discretize_continuous: bool = discretize_continuous
        self.random_state: int = random_state
        self._predict_fn: Any = predict_fn
        self._explainer: Any = None

    def _build(self):
        if self._explainer is not None:
            return self._explainer
        lime_mod = _ensure_lime()
        self._explainer = lime_mod.LimeTabularExplainer(
            training_data=self.training_data.values,
            feature_names=self.feature_names,
            mode=self.mode,
            discretize_continuous=self.discretize_continuous,
            random_state=self.random_state,
        )
        return self._explainer

    def _get_predict_fn(self):
        if self._predict_fn is not None:
            return self._predict_fn
        if hasattr(self.model, "predict_proba"):
            return lambda X: self.model.predict_proba(
                X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names)
            )
        if hasattr(self.model, "predict"):
            return lambda X: np.asarray(
                self.model.predict(
                    X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names)
                )
            ).reshape(-1)
        raise ValueError("model has neither predict nor predict_proba")

    # ── local explanation ──────────────────────────────────────────────────
    def explain_local(self, X: pd.Series, num_features: int = 10,
                       labels: Optional[list[int]] = None) -> dict[str, float]:
        """
        Returns {feature_name: weight} for a single instance.

        Weights are the signed coefficients of LIME's local linear model.
        """
        explainer = self._build()
        predict_fn = self._get_predict_fn()
        x_arr = X.values if isinstance(X, pd.Series) else np.asarray(X).flatten()
        explanation = explainer.explain_instance(
            x_arr,
            predict_fn,
            num_features=num_features,
            labels=labels or [0],
        )
        # `as_list()` returns tuples of (rule_str, weight); we strip the rule.
        return {feat: float(weight) for feat, weight in explanation.as_list()}

    # ── single decision ────────────────────────────────────────────────────
    def explain_decision(self, X: pd.Series, num_features: int = 10) -> DecisionExplanation:
        """Returns a `DecisionExplanation` for the single row X."""
        contributions = self.explain_local(X, num_features=num_features)
        try:
            pred = float(np.asarray(self.model.predict(
                X.to_frame().T if isinstance(X, pd.Series) else pd.DataFrame([X])
            )).flatten()[0])
        except Exception:
            pred = float("nan")
        try:
            base = float(np.mean(np.asarray(self.model.predict(
                self.training_data
            )).flatten()))
        except Exception:
            base = 0.0

        sorted_feats = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top = []
        for feat, val in sorted_feats[:5]:
            direction = "positive" if val > 0 else ("negative" if val < 0 else "neutral")
            top.append((feat, float(val), direction))
        return DecisionExplanation(
            prediction=pred,
            base_value=base,
            feature_contributions=contributions,
            top_features=top,
        )


__all__ = ["LimeExplainer"]
