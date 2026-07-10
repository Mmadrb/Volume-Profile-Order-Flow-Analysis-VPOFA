"""
Explainer Factory — picks the best XAI method for a given model.

Auto-detection rules:
  - Tree-based model (XGBoost / LightGBM / CatBoost / sklearn tree) → TreeSHAP.
  - PyTorch / TensorFlow NN → DeepSHAP.
  - Other → LIME (model-agnostic).
"""
from __future__ import annotations

import logging
from typing import Any, Union

import pandas as pd

from vpofa6_v8.xai.explanation_types import DecisionExplanation
from vpofa6_v8.xai.lime_explainer import LimeExplainer
from vpofa6_v8.xai.shap_explainer import ShapExplainer

logger = logging.getLogger(__name__)


class ExplainerFactory:
    """
    Create the best explainer for a model.

    Usage:
        factory = ExplainerFactory()
        explainer = factory.create(model, background_data, method="shap")
        local = explainer.explain_local(X)
    """

    # Class-name sniffing table for auto-detection.
    TREE_MODEL_PREFIXES: tuple[str, ...] = (
        "XGB", "LGBM", "LGB", "CatBoost", "RandomForest", "GradientBoosting",
        "DecisionTree", "ExtraTrees", "HistGradientBoosting",
    )
    DEEP_MODEL_PREFIXES: tuple[str, ...] = (
        "torch", "nn.Module", "Sequential", "keras", "tensorflow", "tf.",
    )

    @classmethod
    def _is_tree_model(cls, model: Any) -> bool:
        cls_name = type(model).__name__
        module = type(model).__module__ or ""
        if any(cls_name.startswith(p) for p in cls.TREE_MODEL_PREFIXES):
            return True
        if "xgboost" in module or "lightgbm" in module or "catboost" in module:
            return True
        # shap.TreeExplainer requires one of: __sklearn_tags__ / predict_proba /
        # get_booster / etc. Sniff via hasattr.
        if hasattr(model, "get_booster") or hasattr(model, "_Booster"):
            return True
        if hasattr(model, "feature_importances_") and hasattr(model, "estimators_"):
            return True
        return False

    @classmethod
    def _is_deep_model(cls, model: Any) -> bool:
        cls_name = type(model).__name__
        module = type(model).__module__ or ""
        if "torch" in module or "tensorflow" in module or "keras" in module:
            return True
        return any(p in cls_name for p in ("Sequential", "Module", "Model"))

    @classmethod
    def auto_detect_method(cls, model: Any) -> str:
        """Pick 'tree', 'deep', or 'lime' based on model class."""
        if cls._is_tree_model(model):
            return "tree"
        if cls._is_deep_model(model):
            return "deep"
        return "lime"

    def create(self, model: Any, background_data: pd.DataFrame,
               method: str = "auto",
               **kwargs: Any) -> Union[ShapExplainer, LimeExplainer]:
        """
        Args:
            model: trained model.
            background_data: reference DataFrame used by SHAP / LIME for stats.
            method: "auto" | "shap" | "shap_tree" | "shap_kernel" |
                     "shap_deep" | "shap_gradient" | "lime".
            **kwargs: forwarded to the chosen explainer.
        """
        method = method.lower()
        if method == "auto":
            method = self.auto_detect_method(model)

        if method == "lime":
            return LimeExplainer(model, background_data, **kwargs)
        if method in ("shap", "shap_tree"):
            return ShapExplainer(model, background_data, method="tree", **kwargs)
        if method in ("shap_kernel", "kernel"):
            return ShapExplainer(model, background_data, method="kernel", **kwargs)
        if method in ("shap_deep", "deep"):
            return ShapExplainer(model, background_data, method="deep", **kwargs)
        if method in ("shap_gradient", "gradient"):
            return ShapExplainer(model, background_data, method="gradient", **kwargs)
        raise ValueError(f"unknown explainer method: {method}")


__all__ = ["ExplainerFactory"]
