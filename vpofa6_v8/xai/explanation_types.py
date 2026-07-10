"""
Shared XAI data structures.

These dataclasses are returned by every explainer so downstream consumers
(MLOps, audit log, model card generator) can rely on a stable contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DecisionExplanation:
    """
    Per-row explanation of a single model prediction.

    Attributes:
        prediction: the model's prediction for this row.
        base_value: the expected prediction (mean over the background dataset).
        feature_contributions: {feature_name: SHAP value} (signed).
        top_features: list of (feature, contribution, direction) tuples,
                      sorted by |contribution| descending. `direction` is one
                      of "positive", "negative", "neutral".
    """

    prediction: float
    base_value: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    top_features: list[tuple[str, float, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "base_value": self.base_value,
            "feature_contributions": self.feature_contributions,
            "top_features": [
                {"feature": f, "contribution": c, "direction": d}
                for f, c, d in self.top_features
            ],
        }


@dataclass
class GlobalExplanation:
    """
    Model-wide explanation: feature importance + interaction effects.

    Attributes:
        feature_importance: {feature: mean |SHAP value|} across the dataset.
        interaction_effects: {(feature_a, feature_b): SHAP interaction value}.
        summary_plot_data: raw SHAP values per row, per feature — ready for
                            plotting with shap.summary_plot().
    """

    feature_importance: dict[str, float] = field(default_factory=dict)
    interaction_effects: dict[tuple[str, str], float] = field(default_factory=dict)
    summary_plot_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_importance": self.feature_importance,
            "interaction_effects": [
                {"features": list(k), "value": v}
                for k, v in self.interaction_effects.items()
            ],
            "summary_plot_data": self.summary_plot_data,
        }


__all__ = ["DecisionExplanation", "GlobalExplanation"]
