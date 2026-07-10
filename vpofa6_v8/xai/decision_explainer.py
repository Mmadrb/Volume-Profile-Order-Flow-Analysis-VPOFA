"""
Decision Explainer — turns SHAP/LIME contributions into human-readable
trade-decision narratives.

Used by:
  - The Monitoring agent (alert messages).
  - The Model Card generator (deployment notes).
  - The orchestrator audit log.

Format supported: text, markdown, json.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.xai.explainer_factory import ExplainerFactory
from vpofa6_v8.xai.explanation_types import DecisionExplanation

logger = logging.getLogger(__name__)


@dataclass
class TradeDecisionExplanation:
    """Full explanation of one trade signal."""

    signal: str  # "BUY" | "SELL" | "HOLD"
    symbol: Optional[str]
    confidence: float
    prediction: float
    base_value: float
    top_drivers: list[dict[str, Any]]  # [{feature, contribution, direction, value, sigma} ...]
    narrative: str = ""
    explainer_method: str = "shap"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "symbol": self.symbol,
            "confidence": self.confidence,
            "prediction": self.prediction,
            "base_value": self.base_value,
            "top_drivers": self.top_drivers,
            "narrative": self.narrative,
            "explainer_method": self.explainer_method,
            "metadata": self.metadata,
        }


class DecisionExplainer:
    """
    Wraps an ExplainerFactory + model and produces trade-decision narratives.

    Usage:
        dec = DecisionExplainer(model=champion_model, background_data=train_df)
        explanation = dec.explain_trade_decision(signal="BUY", features=row)
        print(dec.format_explanation(explanation, format="markdown"))
    """

    def __init__(self, model: Any, background_data: pd.DataFrame,
                 method: str = "auto",
                 signal_threshold: float = 0.0,
                 feature_stats: Optional[dict[str, dict[str, float]]] = None) -> None:
        self.model: Any = model
        self.background: pd.DataFrame = background_data
        self.explainer: Any = ExplainerFactory().create(
            model, background_data, method=method,
        )
        self.signal_threshold: float = signal_threshold
        # feature_stats: optional {feature: {"mean":..., "std":...}} for sigma calc.
        self.feature_stats: dict[str, dict[str, float]] = feature_stats or {}
        if not self.feature_stats and not background_data.empty:
            for col in background_data.columns:
                if pd.api.types.is_numeric_dtype(background_data[col]):
                    self.feature_stats[col] = {
                        "mean": float(background_data[col].mean()),
                        "std": float(background_data[col].std()) or 1e-6,
                    }

    # ── core ───────────────────────────────────────────────────────────────
    def explain_trade_decision(self, signal: str,
                                 model: Optional[Any] = None,
                                 features: Optional[pd.Series] = None,
                                 symbol: Optional[str] = None) -> TradeDecisionExplanation:
        """
        Build a `TradeDecisionExplanation` for one decision.

        Args:
            signal: "BUY" | "SELL" | "HOLD".
            model: override the model (defaults to the constructor's model).
            features: pd.Series of feature values for this decision.
            symbol: optional symbol name.
        """
        if features is None:
            return TradeDecisionExplanation(
                signal=signal, symbol=symbol, confidence=0.0,
                prediction=0.0, base_value=0.0, top_drivers=[],
                narrative="No features provided — cannot explain.",
                explainer_method=type(self.explainer).__name__,
            )

        m = model or self.model
        if m is not self.model:
            # Rebuild explainer for the new model.
            self.explainer = ExplainerFactory().create(m, self.background)
        decision: DecisionExplanation = self.explainer.explain_decision(features)

        drivers: list[dict[str, Any]] = []
        for feat, contrib, direction in decision.top_features:
            value = float(features.get(feat, 0.0)) if hasattr(features, "get") else float(features[feat]) if feat in features.index else 0.0
            stats = self.feature_stats.get(feat, {})
            mean = stats.get("mean", 0.0)
            std = stats.get("std", 1.0) or 1.0
            sigma = (value - mean) / std
            drivers.append({
                "feature": feat,
                "contribution": contrib,
                "direction": direction,
                "value": value,
                "mean": mean,
                "std": std,
                "sigma": sigma,
            })

        confidence = min(1.0, abs(decision.prediction - decision.base_value) /
                         max(abs(decision.base_value) + 1e-6, 1e-6))

        narrative = self._build_narrative(signal, decision, drivers, symbol)
        return TradeDecisionExplanation(
            signal=signal, symbol=symbol, confidence=confidence,
            prediction=decision.prediction, base_value=decision.base_value,
            top_drivers=drivers, narrative=narrative,
            explainer_method=type(self.explainer).__name__,
        )

    # ── narrative ──────────────────────────────────────────────────────────
    def _build_narrative(self, signal: str, decision: DecisionExplanation,
                          drivers: list[dict[str, Any]],
                          symbol: Optional[str]) -> str:
        symbol_str = f" {symbol}" if symbol else ""
        parts: list[str] = [f"{signal}{symbol_str} signal generated"]
        if not drivers:
            parts.append(" (no contributing features identified).")
            return "".join(parts)
        parts.append(" because")
        clauses: list[str] = []
        for d in drivers[:3]:
            feat = d["feature"]
            contrib = d["contribution"]
            sigma = d["sigma"]
            sign = "+" if contrib >= 0 else "-"
            sigma_clause = (
                f" was {abs(sigma):.1f}σ {'above' if sigma > 0 else 'below'} normal"
                if abs(sigma) >= 0.5 else " was near its typical value"
            )
            clauses.append(
                f"feature {feat}{sigma_clause} (SHAP {sign}{abs(contrib):.3f})"
            )
        if len(clauses) == 1:
            parts.append(" " + clauses[0] + ".")
        elif len(clauses) == 2:
            parts.append(" " + clauses[0] + " and" + clauses[1] + ".")
        else:
            parts.append(" " + ", ".join(clauses[:-1]) + ", and" + clauses[-1] + ".")
        parts.append(
            f" Base value (mean prediction) was {decision.base_value:.4f}; "
            f"this prediction is {decision.prediction:.4f}."
        )
        return "".join(parts)

    # ── formatters ─────────────────────────────────────────────────────────
    @staticmethod
    def format_explanation(explanation: TradeDecisionExplanation,
                            format: str = "text") -> str:
        """Render an explanation as text, markdown, or JSON."""
        fmt = format.lower()
        if fmt == "json":
            return json.dumps(explanation.to_dict(), indent=2, default=str)
        if fmt == "markdown":
            d = explanation.to_dict()
            lines = [
                f"## Trade Decision: **{d['signal']}**" + (f" ({d['symbol']}）" if d.get("symbol") else ""),
                "",
                f"**Confidence:** {d['confidence']:.1%}",
                f"**Prediction:** {d['prediction']:.4f}  |  **Base value:** {d['base_value']:.4f}",
                "",
                "### Top drivers",
                "",
                "| Feature | Value | σ from mean | SHAP contribution | Direction |",
                "|---------|-------|-------------|-------------------|-----------|",
            ]
            for drv in d["top_drivers"]:
                lines.append(
                    f"| {drv['feature']} | {drv['value']:.4g} | "
                    f"{drv['sigma']:+.2f} | {drv['contribution']:+.4f} | "
                    f"{drv['direction']} |"
                )
            lines.append("")
            lines.append(f"_{d['narrative']}_")
            return "\n".join(lines)
        # text (default)
        return explanation.narrative


__all__ = ["DecisionExplainer", "TradeDecisionExplanation"]
