"""
Feature Engineering Agent.

Responsibilities:
  - Consume raw market data + prior model SHAP importances.
  - Propose new features (transforms, ratios, rolling stats) by evaluating
    each candidate's Information Coefficient (IC) against the label.
  - Prune features whose IC has decayed below threshold.
  - Emit a `FeatureEngineeringProposal` for the Strategy Generation agent.

The actual feature *materialization* is performed by the Feature Store
(built by another agent); this agent only proposes the schema.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class FeatureEngineeringProposal:
    """Output of the Feature Engineering agent."""

    add_features: list[str] = field(default_factory=list)
    remove_features: list[str] = field(default_factory=list)
    transform_pipelines: dict[str, list[str]] = field(default_factory=dict)
    ic_scores: dict[str, float] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "add_features": self.add_features,
            "remove_features": self.remove_features,
            "transform_pipelines": self.transform_pipelines,
            "ic_scores": self.ic_scores,
            "rationale": self.rationale,
        }


class FeatureEngineeringAgent(BaseAgent):
    """
    Ranks features by IC + SHAP, proposes schema deltas.

    Inputs (via inbound messages):
        - message_type="raw_market_data", content={"df": pd.DataFrame, "label": str}
        - message_type="shap_importances", content={"importances": dict[str,float]}
    Outputs:
        - message_type="feature_proposal", content=proposal.to_dict()
    """

    def __init__(self, name: str = "feature_engineering", config: Any = None,
                 ic_threshold: float = 0.02, min_ic_for_add: float = 0.03,
                 max_features: int = 200) -> None:
        super().__init__(name=name, config=config)
        self.ic_threshold: float = ic_threshold
        self.min_ic_for_add: float = min_ic_for_add
        self.max_features: int = max_features
        self._last_shap: dict[str, float] = {}

    # ── core IC computation ────────────────────────────────────────────────
    @staticmethod
    def information_coefficient(feature: pd.Series, label: pd.Series,
                                method: str = "spearman") -> float:
        """Rank IC — robust to outliers, standard in quant practice."""
        if len(feature) != len(label) or len(feature) < 30:
            return 0.0
        try:
            if method == "spearman":
                return float(feature.rank(pct=True).corr(label.rank(pct=True),
                                                          method="spearman"))
            return float(feature.corr(label, method=method))
        except Exception:
            return 0.0

    def _rank_features(self, df: pd.DataFrame, label_col: str) -> dict[str, float]:
        """Return {feature: ic} for every numeric column != label_col."""
        if label_col not in df.columns:
            return {}
        label = df[label_col]
        ics: dict[str, float] = {}
        for col in df.columns:
            if col == label_col or col in ("timestamp", "ts", "symbol"):
                continue
            s = df[col]
            if not np.issubdtype(s.dtype, np.number):
                continue
            ics[col] = self.information_coefficient(s, label)
        # Sort by absolute IC descending
        return dict(sorted(ics.items(), key=lambda kv: abs(kv[1]), reverse=True))

    def _candidate_transforms(self, base_col: str) -> list[tuple[str, pd.Series]]:
        """Generate transform candidates from a base column (lazy-evaluated later)."""
        # Placeholder names — actual values computed by the Feature Store.
        return [
            (f"{base_col}_zscore", pd.Series(dtype="float64")),
            (f"{base_col}_pct_change_5", pd.Series(dtype="float64")),
            (f"{base_col}_rolling_mean_20", pd.Series(dtype="float64")),
            (f"{base_col}_rolling_std_20", pd.Series(dtype="float64")),
        ]

    def process(self) -> Optional[AgentMessage]:
        """Drain the inbox; if we have raw data + shap, emit a proposal."""
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        raw_df: Optional[pd.DataFrame] = None
        label_col: Optional[str] = None
        new_shap: dict[str, float] = {}

        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "raw_market_data":
                raw_df = msg.content.get("df")
                label_col = msg.content.get("label", "label_fwd_ret_1")
            elif msg.message_type == "shap_importances":
                new_shap = msg.content.get("importances", {})

        if new_shap:
            self._last_shap.update(new_shap)

        if raw_df is None or label_col is None:
            self.state = AgentState.WAITING
            return None

        ics = self._rank_features(raw_df, label_col)

        # Add features: high IC + (optionally) high prior SHAP
        add = [f for f, ic in ics.items()
               if abs(ic) >= self.min_ic_for_add][: self.max_features]
        # Prune: low absolute IC
        remove = [f for f, ic in ics.items() if abs(ic) < self.ic_threshold]
        # Transform pipelines: top 10 features get a zscore transform proposal
        top = [f for f, _ in list(ics.items())[:10]]
        transforms = {f: ["zscore", "winsorize"] for f in top}

        # Rationale string — for the audit log / XAI explainer.
        rationale_parts = [
            f"ranked {len(ics)} features by IC",
            f"top IC={list(ics.values())[0]:.4f}" if ics else "no IC available",
            f"add {len(add)}, prune {len(remove)}",
        ]
        if self._last_shap:
            top_shap = sorted(self._last_shap.items(), key=lambda kv: kv[1], reverse=True)[:3]
            rationale_parts.append(
                "prior SHAP top: " + ", ".join(f"{k}={v:.3f}" for k, v in top_shap)
            )

        proposal = FeatureEngineeringProposal(
            add_features=add,
            remove_features=remove,
            transform_pipelines=transforms,
            ic_scores=ics,
            rationale="; ".join(rationale_parts),
        )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="strategy_generation",
            message_type="feature_proposal",
            content={"proposal": proposal.to_dict()},
        )
        self.outbox.put_nowait(out)
        return out
