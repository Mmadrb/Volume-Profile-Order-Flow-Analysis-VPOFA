"""
Model Selection Agent.

Responsibilities:
  - Receive trained models with their validation metrics.
  - Apply champion/challenger promotion gates.
  - Consider IC, Sharpe, max DD, training time, inference latency.
  - Emit a champion + ensemble recipe (stacking weights).

This agent is the application-layer driver of the Model Registry's
`ChampionChallengerManager` (see vpofa6_v8.model_registry.champion_challenger).
It does NOT perform the actual promotion; it recommends it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class ModelSelectionDecision:
    """Output of the Model Selection agent."""

    champion_model_id: Optional[str] = None
    challenger_model_id: Optional[str] = None
    promote_challenger: bool = False
    ensemble_recipe: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    metrics_table: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion_model_id": self.champion_model_id,
            "challenger_model_id": self.challenger_model_id,
            "promote_challenger": self.promote_challenger,
            "ensemble_recipe": self.ensemble_recipe,
            "rationale": self.rationale,
            "metrics_table": self.metrics_table,
        }


class ModelSelectionAgent(BaseAgent):
    """
    Picks champion + builds ensemble recipe.

    Inputs:
        - message_type="trained_models",
            content={"models": [{"model_id": str, "metrics": dict, "latency_ms": float,
                                 "training_time_s": float}, ...]}
    Outputs:
        - message_type="model_selection", content=decision.to_dict()
    """

    def __init__(self, name: str = "model_selection", config: Any = None,
                 min_oos_ic: float = 0.04,
                 min_oos_sharpe: float = 0.8,
                 max_drawdown: float = 0.15,
                 max_inference_latency_ms: float = 100.0,
                 max_training_time_hours: float = 8.0,
                 ensemble_top_k: int = 3,
                 ensemble_weights_method: str = "ic") -> None:
        super().__init__(name=name, config=config)
        self.min_oos_ic: float = min_oos_ic
        self.min_oos_sharpe: float = min_oos_sharpe
        self.max_drawdown: float = max_drawdown
        self.max_inference_latency_ms: float = max_inference_latency_ms
        self.max_training_time_hours: float = max_training_time_hours
        self.ensemble_top_k: int = ensemble_top_k
        self.ensemble_weights_method: str = ensemble_weights_method

    # ── gate logic ─────────────────────────────────────────────────────────
    def _passes_gates(self, model: dict[str, Any]) -> tuple[bool, str]:
        m = model.get("metrics", {})
        ic = float(m.get("avg_ic", 0.0))
        sharpe = float(m.get("sharpe", 0.0))
        max_dd = abs(float(m.get("max_drawdown", 0.0)))
        latency = float(model.get("latency_ms", 0.0))
        train_time = float(model.get("training_time_s", 0.0)) / 3600.0

        if ic < self.min_oos_ic:
            return False, f"IC {ic:.4f} < {self.min_oos_ic}"
        if sharpe < self.min_oos_sharpe:
            return False, f"Sharpe {sharpe:.2f} < {self.min_oos_sharpe}"
        if max_dd > self.max_drawdown:
            return False, f"max DD {max_dd:.2%} > {self.max_drawdown:.2%}"
        if latency > self.max_inference_latency_ms:
            return False, f"latency {latency:.1f}ms > {self.max_inference_latency_ms}"
        if train_time > self.max_training_time_hours:
            return False, (
                f"training time {train_time:.2f}h > {self.max_training_time_hours}h"
            )
        return True, "PASS"

    def _score(self, model: dict[str, Any]) -> float:
        """Composite scalar score for ranking (higher = better)."""
        m = model.get("metrics", {})
        ic = float(m.get("avg_ic", 0.0))
        sharpe = float(m.get("sharpe", 0.0))
        max_dd = abs(float(m.get("max_drawdown", 1.0))) + 1e-6
        # Penalize latency slightly (ms).
        latency = float(model.get("latency_ms", 50.0))
        return ic * 5.0 + sharpe * 0.5 - 0.1 * max_dd - 0.001 * latency

    def _ensemble_weights(self, models: list[dict[str, Any]]) -> dict[str, float]:
        """Compute ensemble weights via the configured method."""
        if not models:
            return {}
        if self.ensemble_weights_method == "equal":
            w = 1.0 / len(models)
            return {m["model_id"]: w for m in models}
        if self.ensemble_weights_method == "ic":
            ics = {m["model_id"]: max(float(m.get("metrics", {}).get("avg_ic", 0.0)), 1e-6)
                   for m in models}
            total = sum(ics.values())
            return {k: v / total for k, v in ics.items()}
        if self.ensemble_weights_method == "sharpe":
            shp = {m["model_id"]: max(float(m.get("metrics", {}).get("sharpe", 0.0)), 1e-6)
                   for m in models}
            total = sum(shp.values())
            return {k: v / total for k, v in shp.items()}
        # Fallback: equal
        w = 1.0 / len(models)
        return {m["model_id"]: w for m in models}

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        models: list[dict[str, Any]] = []
        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "trained_models":
                models = msg.content.get("models", [])

        if not models:
            self.state = AgentState.WAITING
            return None

        # Build metrics table + gate check
        table: list[dict[str, Any]] = []
        passing: list[dict[str, Any]] = []
        for m in models:
            ok, reason = self._passes_gates(m)
            row = {
                "model_id": m.get("model_id"),
                "ic": m.get("metrics", {}).get("avg_ic"),
                "sharpe": m.get("metrics", {}).get("sharpe"),
                "max_dd": m.get("metrics", {}).get("max_drawdown"),
                "latency_ms": m.get("latency_ms"),
                "gate": "PASS" if ok else "FAIL",
                "gate_reason": reason,
            }
            table.append(row)
            if ok:
                passing.append(m)

        if not passing:
            self.state = AgentState.IDLE
            out = AgentMessage(
                sender=self.name, recipient="orchestrator",
                message_type="model_selection",
                content=ModelSelectionDecision(
                    rationale="no models passed promotion gates",
                    metrics_table=table,
                ).to_dict(),
            )
            self.outbox.put_nowait(out)
            return out

        # Rank by composite score
        passing.sort(key=self._score, reverse=True)
        champion = passing[0]
        challenger = passing[1] if len(passing) > 1 else None

        # Promote challenger only if it strictly beats champion by score margin
        promote = False
        rationale = f"champion={champion['model_id']}"
        if challenger is not None:
            margin = self._score(challenger) - self._score(champion)
            if margin > 0.02:
                promote = True
                rationale += (
                    f"; challenger={challenger['model_id']} beats by "
                    f"{margin:.4f} — recommend promotion"
                )
            else:
                rationale += (
                    f"; challenger={challenger['model_id']} within margin "
                    f"({margin:.4f}) — keep champion"
                )

        # Ensemble: top-K passing models
        top_k = passing[: self.ensemble_top_k]
        weights = self._ensemble_weights(top_k)
        ensemble_recipe = {
            "method": "stacking" if len(top_k) > 1 else "single",
            "members": list(weights.keys()),
            "weights": weights,
        }

        decision = ModelSelectionDecision(
            champion_model_id=champion["model_id"],
            challenger_model_id=challenger["model_id"] if challenger else None,
            promote_challenger=promote,
            ensemble_recipe=ensemble_recipe,
            rationale=rationale,
            metrics_table=table,
        )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="risk_management",
            message_type="model_selection",
            content=decision.to_dict(),
        )
        self.outbox.put_nowait(out)
        return out
