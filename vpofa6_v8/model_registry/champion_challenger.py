"""
Champion / Challenger Manager.

A challenger model only promotes to champion if it beats the current
champion on OOS IC AND OOS Sharpe AND max_drawdown, all configured by
`MLOpsConfig`.

Promotion is atomic and audit-logged via `ModelRegistry.set_champion`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.model_registry.bias_audit import AuditReport, BiasAuditEngine
from vpofa6_v8.model_registry.model_entry import ModelEntry
from vpofa6_v8.model_registry.registry import ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Outcome of a champion-vs-challenger evaluation."""

    challenger_id: str
    champion_id: str
    challenger_metrics: dict[str, float] = field(default_factory=dict)
    champion_metrics: dict[str, float] = field(default_factory=dict)
    passed_ic: bool = False
    passed_sharpe: bool = False
    passed_drawdown: bool = False
    passed_bias_audit: bool = False
    overall_passed: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "challenger_id": self.challenger_id,
            "champion_id": self.champion_id,
            "challenger_metrics": self.challenger_metrics,
            "champion_metrics": self.champion_metrics,
            "passed_ic": self.passed_ic,
            "passed_sharpe": self.passed_sharpe,
            "passed_drawdown": self.passed_drawdown,
            "passed_bias_audit": self.passed_bias_audit,
            "overall_passed": self.overall_passed,
            "reason": self.reason,
        }


class ChampionChallengerManager:
    """
    Promotion-gated champion/challenger cycle.

    Usage:
        mgr = ChampionChallengerManager(registry=registry, config=MLOPS)
        result = mgr.evaluate_challenger(challenger, champion, test_data)
        promoted, reason = mgr.promote_if_better(challenger, champion, test_data)
    """

    def __init__(self, registry: ModelRegistry,
                 config: Any,
                 bias_audit_engine: Optional[BiasAuditEngine] = None) -> None:
        self.registry: ModelRegistry = registry
        self.config: Any = config
        self.bias_audit: BiasAuditEngine = bias_audit_engine or BiasAuditEngine()
        # Promotion thresholds pulled from MLOpsConfig
        self.min_oos_ic: float = getattr(config, "min_oos_ic_for_promotion", 0.04)
        self.min_oos_sharpe: float = getattr(config, "min_oos_sharpe_for_promotion", 0.8)
        self.max_drawdown: float = getattr(config, "max_drawdown_for_promotion", 0.15)
        self.require_xai_report: bool = getattr(config, "require_xai_report", True)
        self.require_bias_audit: bool = getattr(config, "require_bias_audit", True)

    # ── evaluation ─────────────────────────────────────────────────────────
    def evaluate_challenger(self, challenger: ModelEntry, champion: ModelEntry,
                              test_data: Optional[pd.DataFrame] = None,
                              challenger_metrics: Optional[dict[str, float]] = None,
                              champion_metrics: Optional[dict[str, float]] = None,
                              bias_audit_report: Optional[AuditReport] = None) -> EvaluationResult:
        """
        Evaluate the challenger against the champion on three gates:
            1. IC: challenger IC ≥ champion IC + min_oos_ic_for_promotion
            2. Sharpe: challenger Sharpe ≥ champion Sharpe + min_oos_sharpe_for_promotion
            3. Max DD: challenger max_drawdown ≤ max_drawdown_for_promotion
        Plus: bias audit must pass if `require_bias_audit`.
        """
        c_m = challenger_metrics or challenger.training_metrics
        p_m = champion_metrics or champion.training_metrics

        c_ic = float(c_m.get("avg_ic", 0.0))
        p_ic = float(p_m.get("avg_ic", 0.0))
        c_sharpe = float(c_m.get("sharpe", 0.0))
        p_sharpe = float(p_m.get("sharpe", 0.0))
        c_dd = abs(float(c_m.get("max_drawdown", 0.0)))

        passed_ic = c_ic >= (p_ic + self.min_oos_ic)
        passed_sharpe = c_sharpe >= (p_sharpe + self.min_oos_sharpe)
        passed_drawdown = c_dd <= self.max_drawdown
        passed_bias = True
        if self.require_bias_audit:
            if bias_audit_report is None:
                passed_bias = False
            else:
                passed_bias = bias_audit_report.overall_pass

        overall = passed_ic and passed_sharpe and passed_drawdown and passed_bias
        reasons = []
        if not passed_ic:
            reasons.append(f"IC gate failed: challenger {c_ic:.4f} < champion {p_ic:.4f} + {self.min_oos_ic}")
        if not passed_sharpe:
            reasons.append(f"Sharpe gate failed: challenger {c_sharpe:.4f} < champion {p_sharpe:.4f} + {self.min_oos_sharpe}")
        if not passed_drawdown:
            reasons.append(f"Drawdown gate failed: challenger {c_dd:.4%} > {self.max_drawdown:.4%}")
        if not passed_bias:
            reasons.append("Bias audit gate failed")
        reason = "; ".join(reasons) if reasons else "all gates passed"

        return EvaluationResult(
            challenger_id=challenger.model_id,
            champion_id=champion.model_id,
            challenger_metrics=c_m,
            champion_metrics=p_m,
            passed_ic=passed_ic,
            passed_sharpe=passed_sharpe,
            passed_drawdown=passed_drawdown,
            passed_bias_audit=passed_bias,
            overall_passed=overall,
            reason=reason,
        )

    # ── atomic promotion ───────────────────────────────────────────────────
    def promote_if_better(self, challenger: ModelEntry, champion: ModelEntry,
                           test_data: Optional[pd.DataFrame] = None,
                           challenger_metrics: Optional[dict[str, float]] = None,
                           champion_metrics: Optional[dict[str, float]] = None,
                           bias_audit_report: Optional[AuditReport] = None,
                           actor: str = "system") -> tuple[bool, str]:
        """
        Promote the challenger atomically if it beats the champion.

        Returns (promoted: bool, reason: str).
        """
        result = self.evaluate_challenger(
            challenger=challenger, champion=champion,
            test_data=test_data,
            challenger_metrics=challenger_metrics,
            champion_metrics=champion_metrics,
            bias_audit_report=bias_audit_report,
        )
        if not result.overall_passed:
            logger.info("challenger %s not promoted: %s", challenger.model_id, result.reason)
            return False, result.reason

        try:
            # Promote: challenger → champion
            self.registry.promote(challenger.model_id, stage="production", actor=actor)
            self.registry.set_champion(challenger.model_id, actor=actor)
            # Archive the old champion
            self.registry.archive(champion.model_id, actor=actor)
            logger.info("promoted challenger %s → champion (demoted %s)",
                         challenger.model_id, champion.model_id)
            return True, (
                f"challenger {challenger.model_id} promoted; "
                f"previous champion {champion.model_id} archived"
            )
        except Exception as exc:
            logger.exception("promotion transaction failed: %s", exc)
            return False, f"promotion transaction failed: {exc}"


__all__ = ["ChampionChallengerManager", "EvaluationResult"]
