"""
V8 Model Registry subsystem.

Public API:
    ModelRegistry, ModelEntry, MLflowIntegration, ModelCard,
    BiasAuditEngine, ChampionChallengerManager
"""
from __future__ import annotations

from vpofa6_v8.model_registry.bias_audit import (
    AuditReport,
    AuditResult,
    BiasAuditEngine,
)
from vpofa6_v8.model_registry.champion_challenger import (
    ChampionChallengerManager,
    EvaluationResult,
)
from vpofa6_v8.model_registry.mlflow_integration import MLflowIntegration
from vpofa6_v8.model_registry.model_card import ModelCard
from vpofa6_v8.model_registry.model_entry import (
    VALID_MODEL_TYPES,
    VALID_STAGES,
    ModelEntry,
)
from vpofa6_v8.model_registry.registry import ModelRegistry

__all__ = [
    "AuditReport",
    "AuditResult",
    "BiasAuditEngine",
    "ChampionChallengerManager",
    "EvaluationResult",
    "MLflowIntegration",
    "ModelCard",
    "ModelEntry",
    "ModelRegistry",
    "VALID_MODEL_TYPES",
    "VALID_STAGES",
]
