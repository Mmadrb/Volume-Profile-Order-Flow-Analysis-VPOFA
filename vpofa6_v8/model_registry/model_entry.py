"""
Model Entry — the dataclass describing one registered model version.

All Model Registry operations store / retrieve `ModelEntry` instances.
The schema is intentionally comprehensive: every field an institutional
ML ops pipeline needs is present.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


VALID_STAGES = ("development", "staging", "production", "archived")
VALID_MODEL_TYPES = (
    "catboost", "patchtst", "tft", "nbeats", "informer", "deeplob",
    "ridge", "lasso", "xgboost", "lightgbm", "mlp", "lstm",
    "ensemble", "rl_policy", "custom",
)


@dataclass
class ModelEntry:
    """
    One model version in the registry.

    Lifecycle: development → staging → production → archived.
    `champion=True` is exclusive per (name, asset_class, timeframe).
    """

    model_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = ""
    version: str = "0.1.0"  # semver
    model_type: str = "catboost"

    # Artifacts
    artifact_path: str = ""
    artifact_sha256: str = ""
    artifact_size_bytes: int = 0

    # Feature schema
    feature_schema: dict[str, str] = field(default_factory=dict)  # {feature_name: dtype}
    feature_schema_hash: str = ""

    # Metrics
    training_metrics: dict[str, float] = field(default_factory=dict)
    # Standard keys: avg_ic, avg_brier, avg_auc, sharpe, max_drawdown,
    #                oos_accuracy, training_time_s, inference_latency_ms

    # Hyperparameters
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    # Data provenance
    training_data_version: str = ""  # links to DVC content hash
    training_data_shape: tuple[int, int] = (0, 0)

    # Lifecycle
    champion: bool = False
    stage: str = "development"

    # Audit
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    created_by: str = "system"
    tags: dict[str, str] = field(default_factory=dict)

    # MLflow
    mlflow_run_id: str = ""

    # Optional parent (for lineage)
    parent_model_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.stage not in VALID_STAGES:
            raise ValueError(f"invalid stage {self.stage!r}; valid: {VALID_STAGES}")
        if self.model_type not in VALID_MODEL_TYPES and self.model_type != "":
            # Soft warn — allow custom types via empty string fallback.
            pass
        if not self.feature_schema_hash and self.feature_schema:
            self.feature_schema_hash = self._hash_schema(self.feature_schema)

    @staticmethod
    def _hash_schema(schema: dict[str, str]) -> str:
        canonical = json.dumps(schema, sort_keys=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]

    @staticmethod
    def hash_artifact(path: str | Path) -> tuple[str, int]:
        """Compute SHA-256 + size of an artifact file."""
        path = Path(path)
        if not path.exists():
            return "", 0
        sha = hashlib.sha256()
        size = 0
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
                size += len(chunk)
        return sha.hexdigest(), size

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["training_data_shape"] = list(self.training_data_shape)  # tuple→list for JSON
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelEntry":
        if "training_data_shape" in d and isinstance(d["training_data_shape"], list):
            d["training_data_shape"] = tuple(d["training_data_shape"])
        # Filter unknown keys defensively
        valid = {f.name for f in fields(cls)}  # type: ignore[name-defined]
        filtered = {k: v for k, v in d.items() if k in valid}
        return cls(**filtered)


# Need to import fields after class is defined for from_dict
from dataclasses import fields  # noqa: E402


__all__ = ["ModelEntry", "VALID_STAGES", "VALID_MODEL_TYPES"]
