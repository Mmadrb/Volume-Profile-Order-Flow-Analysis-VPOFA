"""
VPOFA6 V8 — FeatureGroup definition.

A `FeatureGroup` is the atomic unit of the Feature Store. It is a
schema-bound, time-stamped collection of features that share:

  * the same entity keys (e.g., ``["symbol"]``)
  * the same event-time column (e.g., ``"event_ts"``)
  * the same source (e.g., ``"binance.klines.1m"``)

A FeatureGroup is **immutable once registered**; any schema change
requires a version bump via `FeatureRegistry.bump_version`. This is
the same convention as Feast (Google) and Tecton.

Design decisions
----------------
* The schema dict uses pandas dtype *strings* (e.g. ``"float64"``) rather
  than numpy dtype objects so it serializes cleanly to JSON/SQLite.
* `validate_schema` is *soft*: it returns a list of violations instead
  of raising. The caller decides whether to fail hard or warn. This
  matches the V8 config flags ``fail_on_missing_features`` and
  ``fail_on_type_mismatch``.
* `version` is a semver string. The registry owns the bumping logic;
  this class only carries the current version.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

import pandas as pd

logger = logging.getLogger("vpofa6_v8.feature_store.feature_group")


# Mapping from declared dtype strings to pandas/numpy dtype checkers.
# We accept both numpy dtype strings and Python type strings.
_DTYPE_CHECKERS: dict[str, str] = {
    "float": "float64",
    "float32": "float32",
    "float64": "float64",
    "double": "float64",
    "int": "int64",
    "int32": "int32",
    "int64": "int64",
    "long": "int64",
    "bool": "bool",
    "boolean": "bool",
    "object": "object",
    "str": "object",
    "string": "object",
    "datetime64": "datetime64[ns]",
    "datetime64[ns]": "datetime64[ns]",
    "category": "category",
}


@dataclass
class FeatureGroup:
    """Schema-bound, time-stamped collection of features.

    Attributes
    ----------
    name : str
        Globally unique identifier (e.g., ``"crypto_perp.ohlcv.1m"``).
    description : str
        Human-readable purpose.
    entity_keys : list[str]
        Columns that identify an entity (e.g., ``["symbol"]``). Multiple
        keys are allowed (e.g., ``["exchange", "symbol"]``).
    event_time_column : str
        The column that records when each row's data became visible.
        This is the column the PIT join uses.
    features : list[str]
        Feature column names. Must not include entity_keys or the event
        time column.
    source : str
        Logical source URI (e.g., ``"binance.klines"``). Used in lineage.
    owner : str
        Team or individual responsible. Used in alerts and audits.
    tags : dict[str, str]
        Free-form metadata (e.g., ``{"asset_class": "crypto_perp"}``).
    schema : dict[str, str]
        Feature name → dtype string (see `_DTYPE_CHECKERS`).
    online_enabled : bool
        Whether the group is materialized to the online store.
    created_at : datetime
        UTC creation timestamp.
    version : str
        Semver version. Bumped by the registry on schema changes.
    """

    name: str
    description: str
    entity_keys: list[str]
    event_time_column: str
    features: list[str]
    source: str
    owner: str = "unknown"
    tags: dict[str, str] = field(default_factory=dict)
    schema: dict[str, str] = field(default_factory=dict)
    online_enabled: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: str = "0.1.0"

    # ------------------------------------------------------------------
    # Construction validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("FeatureGroup.name must be non-empty")
        if not self.entity_keys:
            raise ValueError("FeatureGroup.entity_keys must be non-empty")
        if not self.event_time_column:
            raise ValueError("FeatureGroup.event_time_column must be non-empty")
        if not self.features:
            raise ValueError("FeatureGroup.features must be non-empty")
        overlap = set(self.features) & set(self.entity_keys)
        if overlap:
            raise ValueError(
                f"features cannot contain entity_keys; overlap: {overlap}"
            )
        if self.event_time_column in self.features:
            raise ValueError(
                f"event_time_column {self.event_time_column!r} cannot be in features"
            )
        # If schema was not supplied, infer an empty schema (validate later).
        # Populate schema for any features missing from it.
        for f in self.features:
            self.schema.setdefault(f, "float64")
        # entity_keys + event_time_column default dtypes.
        for k in self.entity_keys:
            self.schema.setdefault(k, "object")
        self.schema.setdefault(self.event_time_column, "datetime64[ns]")

    # ------------------------------------------------------------------
    # Schema validation
    # ------------------------------------------------------------------
    def validate_schema(self, df: pd.DataFrame) -> list[str]:
        """Return a list of schema violations for `df`.

        Returns an empty list if `df` matches the declared schema. The
        caller decides whether to raise or warn based on config.

        Violation categories:
          * ``missing_column:<col>`` — declared but not in df.
          * ``dtype_mismatch:<col>:expected=<X>:got=<Y>``
          * ``null_in_entity_key:<col>``
          * ``null_in_event_time``
          * ``duplicate_event_time`` — duplicate (entity, ts) pairs.
          * ``unknown_column:<col>`` — in df but not declared.
            (warning-level; some pipelines add helper columns)
        """
        violations: list[str] = []

        # 1. Required columns exist.
        required = set(self.entity_keys) | {self.event_time_column} | set(self.features)
        for col in required:
            if col not in df.columns:
                violations.append(f"missing_column:{col}")

        if violations:
            # Can't do further checks if required cols are missing.
            return violations

        # 2. Dtype checks.
        for col, expected_dtype in self.schema.items():
            if col not in df.columns:
                continue
            expected = _DTYPE_CHECKERS.get(expected_dtype, expected_dtype)
            actual = str(df[col].dtype)
            # Allow int → float promotion (e.g., declared float64, got int64).
            if expected == "float64" and actual.startswith(("int", "float")):
                continue
            if expected == "int64" and actual.startswith("int"):
                continue
            if expected == "object" and actual in ("object", "string", "category"):
                continue
            if expected == "datetime64[ns]" and actual.startswith("datetime"):
                continue
            if expected != actual:
                violations.append(
                    f"dtype_mismatch:{col}:expected={expected}:got={actual}"
                )

        # 3. No nulls in entity keys or event time.
        for k in self.entity_keys:
            if k in df.columns and df[k].isna().any():
                n = int(df[k].isna().sum())
                violations.append(f"null_in_entity_key:{k}:count={n}")

        if self.event_time_column in df.columns:
            if df[self.event_time_column].isna().any():
                violations.append(
                    f"null_in_event_time:count={int(df[self.event_time_column].isna().sum())}"
                )

        # 4. Duplicate (entity, event_time) pairs.
        try:
            dups = df.duplicated(subset=self.entity_keys + [self.event_time_column]).sum()
            if dups:
                violations.append(f"duplicate_event_time:count={int(dups)}")
        except Exception as exc:  # pragma: no cover
            violations.append(f"duplicate_check_failed:{exc}")

        # 5. Unknown columns (informational).
        declared = set(self.schema.keys()) | set(self.features)
        for col in df.columns:
            if col not in declared:
                violations.append(f"unknown_column:{col}")

        return violations

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        d = asdict(self)
        # created_at → ISO string.
        d["created_at"] = self.created_at.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureGroup":
        """Reconstruct from `to_dict` output."""
        d = dict(d)  # copy
        if isinstance(d.get("created_at"), str):
            try:
                d["created_at"] = datetime.fromisoformat(d["created_at"])
            except ValueError:
                # Tolerate naive ISO timestamps by assuming UTC.
                d["created_at"] = datetime.fromisoformat(d["created_at"]).replace(
                    tzinfo=timezone.utc
                )
        # Default missing optional fields.
        d.setdefault("tags", {})
        d.setdefault("schema", {})
        d.setdefault("online_enabled", False)
        d.setdefault("owner", "unknown")
        d.setdefault("version", "0.1.0")
        d.setdefault("description", "")
        d.setdefault("source", "")
        return cls(**d)

    # ------------------------------------------------------------------
    # Schema hash (used for version bumping)
    # ------------------------------------------------------------------
    def schema_hash(self) -> str:
        """Return a deterministic hash of the schema + features.

        Used by `FeatureRegistry.bump_version` to decide whether a
        re-registration is a *breaking* change (major) or a *compatible*
        change (minor/patch).
        """
        import hashlib
        import json

        payload = json.dumps(
            {
                "name": self.name,
                "entity_keys": sorted(self.entity_keys),
                "event_time_column": self.event_time_column,
                "features": sorted(self.features),
                "schema": {k: self.schema[k] for k in sorted(self.schema)},
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


__all__ = ["FeatureGroup"]
