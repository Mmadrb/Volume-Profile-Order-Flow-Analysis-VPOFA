"""
VPOFA6 V8 — Feature Store + Data Versioning subsystem.

This is the entry point for the V8 Feature Store. The public API is::

    from vpofa6_v8.feature_store import (
        FeatureStore,
        FeatureGroup,
        FeatureView,
        DataVersion,
        FeatureLineage,
    )

Submodules
----------
- ``point_in_time``  : PIT-correct joins, look-ahead validation.
- ``registry``       : FeatureGroup / FeatureView catalog (SQLite).
- ``offline``        : Parquet-partitioned offline store.
- ``online``         : SQLite online store for serving.
- ``transforms``     : Causal feature transforms + pipeline.
- ``lineage``        : Lineage DAG (upstream/downstream/impact).
- ``validation``     : Feature validation + anomaly detection.
- ``data_versioning``: DVC-style content-addressable dataset versioning.
- ``store``          : FeatureStore facade (single entry point).

Look-ahead guarantee
--------------------
Every join across feature groups is performed via
``point_in_time.pit_join``, which guarantees for every joined row::

    right_ts <= left_ts + tolerance_seconds

Any violation raises ``LookaheadError`` and is impossible by
construction. See ``point_in_time.py`` for the full proof.
"""

from __future__ import annotations

from vpofa6_v8.feature_store.data_versioning import DataVersion, IntegrityError
from vpofa6_v8.feature_store.lineage.lineage import FeatureLineage
from vpofa6_v8.feature_store.offline.offline_store import OfflineStore
from vpofa6_v8.feature_store.online.online_store import OnlineStore
from vpofa6_v8.feature_store.point_in_time import (
    LookaheadError,
    as_of_filter,
    pit_join,
    pit_join_many,
    survivorship_check,
    validate_no_lookahead,
)
from vpofa6_v8.feature_store.registry.feature_group import FeatureGroup
from vpofa6_v8.feature_store.registry.feature_view import FeatureView
from vpofa6_v8.feature_store.registry.registry import FeatureRegistry
from vpofa6_v8.feature_store.store import FeatureStore
from vpofa6_v8.feature_store.transforms.transforms import (
    ATR,
    BollingerBands,
    CausalityViolationError,
    Diff,
    EMA,
    FeatureTransform,
    Lag,
    LogReturn,
    MinMaxScaler,
    PctChange,
    RSI,
    RollingMean,
    RollingStd,
    TransformPipeline,
    ZScore,
)
from vpofa6_v8.feature_store.validation import (
    ValidationIssue,
    compute_feature_stats,
    detect_anomalies,
    validate_feature_values,
)

__all__ = [
    # Facade
    "FeatureStore",
    # Registry
    "FeatureGroup",
    "FeatureView",
    "FeatureRegistry",
    # Stores
    "OfflineStore",
    "OnlineStore",
    # Lineage
    "FeatureLineage",
    # Data versioning
    "DataVersion",
    "IntegrityError",
    # Point-in-time
    "pit_join",
    "pit_join_many",
    "as_of_filter",
    "survivorship_check",
    "validate_no_lookahead",
    "LookaheadError",
    # Transforms
    "FeatureTransform",
    "CausalityViolationError",
    "LogReturn",
    "RollingMean",
    "RollingStd",
    "RSI",
    "ATR",
    "EMA",
    "BollingerBands",
    "ZScore",
    "MinMaxScaler",
    "Diff",
    "PctChange",
    "Lag",
    "TransformPipeline",
    # Validation
    "ValidationIssue",
    "validate_feature_values",
    "detect_anomalies",
    "compute_feature_stats",
]
