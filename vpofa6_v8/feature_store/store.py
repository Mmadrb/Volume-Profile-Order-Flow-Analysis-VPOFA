"""
VPOFA6 V8 — FeatureStore facade.

This is the single entry point for the Feature Store subsystem. All
external callers should use `FeatureStore`, never the underlying
components directly.

Responsibilities
----------------
  * Holds references to `FeatureRegistry`, `OfflineStore`,
    `OnlineStore`, and `FeatureLineage`.
  * Provides a high-level API for the four canonical operations:
    register, write, read (training), read (serving).
  * Ensures every operation is **atomic** (no half-states) and
    **audit-logged** (via the registry's audit table).
  * Records **lineage** automatically: registering a FeatureView
    creates `derived_from` edges from each of its feature groups;
    writing features creates `dataset → feature_group` edges;
    materializing creates `offline → online` edges.

Design
------
* The facade is **not** a god class: it delegates to the subsystems.
  All actual work (parquet writes, SQLite CRUD, PIT joins) happens in
  the underlying components. The facade only orchestrates.
* Construction is cheap: opening the facade doesn't open any DB
  connections. Connections are opened per-operation and closed after.
* Thread safety: each operation is independent. Cross-operation
  transactions are not supported (the registry's audit log provides
  durability within a single operation).

Example
-------
    >>> from vpofa6_v8.config import FEATURE_STORE
    >>> from vpofa6_v8.feature_store import FeatureStore, FeatureGroup, FeatureView
    >>> fs = FeatureStore(FEATURE_STORE)
    >>> fg = FeatureGroup(
    ...     name="ohlcv_1m",
    ...     description="1-minute OHLCV candles.",
    ...     entity_keys=["symbol"],
    ...     event_time_column="event_ts",
    ...     features=["open", "high", "low", "close", "volume"],
    ...     source="binance.klines",
    ...     owner="data-team",
    ... )
    >>> fs.register_feature_group(fg)
    '0.1.0'
    >>> fs.write_features("ohlcv_1m", df)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from vpofa6_v8.config import FeatureStoreConfig, FEATURE_STORE
from vpofa6_v8.feature_store.lineage.lineage import FeatureLineage
from vpofa6_v8.feature_store.offline.offline_store import OfflineStore
from vpofa6_v8.feature_store.online.online_store import OnlineStore
from vpofa6_v8.feature_store.registry.feature_group import FeatureGroup
from vpofa6_v8.feature_store.registry.feature_view import FeatureView
from vpofa6_v8.feature_store.registry.registry import FeatureRegistry

logger = logging.getLogger("vpofa6_v8.feature_store.store")


class FeatureStore:
    """High-level facade for the V8 Feature Store subsystem.

    Parameters
    ----------
    config : FeatureStoreConfig, optional
        Defaults to the V8 singleton ``FEATURE_STORE``.
    """

    def __init__(self, config: FeatureStoreConfig | None = None) -> None:
        self.config: FeatureStoreConfig = config if config is not None else FEATURE_STORE
        self.registry: FeatureRegistry = FeatureRegistry(
            db_path=self.config.offline_path.replace("/offline", "/registry.db")
            if False else None  # use the default from config module
        )
        # Use config-provided paths so callers can override.
        self.offline: OfflineStore = OfflineStore(
            root=self.config.offline_path,
        )
        self.online: OnlineStore = OnlineStore(
            db_path=f"{self.config.online_path}/online.db",
            default_ttl_seconds=self.config.online_ttl_seconds,
        )
        self.lineage: FeatureLineage = FeatureLineage()
        self._register_self_lineage()

    # ------------------------------------------------------------------
    # Self-registration into the lineage graph
    # ------------------------------------------------------------------
    def _register_self_lineage(self) -> None:
        """Record the offline and online stores as lineage nodes.

        Idempotent: safe to call on every construction.
        """
        try:
            self.lineage.record_node(
                "offline_store", "dataset",
                {"path": str(self.offline.root), "backend": "parquet"},
            )
            self.lineage.record_node(
                "online_store", "dataset",
                {"path": str(self.online.db_path), "backend": "sqlite"},
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("failed to register self lineage: %s", exc)

    # ------------------------------------------------------------------
    # Feature Group CRUD
    # ------------------------------------------------------------------
    def register_feature_group(self, fg: FeatureGroup, actor: str = "system") -> str:
        """Register a FeatureGroup. Returns the resulting version.

        Side effects:
          * Inserts the group into the registry.
          * Bumps the version if the schema changed.
          * Records a `dataset → feature_group` lineage edge from the
            declared `source`.
          * Records the feature_group as a lineage node.
        """
        version = self.registry.register_feature_group(fg, actor=actor)
        # Lineage: source dataset → feature_group
        try:
            self.lineage.record_node(
                fg.source, "dataset", {"uri": fg.source}
            )
            self.lineage.record_node(
                fg.name, "feature_group",
                {"version": version, "owner": fg.owner, "features": fg.features},
            )
            self.lineage.record_edge(fg.source, fg.name, "derived_from")
        except Exception as exc:
            logger.warning("lineage record failed for fg %s: %s", fg.name, exc)
        return version

    def get_feature_group(self, name: str) -> FeatureGroup | None:
        return self.registry.get_feature_group(name)

    def list_feature_groups(self) -> list[FeatureGroup]:
        return self.registry.list_feature_groups()

    def delete_feature_group(self, name: str, actor: str = "system") -> bool:
        return self.registry.delete_feature_group(name, actor=actor)

    # ------------------------------------------------------------------
    # Feature View CRUD
    # ------------------------------------------------------------------
    def create_feature_view(self, fv: FeatureView, actor: str = "system") -> str:
        """Register a FeatureView.

        Side effects:
          * Inserts the view into the registry.
          * Records `feature_group → feature_view (derived_from)` edges.
        """
        name = self.registry.register_feature_view(fv, actor=actor)
        try:
            self.lineage.record_node(
                fv.name, "feature_view",
                {"feature_groups": fv.feature_groups, "features": fv.features},
            )
            for fg_name in fv.feature_groups:
                self.lineage.record_edge(fg_name, fv.name, "derived_from")
        except Exception as exc:
            logger.warning("lineage record failed for fv %s: %s", fv.name, exc)
        return name

    def get_feature_view(self, name: str) -> FeatureView | None:
        return self.registry.get_feature_view(name)

    def list_feature_views(self) -> list[FeatureView]:
        return self.registry.list_feature_views()

    def delete_feature_view(self, name: str, actor: str = "system") -> bool:
        return self.registry.delete_feature_view(name, actor=actor)

    # ------------------------------------------------------------------
    # Write features
    # ------------------------------------------------------------------
    def write_features(
        self,
        fg_name: str,
        df: pd.DataFrame,
        actor: str = "system",
    ) -> int:
        """Write a batch of features to the offline store.

        Validates schema (warnings only — caller decides severity via
        config). Records lineage edge `dataset → feature_group`.
        """
        fg = self.registry.get_feature_group(fg_name)
        if fg is None:
            raise KeyError(f"feature group {fg_name!r} not registered")

        # Validate schema (soft).
        if self.config.validate_feature_schema:
            violations = fg.validate_schema(df)
            if violations:
                if self.config.fail_on_missing_features and any(
                    v.startswith("missing_column") for v in violations
                ):
                    raise ValueError(
                        f"schema validation failed for {fg_name}: {violations}"
                    )
                logger.warning(
                    "schema validation warnings for %s: %s", fg_name, violations
                )

        rows = self.offline.write(
            df,
            feature_group_name=fg_name,
            event_time_column=fg.event_time_column,
            registry=self.registry,
        )

        # Lineage: dataset → feature_group (this write batch).
        try:
            batch_id = f"{fg_name}/write/{datetime.now(timezone.utc).isoformat()}"
            self.lineage.record_node(
                batch_id, "dataset",
                {"rows": rows, "fg": fg_name},
            )
            self.lineage.record_edge(batch_id, fg_name, "derived_from")
        except Exception as exc:
            logger.warning("lineage write-record failed: %s", exc)

        return rows

    # ------------------------------------------------------------------
    # Read for training
    # ------------------------------------------------------------------
    def get_features_for_training(
        self,
        feature_view_name: str,
        start_ts: datetime | str | None = None,
        end_ts: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Materialize a FeatureView for training (PIT-correct)."""
        fv = self.registry.get_feature_view(feature_view_name)
        if fv is None:
            raise KeyError(f"feature view {feature_view_name!r} not registered")
        return self.offline.get_features_for_training(
            fv, start_ts=start_ts, end_ts=end_ts,
            registry=self.registry, feature_store=self,
        )

    # ------------------------------------------------------------------
    # Read for serving (online)
    # ------------------------------------------------------------------
    def get_online_features(
        self,
        entity_keys: list[dict[str, Any]],
        feature_names: list[str],
    ) -> list[dict[str, Any]]:
        """Fetch features from the online store for many entities."""
        return self.online.multi_get(entity_keys, feature_names)

    # ------------------------------------------------------------------
    # Materialize offline → online
    # ------------------------------------------------------------------
    def materialize(
        self,
        fg_name: str,
        as_of_ts: datetime | None = None,
        ttl_seconds: int | None = None,
        actor: str = "system",
    ) -> int:
        """Materialize the latest features from offline to online.

        Records a `offline → online (materialized_to)` lineage edge.
        """
        n = self.online.materialize_from_offline(
            self.offline,
            fg_name,
            as_of_ts=as_of_ts,
            registry=self.registry,
            ttl_seconds=ttl_seconds,
        )
        # Lineage: offline_store → online_store.
        try:
            self.lineage.record_edge(
                "offline_store", "online_store", "materialized_to"
            )
        except Exception as exc:
            logger.warning("lineage materialize-record failed: %s", exc)
        return n

    # ------------------------------------------------------------------
    # Lineage access
    # ------------------------------------------------------------------
    def get_lineage(self, node_id: str) -> dict[str, Any]:
        """Return upstream + downstream + node metadata for `node_id`."""
        node = self.lineage.get_node(node_id)
        upstream = self.lineage.get_upstream(node_id)
        downstream = self.lineage.get_downstream(node_id)
        impact = self.lineage.impact_analysis(node_id)
        return {
            "node": node,
            "upstream": upstream,
            "downstream": downstream,
            "impact": impact,
        }

    def visualize_lineage(self, node_id: str) -> str:
        """Return a Mermaid diagram of the lineage around `node_id`."""
        return self.lineage.visualize(node_id)

    # ------------------------------------------------------------------
    # Audit log access
    # ------------------------------------------------------------------
    def audit_log(
        self,
        entity_type: str | None = None,
        entity_name: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return self.registry.audit_log(
            entity_type=entity_type, entity_name=entity_name, limit=limit
        )


__all__ = ["FeatureStore"]
