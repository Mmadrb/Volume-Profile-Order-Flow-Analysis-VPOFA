"""
VPOFA6 V8 — FeatureView definition.

A `FeatureView` is a *derived* feature set: a SQL-like projection +
point-in-time join across one or more `FeatureGroup`s. It is the unit
of consumption for training and inference.

Example
-------
A training view that combines OHLCV features with funding features:

    >>> fv = FeatureView(
    ...     name="training_view_v1",
    ...     query="SELECT symbol, event_ts, ret_1m, fr_1m FROM ohlcv_1m "
    ...           "JOIN funding_1m USING (symbol, event_ts)",
    ...     feature_groups=["ohlcv_1m", "funding_1m"],
    ...     features=["ret_1m", "fr_1m"],
    ...     materialization_schedule="0 * * * *",  # hourly
    ...     ttl_seconds=86400,
    ...     description="Combined OHLCV + funding for training.",
    ... )

`resolve_features(feature_store)` materializes this view by:

  1. Reading each `feature_groups[i]` from the offline store for the
     requested time window.
  2. PIT-joining them onto the *leftmost* group (the "anchor") via
     `point_in_time.pit_join`.
  3. Projecting to the requested `features` list.

The anchor group is the first in `feature_groups`. Callers should put
the most-frequent-resolution group first (typically the bar close).

Design decisions
----------------
* `query` is stored as documentation — it is *not* executed as SQL. The
  resolve logic uses Python-level PIT joins because the offline store
  is parquet, not a SQL engine. This matches Feast's design.
* `materialization_schedule` is a cron string but is *advisory*: V8
  does not run a scheduler in-process. The MLOps layer (separate module)
  is responsible for invoking `feature_store.materialize(...)` on schedule.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from vpofa6_v8.feature_store.store import FeatureStore

logger = logging.getLogger("vpofa6_v8.feature_store.feature_view")


@dataclass
class FeatureView:
    """A derived feature set joining one or more FeatureGroups.

    Attributes
    ----------
    name : str
        Unique view name (e.g., ``"training_view_v1"``).
    query : str
        SQL-like documentation string. Parsed for human readability;
        the actual join is performed in Python by `resolve_features`.
    feature_groups : list[str]
        Names of the FeatureGroups this view draws from. The first is
        the *anchor*: its event-time column is used as the left
        timestamp for the PIT join.
    features : list[str]
        Feature column names to project. Each must exist in one of the
        `feature_groups`.
    materialization_schedule : str
        Cron expression describing how often the online store should
        be refreshed from offline. Advisory only.
    ttl_seconds : int
        Online TTL for materialized rows. After this, rows are
        considered stale and not served.
    description : str
        Human-readable purpose.
    created_at : datetime
        UTC creation timestamp (auto).
    """

    name: str
    query: str
    feature_groups: list[str]
    features: list[str]
    materialization_schedule: str = "0 * * * *"
    ttl_seconds: int = 86400
    description: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("FeatureView.name must be non-empty")
        if not self.feature_groups:
            raise ValueError("FeatureView.feature_groups must be non-empty")
        if not self.features:
            raise ValueError("FeatureView.features must be non-empty")
        # Anchor group must be unique in the list.
        if len(set(self.feature_groups)) != len(self.feature_groups):
            raise ValueError("feature_groups must be unique")

    # ------------------------------------------------------------------
    # Resolve (materialize) the view
    # ------------------------------------------------------------------
    def resolve_features(
        self,
        feature_store: "FeatureStore",
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> pd.DataFrame:
        """Materialize this view by PIT-joining its feature groups.

        Parameters
        ----------
        feature_store : FeatureStore
            The facade, used to look up FeatureGroup metadata and to
            read from the offline store.
        start_ts, end_ts : datetime, optional
            Time window (inclusive on both ends). Defaults to "all data".

        Returns
        -------
        pd.DataFrame
            One row per (entity, anchor_event_ts), with one column per
            feature in `self.features`, plus the entity keys and the
            anchor event-time column.

        Raises
        ------
        KeyError
            If a feature group or feature is not registered.
        """
        from vpofa6_v8.feature_store.point_in_time import pit_join_many

        # 1. Fetch anchor group metadata.
        anchor_name = self.feature_groups[0]
        anchor_fg = feature_store.get_feature_group(anchor_name)
        if anchor_fg is None:
            raise KeyError(f"anchor feature group {anchor_name!r} not registered")

        # 2. Read anchor frame for the window.
        anchor_df = feature_store.offline.read(
            anchor_name, start_ts=start_ts, end_ts=end_ts
        )
        if anchor_df.empty:
            logger.warning(
                "FeatureView %s: anchor %s returned 0 rows for [%s, %s]",
                self.name, anchor_name, start_ts, end_ts,
            )
            return anchor_df[[anchor_fg.entity_keys + [anchor_fg.event_time_column]]]

        # 3. Read each non-anchor frame and PIT-join onto anchor.
        rights = []
        right_ts_cols = []
        for fg_name in self.feature_groups[1:]:
            fg = feature_store.get_feature_group(fg_name)
            if fg is None:
                raise KeyError(f"feature group {fg_name!r} not registered")
            r_df = feature_store.offline.read(
                fg_name, start_ts=start_ts, end_ts=end_ts
            )
            rights.append(r_df)
            right_ts_cols.append(fg.event_time_column)

        if rights:
            joined = pit_join_many(
                left=anchor_df,
                rights=rights,
                entity_keys=anchor_fg.entity_keys,
                left_ts_col=anchor_fg.event_time_column,
                right_ts_cols=right_ts_cols,
            )
        else:
            joined = anchor_df.copy()

        # 4. Project to requested features + entity keys + anchor ts.
        keep = list(anchor_fg.entity_keys) + [anchor_fg.event_time_column]
        for f in self.features:
            if f not in joined.columns:
                # Missing feature → add as NaN so the column always exists.
                logger.warning(
                    "FeatureView %s: feature %s missing after join; NaN-filling.",
                    self.name, f,
                )
                joined[f] = float("nan")
            keep.append(f)

        return joined[keep].copy()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        return {
            "name": self.name,
            "query": self.query,
            "feature_groups": list(self.feature_groups),
            "features": list(self.features),
            "materialization_schedule": self.materialization_schedule,
            "ttl_seconds": int(self.ttl_seconds),
            "description": self.description,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureView":
        """Reconstruct from `to_dict` output."""
        d = dict(d)
        if isinstance(d.get("created_at"), str):
            try:
                d["created_at"] = datetime.fromisoformat(d["created_at"])
            except ValueError:
                d["created_at"] = datetime.fromisoformat(d["created_at"]).replace(
                    tzinfo=timezone.utc
                )
        d.setdefault("materialization_schedule", "0 * * * *")
        d.setdefault("ttl_seconds", 86400)
        d.setdefault("description", "")
        d.setdefault("query", "")
        return cls(**d)


__all__ = ["FeatureView"]
