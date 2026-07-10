"""
VPOFA6 V8 — OnlineStore (SQLite-backed, low-latency serving).

The online store is the *serving* store: it holds the latest feature
values per entity, optimized for fast single-entity and small-batch
lookups. It is the data plane for inference.

Why SQLite (not Redis)?
-----------------------
V8 ships with a SQLite backend by default to keep the dependency
surface zero-config. The interface is provider-agnostic: a future
Redis or DynamoDB implementation can be dropped in without changing
the `FeatureStore` facade.

Schema
------
Two tables:

  * `feature_values` (the hot path):
      (entity_key_json, feature_name, value, value_type, ts, expires_at)
      PRIMARY KEY (entity_key_json, feature_name)

    `entity_key_json` is a stable JSON serialization of the entity-key
    dict (e.g. ``{"symbol": "BTCUSDT"}``). Stable ordering ensures
    identical keys hash to identical rows.

  * `feature_meta` (optional bookkeeping):
      (feature_name, last_updated, source_fg)

TTL
---
`expires_at = ts + ttl_seconds`. Reads filter out expired rows. A
background sweep (not auto-scheduled) can `VACUUM` them.

Atomicity
---------
All multi-row writes happen in a single transaction. SQLite's WAL mode
allows concurrent readers during writes.

Concurrency
-----------
SQLite serializes writers; multiple readers are fine. For high-QPS
production, swap to Redis. The interface is unchanged.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd

from vpofa6_v8.config import FEATURE_STORE_ONLINE_DIR, FEATURE_STORE_REGISTRY_PATH

logger = logging.getLogger("vpofa6_v8.feature_store.online_store")


def _entity_key_json(entity_key: dict[str, Any]) -> str:
    """Stable JSON serialization of an entity-key dict.

    Keys are sorted; primitives are serialized canonically. This is
    important because it is the PRIMARY KEY component of `feature_values`.
    """
    if not isinstance(entity_key, dict):
        raise TypeError(f"entity_key must be a dict, got {type(entity_key)}")
    # Sort keys for determinism.
    return json.dumps(entity_key, sort_keys=True, separators=(",", ":"))


def _serialize_value(v: Any) -> tuple[str, str]:
    """Serialize a Python value to (value_str, value_type)."""
    if v is None:
        return ("null", "null")
    if isinstance(v, bool):
        return ("true" if v else "false", "bool")
    if isinstance(v, (int,)):
        return (str(v), "int")
    if isinstance(v, float):
        if v != v:  # NaN
            return ("null", "null")
        return (repr(v), "float")
    if isinstance(v, datetime):
        return (v.isoformat(), "datetime")
    if isinstance(v, str):
        return (v, "str")
    # Fallback: JSON.
    return (json.dumps(v, default=str), "json")


def _deserialize_value(value_str: str, value_type: str) -> Any:
    """Reverse of `_serialize_value`."""
    if value_type == "null":
        return None
    if value_type == "bool":
        return value_str == "true"
    if value_type == "int":
        return int(value_str)
    if value_type == "float":
        return float(value_str)
    if value_type == "datetime":
        try:
            return datetime.fromisoformat(value_str)
        except ValueError:
            return value_str
    if value_type == "str":
        return value_str
    if value_type == "json":
        try:
            return json.loads(value_str)
        except json.JSONDecodeError:
            return value_str
    return value_str


_SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS feature_values (
        entity_key_json  TEXT NOT NULL,
        feature_name     TEXT NOT NULL,
        value            TEXT,
        value_type       TEXT NOT NULL,
        ts               TEXT NOT NULL,
        expires_at       TEXT NOT NULL,
        PRIMARY KEY (entity_key_json, feature_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS feature_meta (
        feature_name     TEXT PRIMARY KEY,
        source_fg        TEXT,
        last_updated     TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_fv_expires ON feature_values(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_fv_entity ON feature_values(entity_key_json)",
]


class OnlineStore:
    """SQLite-backed online feature store.

    Parameters
    ----------
    db_path : Path | str, optional
        Defaults to ``FEATURE_STORE_ONLINE_DIR / "online.db"``.
    default_ttl_seconds : int, optional
        Default TTL for entries that don't specify one. Defaults to 86400.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        default_ttl_seconds: int = 86400,
    ) -> None:
        if db_path is None:
            db_path = Path(FEATURE_STORE_ONLINE_DIR) / "online.db"
        self.db_path: Path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds: int = int(default_ttl_seconds)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            pass
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            for ddl in _SCHEMA_SQL:
                conn.execute(ddl)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def set(
        self,
        entity_key: dict[str, Any],
        features: dict[str, Any],
        ts: datetime | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        """Set one or more feature values for one entity.

        Parameters
        ----------
        entity_key : dict[str, Any]
            E.g. ``{"symbol": "BTCUSDT"}``.
        features : dict[str, Any]
            Feature name → value.
        ts : datetime, optional
            Event time of the feature row. Defaults to now (UTC).
        ttl_seconds : int, optional
            TTL from `ts`. Defaults to `self.default_ttl_seconds`.
        """
        if not features:
            return
        if ts is None:
            ts = datetime.now(timezone.utc)
        elif ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ttl = self.default_ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        expires_at = ts + timedelta(seconds=ttl)
        ekj = _entity_key_json(entity_key)
        ts_iso = ts.isoformat()
        exp_iso = expires_at.isoformat()

        rows = []
        for fname, val in features.items():
            v_str, v_type = _serialize_value(val)
            rows.append((ekj, fname, v_str, v_type, ts_iso, exp_iso))

        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    "INSERT OR REPLACE INTO feature_values "
                    "(entity_key_json, feature_name, value, value_type, ts, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                # Update meta.
                for fname in features:
                    conn.execute(
                        "INSERT OR REPLACE INTO feature_meta (feature_name, last_updated) "
                        "VALUES (?, ?)",
                        (fname, ts_iso),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def get(
        self,
        entity_key: dict[str, Any],
        feature_names: Sequence[str],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Get feature values for one entity.

        Returns a dict ``{feature_name: value}``. Missing or expired
        features are omitted from the result.
        """
        if not feature_names:
            return {}
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_iso = now.isoformat()
        ekj = _entity_key_json(entity_key)

        placeholders = ",".join("?" for _ in feature_names)
        sql = (
            "SELECT feature_name, value, value_type FROM feature_values "
            f"WHERE entity_key_json = ? AND feature_name IN ({placeholders}) "
            "AND expires_at > ?"
        )
        params = [ekj, *feature_names, now_iso]

        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: dict[str, Any] = {}
        for r in rows:
            out[r["feature_name"]] = _deserialize_value(r["value"], r["value_type"])
        return out

    def multi_get(
        self,
        entity_keys: list[dict[str, Any]],
        feature_names: Sequence[str],
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Get feature values for many entities.

        Returns a list aligned with `entity_keys`: result[i] is the
        feature dict for `entity_keys[i]`.
        """
        if not entity_keys:
            return []
        return [self.get(ek, feature_names, now=now) for ek in entity_keys]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------
    def purge_expired(self, now: datetime | None = None) -> int:
        """Delete expired rows. Returns count deleted."""
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM feature_values WHERE expires_at <= ?",
                (now.isoformat(),),
            )
            n = cur.rowcount or 0
            logger.info("purged %d expired online rows", n)
            return n

    def count(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM feature_values").fetchone()
            return int(row["n"]) if row else 0

    # ------------------------------------------------------------------
    # Materialize from offline store
    # ------------------------------------------------------------------
    def materialize_from_offline(
        self,
        offline_store: Any,
        feature_group_name: str,
        as_of_ts: datetime | None = None,
        registry: Any = None,
        ttl_seconds: int | None = None,
    ) -> int:
        """Pull the latest features from offline and write them to online.

        For each entity in the offline snapshot at `as_of_ts`, write
        every feature column to the online store.

        Parameters
        ----------
        offline_store : OfflineStore
        feature_group_name : str
        as_of_ts : datetime, optional
            Defaults to now (UTC).
        registry : FeatureRegistry, optional
            Used to resolve entity keys, event time column, and feature
            list. Required if the offline snapshot can't infer them.
        ttl_seconds : int, optional
            TTL for the materialized rows.

        Returns
        -------
        int
            Number of entities materialized.
        """
        if as_of_ts is None:
            as_of_ts = datetime.now(timezone.utc)
        elif as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.replace(tzinfo=timezone.utc)

        if registry is None:
            raise ValueError("registry is required to resolve feature group metadata")

        fg = registry.get_feature_group(feature_group_name)
        if fg is None:
            raise KeyError(f"feature group {feature_group_name!r} not registered")

        snap = offline_store.snapshot(
            feature_group_name,
            as_of_ts=as_of_ts,
            event_time_column=fg.event_time_column,
            entity_keys=fg.entity_keys,
            registry=registry,
        )
        if snap.empty:
            logger.info("materialize: empty snapshot for %s", feature_group_name)
            return 0

        count = 0
        for _, row in snap.iterrows():
            entity_key = {k: row[k] for k in fg.entity_keys if k in row}
            if not entity_key:
                continue
            features = {f: row[f] for f in fg.features if f in row}
            if not features:
                continue
            ts_val = row.get(fg.event_time_column, as_of_ts)
            if isinstance(ts_val, pd.Timestamp):
                ts_val = ts_val.to_pydatetime()
            if isinstance(ts_val, datetime) and ts_val.tzinfo is None:
                ts_val = ts_val.replace(tzinfo=timezone.utc)
            elif not isinstance(ts_val, datetime):
                try:
                    ts_val = pd.Timestamp(ts_val).to_pydatetime()
                    if ts_val.tzinfo is None:
                        ts_val = ts_val.replace(tzinfo=timezone.utc)
                except Exception:
                    ts_val = as_of_ts
            self.set(entity_key, features, ts=ts_val, ttl_seconds=ttl_seconds)
            count += 1

        logger.info(
            "materialized %s → %d entities to online store", feature_group_name, count
        )
        return count


__all__ = ["OnlineStore"]
