"""
VPOFA6 V8 — FeatureRegistry (SQLite-backed).

The registry is the catalog: it records the existence, schema, and
version of every FeatureGroup and FeatureView in the system. It does
NOT store feature data (that's the offline store) or feature values
(that's the online store).

Design decisions
----------------
* SQLite is the only dependency. The on-disk schema is forward-only:
  new tables/columns are added via `ALTER TABLE`, never destructive
  migrations. This keeps re-imports idempotent.
* Version bumping is semver: schema changes (features added/removed/
  retyped) bump MAJOR; tag/source changes bump MINOR; description
  changes bump PATCH. The bump decision is made by hashing the schema.
* All mutations are wrapped in a transaction and logged to an audit
  table. Read-only operations are not audited (volume too high).
* Connection is opened per-method with `with sqlite3.connect(...)` to
  avoid threading issues. SQLite is fast enough for this volume
  (catalog, not data).

Concurrency
-----------
SQLite serializes writers automatically. Multiple readers are fine.
If you need higher concurrency, swap the backend to Postgres — the
interface is unchanged.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from vpofa6_v8.config import FEATURE_STORE_REGISTRY_PATH
from vpofa6_v8.feature_store.registry.feature_group import FeatureGroup
from vpofa6_v8.feature_store.registry.feature_view import FeatureView

logger = logging.getLogger("vpofa6_v8.feature_store.registry")


# ─────────────────────────────────────────────────────────────────────────────
# Semver helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_semver(v: str) -> tuple[int, int, int]:
    """Parse 'MAJOR.MINOR.PATCH' → (int, int, int). Tolerates pre-release tags."""
    core = v.split("+", 1)[0].split("-", 1)[0]
    parts = core.split(".")
    if len(parts) != 3:
        raise ValueError(f"invalid semver: {v!r}")
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def _bump_major(v: str) -> str:
    major, _, _ = _parse_semver(v)
    return f"{major + 1}.0.0"


def _bump_minor(v: str) -> str:
    major, minor, _ = _parse_semver(v)
    return f"{major}.{minor + 1}.0"


def _bump_patch(v: str) -> str:
    major, minor, patch = _parse_semver(v)
    return f"{major}.{minor}.{patch + 1}"


# ─────────────────────────────────────────────────────────────────────────────
# Schema DDL
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS feature_groups (
        name           TEXT PRIMARY KEY,
        version        TEXT NOT NULL,
        schema_hash    TEXT NOT NULL,
        payload        TEXT NOT NULL,   -- JSON
        created_at     TEXT NOT NULL,
        updated_at     TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS feature_views (
        name           TEXT PRIMARY KEY,
        payload        TEXT NOT NULL,   -- JSON
        created_at     TEXT NOT NULL,
        updated_at     TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS feature_versions (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        fg_name        TEXT NOT NULL,
        version        TEXT NOT NULL,
        schema_hash    TEXT NOT NULL,
        change_type    TEXT NOT NULL,   -- major | minor | patch | initial
        prev_version   TEXT,
        created_at     TEXT NOT NULL,
        FOREIGN KEY (fg_name) REFERENCES feature_groups(name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        ts             TEXT NOT NULL,
        actor          TEXT NOT NULL,
        action         TEXT NOT NULL,
        entity_type    TEXT NOT NULL,
        entity_name    TEXT NOT NULL,
        details        TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_versions_fg ON feature_versions(fg_name)",
    "CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts)",
    "CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity_type, entity_name)",
]


class FeatureRegistry:
    """SQLite-backed catalog of FeatureGroups and FeatureViews."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else Path(FEATURE_STORE_REGISTRY_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        # Enable foreign keys + WAL for better concurrency.
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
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
    # Audit
    # ------------------------------------------------------------------
    def _audit(
        self,
        conn: sqlite3.Connection,
        action: str,
        entity_type: str,
        entity_name: str,
        details: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> None:
        conn.execute(
            "INSERT INTO audit_log (ts, actor, action, entity_type, entity_name, details) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                actor,
                action,
                entity_type,
                entity_name,
                json.dumps(details or {}),
            ),
        )

    def audit_log(
        self, entity_type: str | None = None, entity_name: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return recent audit entries (most recent first)."""
        with self._conn() as conn:
            sql = "SELECT * FROM audit_log"
            clauses: list[str] = []
            params: list[Any] = []
            if entity_type:
                clauses.append("entity_type = ?")
                params.append(entity_type)
            if entity_name:
                clauses.append("entity_name = ?")
                params.append(entity_name)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY ts DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # FeatureGroup CRUD
    # ------------------------------------------------------------------
    def register_feature_group(
        self,
        fg: FeatureGroup,
        actor: str = "system",
    ) -> str:
        """Insert or update a FeatureGroup. Returns the resulting version.

        If the group is new, version stays as `fg.version` and a
        `feature_versions` row is logged with `change_type='initial'`.

        If the group exists, the schema hash is compared:

          * Equal hash → no version bump (idempotent re-registration).
          * Different hash → MAJOR bump (breaking schema change).

        Tag/source/description changes that don't touch the schema hash
        cause a PATCH bump.
        """
        schema_hash = fg.schema_hash()
        now = datetime.now(timezone.utc).isoformat()

        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT version, schema_hash, payload FROM feature_groups WHERE name = ?",
                    (fg.name,),
                ).fetchone()

                if row is None:
                    # Initial registration.
                    conn.execute(
                        "INSERT INTO feature_groups "
                        "(name, version, schema_hash, payload, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (fg.name, fg.version, schema_hash, json.dumps(fg.to_dict()), now, now),
                    )
                    conn.execute(
                        "INSERT INTO feature_versions "
                        "(fg_name, version, schema_hash, change_type, prev_version, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (fg.name, fg.version, schema_hash, "initial", None, now),
                    )
                    self._audit(
                        conn, "register_fg", "feature_group", fg.name,
                        {"version": fg.version, "schema_hash": schema_hash}, actor=actor,
                    )
                    conn.execute("COMMIT")
                    return fg.version

                # Existing → decide bump.
                prev_version = row["version"]
                prev_hash = row["schema_hash"]
                prev_payload = json.loads(row["payload"])

                if schema_hash == prev_hash:
                    # Schema unchanged → check non-schema fields for PATCH.
                    prev_tags = prev_payload.get("tags", {})
                    prev_owner = prev_payload.get("owner", "")
                    prev_desc = prev_payload.get("description", "")
                    if (
                        fg.tags != prev_tags
                        or fg.owner != prev_owner
                        or fg.description != prev_desc
                    ):
                        new_version = _bump_patch(prev_version)
                        change_type = "patch"
                    else:
                        # Pure re-registration. No bump.
                        conn.execute("COMMIT")
                        return prev_version
                else:
                    new_version = _bump_major(prev_version)
                    change_type = "major"

                fg.version = new_version
                conn.execute(
                    "UPDATE feature_groups SET version = ?, schema_hash = ?, payload = ?, "
                    "updated_at = ? WHERE name = ?",
                    (new_version, schema_hash, json.dumps(fg.to_dict()), now, fg.name),
                )
                conn.execute(
                    "INSERT INTO feature_versions "
                    "(fg_name, version, schema_hash, change_type, prev_version, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (fg.name, new_version, schema_hash, change_type, prev_version, now),
                )
                self._audit(
                    conn, "update_fg", "feature_group", fg.name,
                    {"version": new_version, "prev_version": prev_version,
                     "change_type": change_type, "schema_hash": schema_hash},
                    actor=actor,
                )
                conn.execute("COMMIT")
                return new_version
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_feature_group(self, name: str) -> FeatureGroup | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload FROM feature_groups WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                return None
            return FeatureGroup.from_dict(json.loads(row["payload"]))

    def list_feature_groups(self) -> list[FeatureGroup]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT payload FROM feature_groups ORDER BY name"
            ).fetchall()
            return [FeatureGroup.from_dict(json.loads(r["payload"])) for r in rows]

    def delete_feature_group(self, name: str, actor: str = "system") -> bool:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "DELETE FROM feature_groups WHERE name = ?", (name,)
                )
                deleted = cur.rowcount > 0
                if deleted:
                    conn.execute(
                        "DELETE FROM feature_versions WHERE fg_name = ?", (name,)
                    )
                    self._audit(
                        conn, "delete_fg", "feature_group", name, {}, actor=actor,
                    )
                conn.execute("COMMIT")
                return deleted
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # FeatureView CRUD
    # ------------------------------------------------------------------
    def register_feature_view(
        self,
        fv: FeatureView,
        actor: str = "system",
    ) -> str:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT name FROM feature_views WHERE name = ?", (fv.name,)
                ).fetchone()
                payload = json.dumps(fv.to_dict())
                if row is None:
                    conn.execute(
                        "INSERT INTO feature_views (name, payload, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?)",
                        (fv.name, payload, now, now),
                    )
                    action = "register_fv"
                else:
                    conn.execute(
                        "UPDATE feature_views SET payload = ?, updated_at = ? WHERE name = ?",
                        (payload, now, fv.name),
                    )
                    action = "update_fv"
                self._audit(
                    conn, action, "feature_view", fv.name,
                    {"feature_groups": fv.feature_groups, "features": fv.features},
                    actor=actor,
                )
                conn.execute("COMMIT")
                return fv.name
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_feature_view(self, name: str) -> FeatureView | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload FROM feature_views WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                return None
            return FeatureView.from_dict(json.loads(row["payload"]))

    def list_feature_views(self) -> list[FeatureView]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT payload FROM feature_views ORDER BY name"
            ).fetchall()
            return [FeatureView.from_dict(json.loads(r["payload"])) for r in rows]

    def delete_feature_view(self, name: str, actor: str = "system") -> bool:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("DELETE FROM feature_views WHERE name = ?", (name,))
                deleted = cur.rowcount > 0
                if deleted:
                    self._audit(conn, "delete_fv", "feature_view", name, {}, actor=actor)
                conn.execute("COMMIT")
                return deleted
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Versioning
    # ------------------------------------------------------------------
    def bump_version(self, name: str, schema_hash: str, actor: str = "system") -> str:
        """Manually bump a FeatureGroup's version.

        Normally called by `register_feature_group` automatically. This
        method is exposed for explicit version management (e.g.,
        migrations).

        The bump level is determined by comparing `schema_hash` to the
        stored hash:

          * Equal → PATCH bump (caller explicitly wants a new version).
          * Different → MAJOR bump.

        Returns the new version string.
        """
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT version, schema_hash FROM feature_groups WHERE name = ?",
                    (name,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"feature group {name!r} not registered")
                prev_version = row["version"]
                prev_hash = row["schema_hash"]
                if schema_hash != prev_hash:
                    new_version = _bump_major(prev_version)
                    change_type = "major"
                else:
                    new_version = _bump_patch(prev_version)
                    change_type = "patch"
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "UPDATE feature_groups SET version = ?, schema_hash = ?, updated_at = ? "
                    "WHERE name = ?",
                    (new_version, schema_hash, now, name),
                )
                conn.execute(
                    "INSERT INTO feature_versions "
                    "(fg_name, version, schema_hash, change_type, prev_version, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (name, new_version, schema_hash, change_type, prev_version, now),
                )
                self._audit(
                    conn, "bump_version", "feature_group", name,
                    {"version": new_version, "prev_version": prev_version,
                     "change_type": change_type},
                    actor=actor,
                )
                conn.execute("COMMIT")
                return new_version
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_version_history(self, fg_name: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return version history for a FeatureGroup, newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM feature_versions WHERE fg_name = ? "
                "ORDER BY id DESC LIMIT ?",
                (fg_name, limit),
            ).fetchall()
            return [dict(r) for r in rows]


__all__ = ["FeatureRegistry"]
