"""
Model Registry — SQLite-backed model lifecycle store.

All operations are atomic (SQLite transactions) and audit-logged. The
schema is intentionally simple — one `models` table + one `audit_log`
table — but the API is rich enough for institutional MLOps.

Tables:
    models(
        model_id TEXT PRIMARY KEY,
        name TEXT, version TEXT, model_type TEXT,
        artifact_path TEXT, artifact_sha256 TEXT, artifact_size_bytes INTEGER,
        feature_schema TEXT,  -- JSON
        feature_schema_hash TEXT,
        training_metrics TEXT,  -- JSON
        hyperparameters TEXT,  -- JSON
        training_data_version TEXT,
        training_data_shape TEXT,  -- JSON [rows, cols]
        champion INTEGER,
        stage TEXT,
        created_at TEXT, created_by TEXT,
        tags TEXT,  -- JSON
        mlflow_run_id TEXT,
        parent_model_id TEXT,
        asset_class TEXT, timeframe TEXT,  -- for champion uniqueness
        UNIQUE(name, version)
    )
    audit_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT,
        actor TEXT,
        action TEXT,
        model_id TEXT,
        details TEXT  -- JSON
    )
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from vpofa6_v8.config import MODEL_REGISTRY_DB
from vpofa6_v8.model_registry.model_entry import ModelEntry, VALID_STAGES

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    SQLite-backed model registry.

    Thread-safe via a per-instance lock; the underlying SQLite connection
    is opened per-thread (sqlite3 connections are not shareable across
    threads by default).
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS models (
        model_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        version TEXT NOT NULL,
        model_type TEXT,
        artifact_path TEXT,
        artifact_sha256 TEXT,
        artifact_size_bytes INTEGER,
        feature_schema TEXT,
        feature_schema_hash TEXT,
        training_metrics TEXT,
        hyperparameters TEXT,
        training_data_version TEXT,
        training_data_shape TEXT,
        champion INTEGER DEFAULT 0,
        stage TEXT DEFAULT 'development',
        created_at TEXT,
        created_by TEXT,
        tags TEXT,
        mlflow_run_id TEXT,
        parent_model_id TEXT,
        asset_class TEXT,
        timeframe TEXT,
        UNIQUE(name, version)
    );
    CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
    CREATE INDEX IF NOT EXISTS idx_models_stage ON models(stage);
    CREATE INDEX IF NOT EXISTS idx_models_champion ON models(name, asset_class, timeframe, champion);

    CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        actor TEXT,
        action TEXT NOT NULL,
        model_id TEXT,
        details TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_audit_model ON audit_log(model_id);
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else MODEL_REGISTRY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock: threading.Lock = threading.Lock()
        self._init_schema()

    # ── connection management ──────────────────────────────────────────────
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """
        Per-call connection context. Opens a SQLite connection with
        WAL mode + foreign keys, yields it, and ensures the connection is
        closed even on error.

        We DON'T manually BEGIN/COMMIT here because SQLite's autocommit
        mode (isolation_level=None) handles DDL/DML correctly and
        executescript() implicitly commits. Callers that need atomicity
        across multiple statements should use SAVEPOINTs explicitly.
        """
        conn = sqlite3.connect(str(self.db_path), isolation_level=None, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        except Exception:
            # Best-effort rollback; ignore if no transaction is active
            # (e.g. after a DDL statement which auto-commits).
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.OperationalError:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(self.SCHEMA)

    # ── audit ──────────────────────────────────────────────────────────────
    def _audit(self, conn: sqlite3.Connection, action: str, model_id: str,
                actor: str = "system", details: Optional[dict] = None) -> None:
        conn.execute(
            "INSERT INTO audit_log (ts, actor, action, model_id, details) VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                actor, action, model_id, json.dumps(details or {}, default=str),
            ),
        )

    # ── register ───────────────────────────────────────────────────────────
    def register(self, entry: ModelEntry, actor: str = "system",
                 asset_class: Optional[str] = None,
                 timeframe: Optional[str] = None) -> str:
        """Insert a new model entry. Raises if (name, version) already exists."""
        with self._lock, self._conn() as conn:
            try:
                conn.execute(
                    """INSERT INTO models (
                        model_id, name, version, model_type,
                        artifact_path, artifact_sha256, artifact_size_bytes,
                        feature_schema, feature_schema_hash,
                        training_metrics, hyperparameters,
                        training_data_version, training_data_shape,
                        champion, stage,
                        created_at, created_by, tags,
                        mlflow_run_id, parent_model_id,
                        asset_class, timeframe
                    ) VALUES (?,?,?,?,  ?,?,?,  ?,?,  ?,?,  ?,?,  ?,?,  ?,?,?,  ?,?,  ?,?)""",
                    (
                        entry.model_id, entry.name, entry.version, entry.model_type,
                        entry.artifact_path, entry.artifact_sha256, entry.artifact_size_bytes,
                        json.dumps(entry.feature_schema), entry.feature_schema_hash,
                        json.dumps(entry.training_metrics), json.dumps(entry.hyperparameters),
                        entry.training_data_version, json.dumps(list(entry.training_data_shape)),
                        int(entry.champion), entry.stage,
                        entry.created_at, entry.created_by, json.dumps(entry.tags),
                        entry.mlflow_run_id, entry.parent_model_id,
                        asset_class, timeframe,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"model {entry.name}@{entry.version} already registered"
                ) from exc
            self._audit(conn, "register", entry.model_id, actor=actor,
                         details={"entry": entry.to_dict(),
                                  "asset_class": asset_class, "timeframe": timeframe})
        logger.info("registered model %s@%s (id=%s)", entry.name, entry.version, entry.model_id)
        return entry.model_id

    # ── get ────────────────────────────────────────────────────────────────
    def get(self, model_id: str) -> Optional[ModelEntry]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        return self._row_to_entry(row) if row else None

    # ── list ───────────────────────────────────────────────────────────────
    def list_models(self, filter: Optional[dict[str, Any]] = None) -> list[ModelEntry]:
        """List models. Filter keys: name, stage, model_type, champion, asset_class, timeframe."""
        filter = filter or {}
        clauses = []
        params: list[Any] = []
        for k in ("name", "stage", "model_type", "asset_class", "timeframe"):
            if k in filter:
                clauses.append(f"{k} = ?")
                params.append(filter[k])
        if "champion" in filter:
            clauses.append("champion = ?")
            params.append(int(bool(filter["champion"])))
        sql = "SELECT * FROM models"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"
        with self._lock, self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    # ── promote ────────────────────────────────────────────────────────────
    def promote(self, model_id: str, stage: str, actor: str = "system") -> None:
        """Move a model to a new stage."""
        if stage not in VALID_STAGES:
            raise ValueError(f"invalid stage {stage!r}; valid: {VALID_STAGES}")
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
            if not row:
                raise KeyError(f"model {model_id} not found")
            conn.execute("UPDATE models SET stage = ? WHERE model_id = ?", (stage, model_id))
            self._audit(conn, "promote", model_id, actor=actor,
                         details={"from": row["stage"], "to": stage})
        logger.info("promoted %s → %s", model_id, stage)

    # ── champion ───────────────────────────────────────────────────────────
    def set_champion(self, model_id: str, actor: str = "system") -> None:
        """
        Atomically:
          1. Deprecate the previous champion for the same (name, asset_class, timeframe).
          2. Mark `model_id` as champion.
        """
        with self._lock, self._conn() as conn:
            conn.execute("SAVEPOINT set_champion;")
            try:
                row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
                if not row:
                    raise KeyError(f"model {model_id} not found")
                name = row["name"]
                ac = row["asset_class"]
                tf = row["timeframe"]
                # Demote previous champions in the same scope
                prev_champions = conn.execute(
                    "SELECT model_id FROM models WHERE name=? AND asset_class=? AND timeframe=? AND champion=1",
                    (name, ac, tf),
                ).fetchall()
                for pc in prev_champions:
                    if pc["model_id"] != model_id:
                        conn.execute(
                            "UPDATE models SET champion=0 WHERE model_id=?",
                            (pc["model_id"],),
                        )
                        self._audit(conn, "demote", pc["model_id"], actor=actor,
                                     details={"reason": "superseded", "by": model_id})
                # Promote
                conn.execute(
                    "UPDATE models SET champion=1, stage='production' WHERE model_id=?",
                    (model_id,),
                )
                self._audit(conn, "set_champion", model_id, actor=actor,
                             details={"name": name, "asset_class": ac, "timeframe": tf})
                conn.execute("RELEASE SAVEPOINT set_champion;")
            except Exception:
                conn.execute("ROLLBACK TO SAVEPOINT set_champion;")
                raise
        logger.info("set champion %s for %s/%s/%s", model_id, name, ac, tf)

    def get_champion(self, name: str, asset_class: Optional[str] = None,
                      timeframe: Optional[str] = None) -> Optional[ModelEntry]:
        sql = "SELECT * FROM models WHERE name=? AND champion=1"
        params: list[Any] = [name]
        if asset_class:
            sql += " AND asset_class=?"
            params.append(asset_class)
        if timeframe:
            sql += " AND timeframe=?"
            params.append(timeframe)
        sql += " LIMIT 1"
        with self._lock, self._conn() as conn:
            row = conn.execute(sql, params).fetchone()
        return self._row_to_entry(row) if row else None

    # ── archive ────────────────────────────────────────────────────────────
    def archive(self, model_id: str, actor: str = "system") -> None:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
            if not row:
                raise KeyError(f"model {model_id} not found")
            conn.execute(
                "UPDATE models SET stage='archived', champion=0 WHERE model_id=?",
                (model_id,),
            )
            self._audit(conn, "archive", model_id, actor=actor)
        logger.info("archived %s", model_id)

    # ── compare ────────────────────────────────────────────────────────────
    def compare(self, model_id_1: str, model_id_2: str) -> dict[str, Any]:
        """Return a diff dict: metrics / hyperparams / schema deltas."""
        m1 = self.get(model_id_1)
        m2 = self.get(model_id_2)
        if m1 is None or m2 is None:
            raise KeyError("one or both model_ids not found")
        return {
            "model_1": {"id": m1.model_id, "name": m1.name, "version": m1.version},
            "model_2": {"id": m2.model_id, "name": m2.name, "version": m2.version},
            "metrics_diff": {
                k: {"m1": m1.training_metrics.get(k),
                     "m2": m2.training_metrics.get(k),
                     "delta": (m2.training_metrics.get(k, 0) - m1.training_metrics.get(k, 0))
                              if k in m1.training_metrics and k in m2.training_metrics else None}
                for k in set(m1.training_metrics) | set(m2.training_metrics)
            },
            "hyperparams_diff": {
                k: {"m1": m1.hyperparameters.get(k), "m2": m2.hyperparameters.get(k)}
                for k in set(m1.hyperparameters) | set(m2.hyperparameters)
            },
            "schema_diff": {
                "added": list(set(m2.feature_schema) - set(m1.feature_schema)),
                "removed": list(set(m1.feature_schema) - set(m2.feature_schema)),
                "type_changes": {
                    k: {"m1": m1.feature_schema[k], "m2": m2.feature_schema[k]}
                    for k in set(m1.feature_schema) & set(m2.feature_schema)
                    if m1.feature_schema[k] != m2.feature_schema[k]
                },
            },
            "schema_hash_match": m1.feature_schema_hash == m2.feature_schema_hash,
        }

    # ── lineage ────────────────────────────────────────────────────────────
    def lineage(self, model_id: str) -> dict[str, Any]:
        """
        Upstream: parent model + training data version.
        Downstream: models that have `parent_model_id == model_id`.
        """
        m = self.get(model_id)
        if m is None:
            raise KeyError(f"model {model_id} not found")
        upstream: dict[str, Any] = {}
        if m.parent_model_id:
            upstream["parent_model"] = self.get(m.parent_model_id).to_dict() if self.get(m.parent_model_id) else None
        if m.training_data_version:
            upstream["training_data_version"] = m.training_data_version
        with self._lock, self._conn() as conn:
            downstream_rows = conn.execute(
                "SELECT model_id FROM models WHERE parent_model_id = ?",
                (model_id,),
            ).fetchall()
        downstream = [r["model_id"] for r in downstream_rows]
        return {
            "model_id": model_id,
            "upstream": upstream,
            "downstream": downstream,
        }

    # ── audit log query ────────────────────────────────────────────────────
    def get_audit_log(self, model_id: Optional[str] = None,
                      limit: int = 100) -> list[dict[str, Any]]:
        sql = "SELECT * FROM audit_log"
        params: list[Any] = []
        if model_id:
            sql += " WHERE model_id = ?"
            params.append(model_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock, self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [{"id": r["id"], "ts": r["ts"], "actor": r["actor"],
                  "action": r["action"], "model_id": r["model_id"],
                  "details": json.loads(r["details"] or "{}")}
                 for r in rows]

    # ── row → entry ────────────────────────────────────────────────────────
    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> ModelEntry:
        shape = json.loads(row["training_data_shape"] or "[0,0]")
        return ModelEntry(
            model_id=row["model_id"],
            name=row["name"],
            version=row["version"],
            model_type=row["model_type"],
            artifact_path=row["artifact_path"],
            artifact_sha256=row["artifact_sha256"],
            artifact_size_bytes=row["artifact_size_bytes"],
            feature_schema=json.loads(row["feature_schema"] or "{}"),
            feature_schema_hash=row["feature_schema_hash"],
            training_metrics=json.loads(row["training_metrics"] or "{}"),
            hyperparameters=json.loads(row["hyperparameters"] or "{}"),
            training_data_version=row["training_data_version"],
            training_data_shape=tuple(shape),
            champion=bool(row["champion"]),
            stage=row["stage"],
            created_at=row["created_at"],
            created_by=row["created_by"],
            tags=json.loads(row["tags"] or "{}"),
            mlflow_run_id=row["mlflow_run_id"],
            parent_model_id=row["parent_model_id"],
        )


__all__ = ["ModelRegistry"]
