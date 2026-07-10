"""
VPOFA6 V8 — FeatureLineage (SQLite-backed DAG).

The lineage graph answers two critical questions:

  1. **Upstream**: "What data does feature X depend on?" (used before
     re-running a feature pipeline — what input data must be present?)
  2. **Downstream / impact**: "If I change dataset Y, which models and
     feature views are affected?" (used before any breaking change to
     estimate blast radius).

Graph model
-----------
Nodes (one row per dataset / feature group / feature view / model):

    (node_id, node_type, metadata_json, created_at)

Edges (directed, source → target):

    (source_id, target_id, relation)
      relation ∈ {derived_from, consumed_by, materialized_to, ...}

  * `derived_from`: target was computed from source
    (e.g., feature_view derived_from feature_group).
  * `consumed_by`: target uses source as input
    (e.g., model consumed_by feature_view).
  * `materialized_to`: source was materialized into target
    (e.g., offline_store materialized_to online_store).

Both `get_upstream` and `get_downstream` walk the graph recursively
with a visited-set to prevent infinite loops on cycles.

Visualization
-------------
`visualize(node_id)` returns a Mermaid diagram string centered on the
requested node, showing all upstream (to the left) and downstream (to
the right) nodes. The Mermaid syntax renders directly in GitHub / GitLab
READMEs.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from vpofa6_v8.config import V8_DATA_DIR

logger = logging.getLogger("vpofa6_v8.feature_store.lineage")


_DEFAULT_DB_PATH = V8_DATA_DIR / "feature_store" / "lineage.db"


_SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS lineage_nodes (
        node_id     TEXT PRIMARY KEY,
        node_type   TEXT NOT NULL,
        metadata    TEXT NOT NULL,
        created_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lineage_edges (
        source_id   TEXT NOT NULL,
        target_id   TEXT NOT NULL,
        relation    TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        PRIMARY KEY (source_id, target_id, relation),
        FOREIGN KEY (source_id) REFERENCES lineage_nodes(node_id),
        FOREIGN KEY (target_id) REFERENCES lineage_nodes(node_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_edges_source ON lineage_edges(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_edges_target ON lineage_edges(target_id)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_type ON lineage_nodes(node_type)",
]


class FeatureLineage:
    """SQLite-backed lineage DAG with recursive upstream/downstream walks.

    Parameters
    ----------
    db_path : Path | str, optional
        Defaults to ``V8_DATA_DIR / "feature_store" / "lineage.db"``.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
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
    # Nodes
    # ------------------------------------------------------------------
    def record_node(
        self,
        node_id: str,
        node_type: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a lineage node.

        Idempotent: re-recording the same node_id updates its metadata
        without affecting edges.
        """
        if not node_id:
            raise ValueError("node_id must be non-empty")
        if node_type not in {"dataset", "feature_group", "feature_view", "model", "transform"}:
            # Allow arbitrary types but warn.
            logger.debug("non-standard node_type: %s", node_type)
        now = datetime.now(timezone.utc).isoformat()
        meta = json.dumps(metadata or {}, sort_keys=True, default=str)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO lineage_nodes (node_id, node_type, metadata, created_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(node_id) DO UPDATE SET metadata = excluded.metadata",
                (node_id, node_type, meta, now),
            )

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM lineage_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["metadata"] = json.loads(d["metadata"])
            return d

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------
    def record_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
    ) -> None:
        """Insert an edge. Both endpoints must exist (record_node first)."""
        if not source_id or not target_id:
            raise ValueError("source_id and target_id must be non-empty")
        if source_id == target_id:
            raise ValueError("self-edges not allowed")
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            # Ensure endpoints exist (auto-create stub nodes if missing).
            for nid, ntype in [(source_id, "unknown"), (target_id, "unknown")]:
                conn.execute(
                    "INSERT OR IGNORE INTO lineage_nodes "
                    "(node_id, node_type, metadata, created_at) VALUES (?, ?, ?, ?)",
                    (nid, ntype, "{}", now),
                )
            conn.execute(
                "INSERT OR IGNORE INTO lineage_edges "
                "(source_id, target_id, relation, created_at) VALUES (?, ?, ?, ?)",
                (source_id, target_id, relation, now),
            )

    # ------------------------------------------------------------------
    # Upstream / downstream (recursive)
    # ------------------------------------------------------------------
    def get_upstream(self, node_id: str) -> list[dict[str, Any]]:
        """Return all nodes that `node_id` (transitively) depends on.

        Walks edges *backwards*: starting at `node_id`, follows every
        edge whose `target_id == current` and recurses on the source.
        """
        return self._walk(node_id, direction="up")

    def get_downstream(self, node_id: str) -> list[dict[str, Any]]:
        """Return all nodes that (transitively) depend on `node_id`."""
        return self._walk(node_id, direction="down")

    def _walk(self, start: str, direction: str) -> list[dict[str, Any]]:
        """BFS walk. `direction` ∈ {'up', 'down'}."""
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")

        visited: set[str] = set()
        results: list[dict[str, Any]] = []
        queue: deque[str] = deque([start])

        with self._conn() as conn:
            while queue:
                current = queue.popleft()
                if current in visited:
                    continue
                visited.add(current)

                if direction == "up":
                    rows = conn.execute(
                        "SELECT source_id, relation FROM lineage_edges WHERE target_id = ?",
                        (current,),
                    ).fetchall()
                    neighbors = [r["source_id"] for r in rows]
                else:
                    rows = conn.execute(
                        "SELECT target_id, relation FROM lineage_edges WHERE source_id = ?",
                        (current,),
                    ).fetchall()
                    neighbors = [r["target_id"] for r in rows]

                for nid in neighbors:
                    if nid not in visited:
                        queue.append(nid)

                # Fetch node details.
                if current != start:
                    node_row = conn.execute(
                        "SELECT * FROM lineage_nodes WHERE node_id = ?", (current,)
                    ).fetchone()
                    if node_row:
                        d = dict(node_row)
                        d["metadata"] = json.loads(d["metadata"])
                        results.append(d)
        return results

    # ------------------------------------------------------------------
    # Impact analysis
    # ------------------------------------------------------------------
    def impact_analysis(self, node_id: str) -> list[str]:
        """List all downstream model + feature_view node_ids.

        This is the "blast radius" of a change to `node_id`. The output
        is a sorted list of unique node_ids.
        """
        downstream = self.get_downstream(node_id)
        affected: set[str] = set()
        for n in downstream:
            if n.get("node_type") in ("model", "feature_view"):
                affected.add(n["node_id"])
        result = sorted(affected)
        logger.info("impact_analysis(%s): %d downstream consumers", node_id, len(result))
        return result

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def visualize(self, node_id: str, max_depth: int = 5) -> str:
        """Return a Mermaid diagram string of the lineage around `node_id`.

        The diagram shows `node_id` in the center, upstream nodes
        (dependencies) to the left, downstream nodes (consumers) to the
        right. Edges are labeled with their relation.

        Parameters
        ----------
        node_id : str
        max_depth : int, default 5
            Maximum BFS depth to render (keeps the diagram readable).
        """
        # Sanitize node ids for mermaid.
        def _safe(s: str) -> str:
            return s.replace(".", "_").replace("-", "_").replace(":", "_").replace("/", "_")

        # Fetch upstream + downstream within depth.
        upstream = self._walk_with_depth(node_id, "up", max_depth)
        downstream = self._walk_with_depth(node_id, "down", max_depth)

        lines: list[str] = ["graph LR"]
        # Center node.
        lines.append(f'    {_safe(node_id)}["{node_id}"]')

        seen_nodes: set[str] = {node_id}
        seen_edges: set[tuple[str, str, str]] = set()

        def _emit_node(nid: str, ntype: str) -> str:
            if nid in seen_nodes:
                return _safe(nid)
            seen_nodes.add(nid)
            shape = {
                "model": "((",
                "feature_view": "[",
                "feature_group": "[",
                "dataset": "[",
                "transform": "{{",
            }.get(ntype, "[")
            close = {
                "model": "))",
                "feature_view": "]",
                "feature_group": "]",
                "dataset": "]",
                "transform": "}}",
            }.get(ntype, "]")
            lines.append(f'    {_safe(nid)}{shape}"{nid}"{close}')
            return _safe(nid)

        # Upstream edges: source → target where target is closer to center.
        for n, depth in upstream:
            _emit_node(n["node_id"], n["node_type"])
        # Downstream edges.
        for n, depth in downstream:
            _emit_node(n["node_id"], n["node_type"])

        # Now emit edges (fetch all edges in the subgraph).
        with self._conn() as conn:
            all_ids = {node_id} | {n["node_id"] for n, _ in upstream} | {n["node_id"] for n, _ in downstream}
            for nid in all_ids:
                rows = conn.execute(
                    "SELECT source_id, target_id, relation FROM lineage_edges "
                    "WHERE source_id = ? OR target_id = ?",
                    (nid, nid),
                ).fetchall()
                for r in rows:
                    s, t, rel = r["source_id"], r["target_id"], r["relation"]
                    if s in all_ids and t in all_ids:
                        key = (s, t, rel)
                        if key in seen_edges:
                            continue
                        seen_edges.add(key)
                        lines.append(f'    {_safe(s)} -->|{rel}| {_safe(t)}')

        return "\n".join(lines)

    def _walk_with_depth(
        self, start: str, direction: str, max_depth: int
    ) -> list[tuple[dict[str, Any], int]]:
        """BFS walk returning (node, depth) pairs (excluding `start`)."""
        visited: set[str] = {start}
        results: list[tuple[dict[str, Any], int]] = []
        queue: deque[tuple[str, int]] = deque([(start, 0)])

        with self._conn() as conn:
            while queue:
                current, depth = queue.popleft()
                if depth >= max_depth:
                    continue
                if direction == "up":
                    rows = conn.execute(
                        "SELECT source_id FROM lineage_edges WHERE target_id = ?",
                        (current,),
                    ).fetchall()
                    neighbors = [r["source_id"] for r in rows]
                else:
                    rows = conn.execute(
                        "SELECT target_id FROM lineage_edges WHERE source_id = ?",
                        (current,),
                    ).fetchall()
                    neighbors = [r["target_id"] for r in rows]

                for nid in neighbors:
                    if nid in visited:
                        continue
                    visited.add(nid)
                    node_row = conn.execute(
                        "SELECT * FROM lineage_nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    if node_row:
                        d = dict(node_row)
                        d["metadata"] = json.loads(d["metadata"])
                        results.append((d, depth + 1))
                        queue.append((nid, depth + 1))
        return results


__all__ = ["FeatureLineage"]
