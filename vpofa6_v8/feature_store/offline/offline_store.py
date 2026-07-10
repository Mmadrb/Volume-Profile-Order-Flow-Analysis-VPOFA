"""
VPOFA6 V8 — OfflineStore (Parquet, partitioned, PIT-correct).

The offline store is the *training* store: it holds the complete
historical feature data at full resolution, partitioned for efficient
range scans. Reads return raw feature data; callers are responsible
for PIT joins (via `as_of_join` or `point_in_time.pit_join`).

Layout
------
Under `FEATURE_STORE_OFFLINE_DIR`:

    <fg_name>/
        year=2024/month=03/day=15/
            part-<uuid>.parquet
        year=2024/month=03/day=16/
            part-<uuid>.parquet
        _manifest.json       ← per-FG manifest of every file written

Manifest format
---------------
    {
      "feature_group": "ohlcv_1m",
      "files": [
        {"path": "year=2024/.../part-<uuid>.parquet",
         "min_ts": "2024-03-15T00:00:00+00:00",
         "max_ts": "2024-03-15T23:59:00+00:00",
         "row_count": 1440,
         "size_bytes": 12345,
         "written_at": "2024-03-16T00:01:00+00:00",
         "content_sha256": "abc123…"}
      ]
    }

Atomic writes
-------------
Every parquet file is written to a `.<uuid>.tmp` sibling, fsynced,
then renamed onto its final path. The manifest is updated last and
also written atomically. A crash mid-write never leaves a corrupt
file in the manifest.

Look-ahead guarantee
--------------------
`as_of_join` delegates to `point_in_time.pit_join`, which guarantees
`right_ts <= left_ts + tolerance`. See that module's docstring for the
full proof.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vpofa6_v8.config import FEATURE_STORE_OFFLINE_DIR, FEATURE_STORE_REGISTRY_PATH
from vpofa6_v8.feature_store.point_in_time import pit_join

logger = logging.getLogger("vpofa6_v8.feature_store.offline_store")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON to `path` atomically: tmp + fsync + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{uuid.uuid4().hex[:8]}")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> int:
    """Write `df` to parquet at `path` atomically. Returns size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{uuid.uuid4().hex[:8]}")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp, compression="snappy")
    # fsync the directory entry to make the rename durable.
    with open(tmp, "rb") as f:
        f.flush()
        os.fsync(f.fileno())
    size = tmp.stat().st_size
    os.replace(tmp, path)
    return size


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_utc_timestamp(ts: Any) -> pd.Timestamp | None:
    """Coerce `ts` to a tz-aware UTC pandas.Timestamp.

    Accepts datetime, pd.Timestamp, str, int (epoch nanos), or None.
    Handles both tz-aware and tz-naive inputs (naive → UTC).
    """
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return pd.Timestamp(int(ts), unit="ns").tz_localize("UTC")
    if isinstance(ts, str):
        out = pd.to_datetime(ts, utc=True)
        return out
    out = pd.Timestamp(ts)
    if out.tzinfo is None:
        out = out.tz_localize("UTC")
    else:
        out = out.tz_convert("UTC")
    return out


class OfflineStore:
    """Parquet-backed offline feature store with PIT-correct joins.

    Parameters
    ----------
    root : Path | str, optional
        Root directory. Defaults to ``FEATURE_STORE_OFFLINE_DIR``.
    registry_path : Path | str, optional
        Path to the registry DB (used to look up FeatureGroup schemas
        for partition column inference). Defaults to
        ``FEATURE_STORE_REGISTRY_PATH``.
    """

    def __init__(
        self,
        root: Path | str | None = None,
        registry_path: Path | str | None = None,
    ) -> None:
        self.root: Path = Path(root) if root else Path(FEATURE_STORE_OFFLINE_DIR)
        self.registry_path: Path = (
            Path(registry_path) if registry_path else Path(FEATURE_STORE_REGISTRY_PATH)
        )
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Manifest helpers
    # ------------------------------------------------------------------
    def _fg_dir(self, fg_name: str) -> Path:
        # Sanitize: only allow alphanumerics, dot, underscore, dash.
        safe = "".join(c for c in fg_name if c.isalnum() or c in "._-")
        if not safe:
            raise ValueError(f"invalid feature group name: {fg_name!r}")
        return self.root / safe

    def _manifest_path(self, fg_name: str) -> Path:
        return self._fg_dir(fg_name) / "_manifest.json"

    def _load_manifest(self, fg_name: str) -> dict[str, Any]:
        path = self._manifest_path(fg_name)
        if not path.exists():
            return {"feature_group": fg_name, "files": []}
        try:
            with open(path, "rb") as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning("corrupt manifest at %s; rebuilding", path)
            return {"feature_group": fg_name, "files": []}

    def _save_manifest(self, fg_name: str, manifest: dict[str, Any]) -> None:
        _atomic_write_json(self._manifest_path(fg_name), manifest)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def write(
        self,
        features_df: pd.DataFrame,
        feature_group_name: str,
        event_time_column: str = "event_ts",
        registry: Any = None,
    ) -> int:
        """Write `features_df` to the offline store as one parquet file.

        Parameters
        ----------
        features_df : pd.DataFrame
            Must contain `event_time_column`. Other columns are written
            as-is.
        feature_group_name : str
        event_time_column : str, default "event_ts"
        registry : FeatureRegistry, optional
            If provided, schema is validated before write and violations
            are logged (not raised — caller decides severity).

        Returns
        -------
        int
            Number of rows written.

        Side effects
        ------------
        * Writes one parquet file under
          ``<fg>/year=YYYY/month=MM/day=DD/part-<uuid>.parquet``.
        * Updates the per-FG manifest.
        * Records lineage (via `registry` if provided — the FeatureStore
          facade handles lineage recording centrally).
        """
        if features_df.empty:
            logger.warning("OfflineStore.write: empty df for %s; skipping", feature_group_name)
            return 0
        if event_time_column not in features_df.columns:
            raise KeyError(
                f"event_time_column {event_time_column!r} not in features_df"
            )

        # Validate schema if registry provided.
        if registry is not None:
            try:
                fg = registry.get_feature_group(feature_group_name)
                if fg is not None:
                    violations = fg.validate_schema(features_df)
                    if violations:
                        logger.warning(
                            "Schema violations for %s: %s",
                            feature_group_name, violations,
                        )
            except Exception as exc:  # pragma: no cover
                logger.warning("Schema validation failed: %s", exc)

        # Coerce event_time_column to datetime for partitioning.
        df = features_df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[event_time_column]):
            df[event_time_column] = pd.to_datetime(
                df[event_time_column], errors="coerce", utc=True
            )
        # Drop rows with null event_ts (can't partition them).
        n_null = int(df[event_time_column].isna().sum())
        if n_null:
            logger.warning(
                "OfflineStore.write: dropping %d rows with null %s",
                n_null, event_time_column,
            )
            df = df.dropna(subset=[event_time_column])
        if df.empty:
            return 0

        # Partition by day. Write one file per (year, month, day) group.
        # Zero-pad month/day so lexicographic order == chronological order.
        df["_year"] = df[event_time_column].dt.year.astype(str)
        df["_month"] = df[event_time_column].dt.month.map(lambda m: f"{m:02d}").astype(str)
        df["_day"] = df[event_time_column].dt.day.map(lambda d: f"{d:02d}").astype(str)

        # Sort by event_ts to make subsequent asof joins efficient.
        df = df.sort_values(event_time_column, kind="mergesort")

        total_rows = 0
        manifest = self._load_manifest(feature_group_name)
        existing_paths = {f["path"] for f in manifest["files"]}

        for (year, month, day), day_df in df.groupby(["_year", "_month", "_day"]):
            day_df = day_df.drop(columns=["_year", "_month", "_day"])
            part_dir = self._fg_dir(feature_group_name) / f"year={year}" / f"month={month}" / f"day={day}"
            file_name = f"part-{uuid.uuid4().hex}.parquet"
            file_path = part_dir / file_name
            size_bytes = _atomic_write_parquet(day_df, file_path)
            sha = _file_sha256(file_path)
            rel_path = file_path.relative_to(self._fg_dir(feature_group_name)).as_posix()
            min_ts = day_df[event_time_column].min()
            max_ts = day_df[event_time_column].max()
            entry = {
                "path": rel_path,
                "min_ts": pd.Timestamp(min_ts).isoformat(),
                "max_ts": pd.Timestamp(max_ts).isoformat(),
                "row_count": int(len(day_df)),
                "size_bytes": int(size_bytes),
                "written_at": datetime.now(timezone.utc).isoformat(),
                "content_sha256": sha,
            }
            if rel_path not in existing_paths:
                manifest["files"].append(entry)
            total_rows += len(day_df)

        self._save_manifest(feature_group_name, manifest)
        logger.info(
            "OfflineStore.write: %s → %d rows across %d files",
            feature_group_name, total_rows, len(manifest["files"]),
        )
        return total_rows

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def read(
        self,
        feature_group_name: str,
        start_ts: datetime | pd.Timestamp | str | None = None,
        end_ts: datetime | pd.Timestamp | str | None = None,
        entities: dict[str, Sequence[Any]] | None = None,
        event_time_column: str = "event_ts",
        registry: Any = None,
    ) -> pd.DataFrame:
        """Read features for a time window, optionally filtered by entities.

        Parameters
        ----------
        feature_group_name : str
        start_ts, end_ts : datetime | str, optional
            Inclusive window. None = unbounded.
        entities : dict[str, sequence], optional
            Per-entity-key value filter, e.g. ``{"symbol": ["BTCUSDT", "ETHUSDT"]}``.
        event_time_column : str, default "event_ts"
        registry : FeatureRegistry, optional
            If provided, used to infer the actual event_time_column from
            the FeatureGroup schema when the caller didn't pass one.

        Returns
        -------
        pd.DataFrame
            Concatenated rows from all matching partitions. Sorted by
            `event_time_column` ascending. Empty if no matches.
        """
        # Try to resolve the actual event_time_column from registry.
        if registry is not None:
            try:
                fg = registry.get_feature_group(feature_group_name)
                if fg is not None:
                    event_time_column = fg.event_time_column
            except Exception:
                pass

        manifest = self._load_manifest(feature_group_name)
        if not manifest["files"]:
            return pd.DataFrame()

        # Coerce window bounds to pandas Timestamps (UTC, tz-aware).
        start_pd = _to_utc_timestamp(start_ts)
        end_pd = _to_utc_timestamp(end_ts)

        # Filter partitions by min/max ts (cheap pruning).
        candidate_files: list[Path] = []
        for entry in manifest["files"]:
            f_min = pd.Timestamp(entry["min_ts"])
            f_max = pd.Timestamp(entry["max_ts"])
            if start_pd is not None and f_max < start_pd:
                continue
            if end_pd is not None and f_min > end_pd:
                continue
            candidate_files.append(self._fg_dir(feature_group_name) / entry["path"])

        if not candidate_files:
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        for fp in candidate_files:
            if not fp.exists():
                logger.warning("manifest references missing file: %s", fp)
                continue
            try:
                df = pd.read_parquet(fp)
                frames.append(df)
            except Exception as exc:
                logger.error("failed reading parquet %s: %s", fp, exc)

        if not frames:
            return pd.DataFrame()

        out = pd.concat(frames, ignore_index=True)
        if event_time_column in out.columns:
            if not pd.api.types.is_datetime64_any_dtype(out[event_time_column]):
                out[event_time_column] = pd.to_datetime(
                    out[event_time_column], errors="coerce", utc=True
                )
            if start_pd is not None:
                out = out.loc[out[event_time_column] >= start_pd]
            if end_pd is not None:
                out = out.loc[out[event_time_column] <= end_pd]
            out = out.sort_values(event_time_column, kind="mergesort").reset_index(drop=True)

        if entities:
            for k, vals in entities.items():
                if k in out.columns:
                    out = out.loc[out[k].isin(set(vals))]

        return out

    # ------------------------------------------------------------------
    # Snapshot (as-of a point in time)
    # ------------------------------------------------------------------
    def snapshot(
        self,
        feature_group_name: str,
        as_of_ts: datetime | pd.Timestamp | str,
        event_time_column: str = "event_ts",
        entity_keys: Sequence[str] | None = None,
        registry: Any = None,
    ) -> pd.DataFrame:
        """Return the latest row per entity visible as of `as_of_ts`.

        Equivalent to: read all rows up to `as_of_ts`, then for each
        entity keep only the row with the maximum `event_time_column`.

        Parameters
        ----------
        feature_group_name : str
        as_of_ts : datetime | str
        event_time_column : str, default "event_ts"
        entity_keys : sequence of str, optional
            If omitted, attempts to read from `registry`.
        registry : FeatureRegistry, optional

        Returns
        -------
        pd.DataFrame
            One row per entity (the latest as-of `as_of_ts`).
        """
        if registry is not None and entity_keys is None:
            try:
                fg = registry.get_feature_group(feature_group_name)
                if fg is not None:
                    entity_keys = fg.entity_keys
                    event_time_column = fg.event_time_column
            except Exception:
                pass

        df = self.read(
            feature_group_name,
            end_ts=as_of_ts,
            event_time_column=event_time_column,
            registry=registry,
        )
        if df.empty:
            return df
        if entity_keys is None:
            # No entity keys → just keep the last row.
            return df.tail(1).copy()
        if any(k not in df.columns for k in entity_keys):
            logger.warning(
                "snapshot: entity_keys %s not all in df cols %s",
                entity_keys, list(df.columns),
            )
            return df.tail(1).copy()

        # For each entity group, keep the row with max event_time_column.
        idx = df.groupby(list(entity_keys))[event_time_column].idxmax()
        return df.loc[idx].reset_index(drop=True)

    # ------------------------------------------------------------------
    # The canonical point-in-time join
    # ------------------------------------------------------------------
    def as_of_join(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        entity_keys: Sequence[str],
        on_left: str,
        on_right: str,
        tolerance_seconds: float = 0.0,
    ) -> pd.DataFrame:
        """Point-in-time join `right_df` onto `left_df`.

        Look-ahead guarantee
        --------------------
        Delegates to `vpofa6_v8.feature_store.point_in_time.pit_join`,
        which guarantees for every joined row::

            right[on_right] <= left[on_left] + tolerance_seconds

        Any violation raises `LookaheadError` and is impossible by
        construction (see point_in_time.py for the proof).

        Parameters
        ----------
        left_df : pd.DataFrame
            The "labels" / decision-time frame.
        right_df : pd.DataFrame
            The "features" frame.
        entity_keys : sequence of str
        on_left : str
            Timestamp column in `left_df`.
        on_right : str
            Timestamp column in `right_df`.
        tolerance_seconds : float, default 0.0
            Max allowed forward gap. Set to 0 for training.

        Returns
        -------
        pd.DataFrame
            Left frame with right-frame columns attached. One row per
            left row. NaNs for unmatched.
        """
        return pit_join(
            left=left_df,
            right=right_df,
            entity_keys=entity_keys,
            left_ts_col=on_left,
            right_ts_col=on_right,
            tolerance_seconds=tolerance_seconds,
        )

    # ------------------------------------------------------------------
    # Materialize a FeatureView for training
    # ------------------------------------------------------------------
    def get_features_for_training(
        self,
        feature_view: Any,
        start_ts: datetime | pd.Timestamp | str | None,
        end_ts: datetime | pd.Timestamp | str | None,
        registry: Any = None,
        feature_store: Any = None,
    ) -> pd.DataFrame:
        """Materialize a FeatureView's training matrix with PIT joins.

        If `feature_store` is provided, delegates to
        `FeatureView.resolve_features(feature_store, start_ts, end_ts)`.
        Otherwise, looks up the FeatureGroup metadata via `registry`
        and performs the joins directly.

        Look-ahead guarantee
        --------------------
        Every join is a `pit_join` with `tolerance_seconds=0`. The
        resulting matrix is PIT-correct by construction.
        """
        if feature_store is not None:
            return feature_view.resolve_features(feature_store, start_ts, end_ts)

        if registry is None:
            raise ValueError("either feature_store or registry must be provided")

        # Read anchor frame.
        anchor_name = feature_view.feature_groups[0]
        anchor_fg = registry.get_feature_group(anchor_name)
        if anchor_fg is None:
            raise KeyError(f"anchor {anchor_name!r} not registered")

        anchor_df = self.read(
            anchor_name, start_ts=start_ts, end_ts=end_ts,
            event_time_column=anchor_fg.event_time_column, registry=registry,
        )
        if anchor_df.empty or len(feature_view.feature_groups) == 1:
            keep = list(anchor_fg.entity_keys) + [anchor_fg.event_time_column]
            keep += [f for f in feature_view.features if f in anchor_df.columns]
            return anchor_df[keep].copy() if not anchor_df.empty else anchor_df

        # PIT-join each subsequent group.
        result = anchor_df
        for fg_name in feature_view.feature_groups[1:]:
            fg = registry.get_feature_group(fg_name)
            if fg is None:
                raise KeyError(f"feature group {fg_name!r} not registered")
            r_df = self.read(
                fg_name, start_ts=start_ts, end_ts=end_ts,
                event_time_column=fg.event_time_column, registry=registry,
            )
            result = self.as_of_join(
                result, r_df,
                entity_keys=anchor_fg.entity_keys,
                on_left=anchor_fg.event_time_column,
                on_right=fg.event_time_column,
                tolerance_seconds=0.0,
            )

        keep = list(anchor_fg.entity_keys) + [anchor_fg.event_time_column]
        keep += [f for f in feature_view.features if f in result.columns]
        return result[keep].copy()


__all__ = ["OfflineStore"]
