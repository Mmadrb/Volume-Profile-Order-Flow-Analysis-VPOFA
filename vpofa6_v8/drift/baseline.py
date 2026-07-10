"""
Drift baseline storage — snapshots of the reference distribution used by
`DataDriftDetector` and `ConceptDriftDetector`.

Baselines are persisted as parquet under `DRIFT_BASELINE_DIR`, one file per
model_id. Each baseline records:
  - feature names
  - per-feature summary statistics (mean, std, quantiles, dtype)
  - the parquet path of the actual reference rows
  - a content hash for tamper detection
  - the timestamp the baseline was captured
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from vpofa6_v8.config import DRIFT_BASELINE_DIR

logger = logging.getLogger(__name__)


class DriftBaseline:
    """
    Save / load / refresh drift-detection reference distributions.

    Storage layout:
        DRIFT_BASELINE_DIR/
            <model_id>/
                baseline.json     # metadata + per-feature stats
                baseline.parquet  # raw reference rows (capped at min_baseline_size)
    """

    def __init__(self, baseline_dir: Optional[Path] = None,
                 min_baseline_size: int = 1000,
                 max_baseline_size: int = 100_000) -> None:
        self.baseline_dir: Path = baseline_dir or DRIFT_BASELINE_DIR
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        self.min_baseline_size: int = min_baseline_size
        self.max_baseline_size: int = max_baseline_size

    # ── paths ──────────────────────────────────────────────────────────────
    def _dir_for(self, model_id: str) -> Path:
        return self.baseline_dir / model_id

    def _meta_path(self, model_id: str) -> Path:
        return self._dir_for(model_id) / "baseline.json"

    def _parquet_path(self, model_id: str) -> Path:
        return self._dir_for(model_id) / "baseline.parquet"

    # ── save ───────────────────────────────────────────────────────────────
    def save_baseline(self, features_df: pd.DataFrame, model_id: str,
                       extra_metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Snapshot `features_df` as the reference distribution for `model_id`.

        Returns the baseline metadata dict.
        """
        if features_df.empty:
            raise ValueError("features_df is empty — cannot save baseline")

        # Cap the snapshot size
        if len(features_df) > self.max_baseline_size:
            features_df = features_df.sample(self.max_baseline_size, random_state=0)

        d = self._dir_for(model_id)
        d.mkdir(parents=True, exist_ok=True)
        parquet_path = self._parquet_path(model_id)
        features_df.to_parquet(parquet_path, compression="snappy", index=False)

        # Per-feature stats
        feature_stats: dict[str, Any] = {}
        for col in features_df.columns:
            s = features_df[col]
            if pd.api.types.is_numeric_dtype(s):
                feature_stats[col] = {
                    "dtype": str(s.dtype),
                    "mean": float(s.mean()) if not s.isna().all() else None,
                    "std": float(s.std()) if not s.isna().all() else None,
                    "min": float(s.min()) if not s.isna().all() else None,
                    "max": float(s.max()) if not s.isna().all() else None,
                    "q05": float(s.quantile(0.05)) if not s.isna().all() else None,
                    "q50": float(s.quantile(0.50)) if not s.isna().all() else None,
                    "q95": float(s.quantile(0.95)) if not s.isna().all() else None,
                    "n_null": int(s.isna().sum()),
                }
            else:
                feature_stats[col] = {
                    "dtype": str(s.dtype),
                    "n_unique": int(s.nunique()),
                    "top_values": s.value_counts().head(5).to_dict(),
                }

        # Content hash
        sha = hashlib.sha256()
        with parquet_path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        artifact_sha = sha.hexdigest()

        meta = {
            "model_id": model_id,
            "n_rows": int(len(features_df)),
            "n_cols": int(features_df.shape[1]),
            "feature_names": list(features_df.columns),
            "feature_stats": feature_stats,
            "artifact_path": str(parquet_path),
            "artifact_sha256": artifact_sha,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "extra_metadata": extra_metadata or {},
        }
        with self._meta_path(model_id).open("w") as f:
            json.dump(meta, f, indent=2, default=str)

        logger.info("saved baseline for %s (%d rows, %d cols)",
                    model_id, len(features_df), features_df.shape[1])
        return meta

    # ── load ───────────────────────────────────────────────────────────────
    def load_baseline(self, model_id: str) -> dict[str, Any]:
        """
        Load baseline metadata. Returns an empty dict if not found.
        """
        p = self._meta_path(model_id)
        if not p.exists():
            logger.warning("no baseline found for %s", model_id)
            return {}
        with p.open() as f:
            return json.load(f)

    def load_baseline_df(self, model_id: str) -> Optional[pd.DataFrame]:
        """Load the raw reference rows."""
        meta = self.load_baseline(model_id)
        if not meta:
            return None
        path = Path(meta["artifact_path"])
        if not path.exists():
            return None
        return pd.read_parquet(path)

    # ── refresh ────────────────────────────────────────────────────────────
    def refresh_baseline(self, new_data: pd.DataFrame, model_id: str,
                          min_refresh_size: Optional[int] = None) -> dict[str, Any]:
        """
        Recompute the baseline using `new_data` (typically the most recent
        production window). Refuses if `new_data` is smaller than
        `min_baseline_size`.
        """
        min_size = min_refresh_size or self.min_baseline_size
        if len(new_data) < min_size:
            raise ValueError(
                f"refresh data too small: {len(new_data)} < {min_size}"
            )
        old_meta = self.load_baseline(model_id)
        new_meta = self.save_baseline(
            new_data, model_id,
            extra_metadata={
                "previous_sha256": old_meta.get("artifact_sha256"),
                "previous_captured_at": old_meta.get("captured_at"),
                "refresh_reason": "scheduled_refresh",
            },
        )
        return new_meta

    # ── list ───────────────────────────────────────────────────────────────
    def list_baselines(self) -> list[dict[str, Any]]:
        """List all stored baselines (model_id + capture timestamp)."""
        out: list[dict[str, Any]] = []
        if not self.baseline_dir.exists():
            return out
        for sub in self.baseline_dir.iterdir():
            if sub.is_dir():
                meta = self.load_baseline(sub.name)
                if meta:
                    out.append({
                        "model_id": sub.name,
                        "captured_at": meta.get("captured_at"),
                        "n_rows": meta.get("n_rows"),
                        "n_cols": meta.get("n_cols"),
                    })
        return out


__all__ = ["DriftBaseline"]
