"""
Data Drift Detection — distributional shift detection on input features.

Methods implemented:
  - PSI (Population Stability Index) — common industry threshold 0.20.
    Reference: Yurdakul (2018), "Statistical Properties of Population
    Stability Index" — https://www.lexjansen.com/wuss/2018/130_Final_Paper_PDF.pdf
  - Kolmogorov-Smirnov test — non-parametric, two-sample.
    Reference: Kolmogorov (1933); Smirnov (1948).
  - Chi-squared test — for categorical features.
    Reference: Pearson (1900).
  - Wasserstein distance (Earth Mover's Distance) — Kantorovich (1942).
  - Energy distance — Székely & Rizzo (2013).

All methods are pure functions on `pd.Series` / `pd.DataFrame`. They return
either a scalar score or a (statistic, p_value) tuple.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class FeatureDriftResult:
    """Per-feature drift result."""

    feature: str
    method: str
    score: float
    p_value: Optional[float] = None
    threshold: Optional[float] = None
    is_drifted: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DriftReport:
    """Aggregated drift report across features."""

    model_id: Optional[str] = None
    drift_type: str = "data"  # data | concept | performance
    overall_drift: bool = False
    feature_results: list[FeatureDriftResult] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    timestamp: Optional[str] = None
    correction_method: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "drift_type": self.drift_type,
            "overall_drift": self.overall_drift,
            "feature_results": [
                {
                    "feature": r.feature,
                    "method": r.method,
                    "score": r.score,
                    "p_value": r.p_value,
                    "threshold": r.threshold,
                    "is_drifted": r.is_drifted,
                }
                for r in self.feature_results
            ],
            "recommended_actions": self.recommended_actions,
            "timestamp": self.timestamp,
            "correction_method": self.correction_method,
        }


class DataDriftDetector:
    """
    Data-distribution drift detection.

    Each method returns (score, is_drifted) or (statistic, p_value, is_drifted).
    The `detect()` method runs every enabled method on every feature and
    aggregates into a `DriftReport`.
    """

    def __init__(self, psi_threshold: float = 0.20,
                 ks_p_value_threshold: float = 0.05,
                 chi2_p_value_threshold: float = 0.05,
                 wd_threshold: float = 0.10,
                 methods: Optional[list[str]] = None) -> None:
        self.psi_threshold: float = psi_threshold
        self.ks_p_value_threshold: float = ks_p_value_threshold
        self.chi2_p_value_threshold: float = chi2_p_value_threshold
        self.wd_threshold: float = wd_threshold
        self.methods: list[str] = methods or ["psi", "ks", "wd"]

    # ── PSI ────────────────────────────────────────────────────────────────
    def psi(self, reference: pd.Series, current: pd.Series, buckets: int = 10) -> float:
        """
        Population Stability Index.

        PSI = Σ (p_curr_i - p_ref_i) * ln(p_curr_i / p_ref_i)

        Thresholds (industry standard):
            < 0.10  — no significant drift
            0.10-0.20 — moderate drift, monitor
            > 0.20 — significant drift, retrain

        Reference: Yurdakul (2018).
        """
        ref = reference.dropna().values
        cur = current.dropna().values
        if len(ref) == 0 or len(cur) == 0:
            return 0.0
        # Use quantile-based bucketing on the reference, then count current.
        # Bucket edges: include -inf, +inf to capture outliers in current.
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, buckets + 1)))
        if len(edges) < 3:
            # Constant or near-constant feature — fall back to single-bucket.
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        ref_pct = ref_counts / max(ref_counts.sum(), 1)
        cur_pct = cur_counts / max(cur_counts.sum(), 1)
        # Add tiny epsilon to avoid log(0).
        eps = 1e-6
        ref_pct = np.clip(ref_pct, eps, None)
        cur_pct = np.clip(cur_pct, eps, None)
        return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    # ── Kolmogorov-Smirnov ─────────────────────────────────────────────────
    def ks_test(self, reference: pd.Series, current: pd.Series) -> tuple[float, float]:
        """
        Two-sample Kolmogorov-Smirnov test.

        Returns (statistic, p_value).
        Drift flagged if p_value < `ks_p_value_threshold` (default 0.05).

        Reference: Kolmogorov (1933); Smirnov (1948).
        """
        ref = reference.dropna().values
        cur = current.dropna().values
        if len(ref) < 2 or len(cur) < 2:
            return 0.0, 1.0
        stat, p = stats.ks_2samp(ref, cur)
        return float(stat), float(p)

    # ── Chi-squared ────────────────────────────────────────────────────────
    def chi2_test(self, reference: pd.Series, current: pd.Series) -> tuple[float, float]:
        """
        Pearson chi-squared test for categorical features.

        Returns (statistic, p_value).
        Reference: Pearson (1900).
        """
        ref = reference.dropna().astype(str)
        cur = current.dropna().astype(str)
        if len(ref) == 0 or len(cur) == 0:
            return 0.0, 1.0
        categories = sorted(set(ref.unique()) | set(cur.unique()))
        ref_counts = ref.value_counts().reindex(categories, fill_value=0).values
        cur_counts = cur.value_counts().reindex(categories, fill_value=0).values
        # Build contingency table
        try:
            chi2, p, _, _ = stats.chi2_contingency(np.array([ref_counts, cur_counts]))
            return float(chi2), float(p)
        except Exception:
            return 0.0, 1.0

    # ── Wasserstein distance ───────────────────────────────────────────────
    def wasserstein_distance(self, reference: pd.Series, current: pd.Series) -> float:
        """
        Wasserstein-1 (Earth Mover's Distance).

        Reference: Kantorovich (1942); Vallender (1974) for the 1-D closed form.
        """
        ref = reference.dropna().values
        cur = current.dropna().values
        if len(ref) == 0 or len(cur) == 0:
            return 0.0
        return float(stats.wasserstein_distance(ref, cur))

    # ── Energy distance ────────────────────────────────────────────────────
    def energy_distance(self, reference: pd.Series, current: pd.Series) -> float:
        """
        Energy distance (Székely & Rizzo, 2013):
            E = 2*E|X-Y| - E|X-X'| - E|Y-Y'|
        where X, X' ~ reference and Y, Y' ~ current.
        """
        ref = reference.dropna().values
        cur = current.dropna().values
        n, m = len(ref), len(cur)
        if n < 2 or m < 2:
            return 0.0
        # Subsample to keep O(n^2) tractable.
        if n > 500:
            ref = np.random.default_rng(0).choice(ref, 500, replace=False)
            n = 500
        if m > 500:
            cur = np.random.default_rng(1).choice(cur, 500, replace=False)
            m = 500
        # E|X-Y|
        dxy = np.mean(np.abs(ref[:, None] - cur[None, :]))
        # E|X-X'|
        dxx = np.mean(np.abs(ref[:, None] - ref[None, :]))
        # E|Y-Y'|
        dyy = np.mean(np.abs(cur[:, None] - cur[None, :]))
        return float(2.0 * dxy - dxx - dyy)

    # ── aggregated detection ──────────────────────────────────────────────
    def detect(self, reference_df: pd.DataFrame, current_df: pd.DataFrame,
               features: Optional[list[str]] = None,
               model_id: Optional[str] = None,
               correction_method: Optional[str] = None) -> DriftReport:
        """
        Run every enabled method on every feature, return a `DriftReport`.

        If `correction_method` is provided, applies multiple-testing
        correction via `vpofa6_v8.drift.multiple_testing.MultipleTestingCorrection`.
        """
        from datetime import datetime, timezone

        features = features or [
            c for c in reference_df.columns if c in current_df.columns
        ]
        results: list[FeatureDriftResult] = []
        p_values_for_correction: list[float] = []

        for feat in features:
            ref = reference_df[feat]
            cur = current_df[feat]
            # Heuristic: if dtype is numeric, use PSI/KS/WD; if categorical, chi2.
            is_numeric = pd.api.types.is_numeric_dtype(ref)
            methods_for_feat = self.methods if is_numeric else ["chi2"]

            for method in methods_for_feat:
                try:
                    if method == "psi":
                        score = self.psi(ref, cur)
                        is_drift = score > self.psi_threshold
                        results.append(FeatureDriftResult(
                            feature=feat, method="psi", score=score,
                            threshold=self.psi_threshold, is_drifted=is_drift,
                        ))
                    elif method == "ks":
                        stat, p = self.ks_test(ref, cur)
                        p_values_for_correction.append(p)
                        is_drift = p < self.ks_p_value_threshold
                        results.append(FeatureDriftResult(
                            feature=feat, method="ks", score=stat, p_value=p,
                            threshold=self.ks_p_value_threshold, is_drifted=is_drift,
                        ))
                    elif method == "chi2":
                        stat, p = self.chi2_test(ref, cur)
                        p_values_for_correction.append(p)
                        is_drift = p < self.chi2_p_value_threshold
                        results.append(FeatureDriftResult(
                            feature=feat, method="chi2", score=stat, p_value=p,
                            threshold=self.chi2_p_value_threshold, is_drifted=is_drift,
                        ))
                    elif method in ("wd", "wasserstein"):
                        score = self.wasserstein_distance(ref, cur)
                        is_drift = score > self.wd_threshold
                        results.append(FeatureDriftResult(
                            feature=feat, method="wasserstein", score=score,
                            threshold=self.wd_threshold, is_drifted=is_drift,
                        ))
                    elif method in ("energy", "ed"):
                        score = self.energy_distance(ref, cur)
                        # No canonical threshold; use wd_threshold as a proxy.
                        is_drift = score > self.wd_threshold
                        results.append(FeatureDriftResult(
                            feature=feat, method="energy", score=score,
                            threshold=self.wd_threshold, is_drifted=is_drift,
                        ))
                except Exception as exc:
                    logger.warning("drift method %s failed on %s: %s", method, feat, exc)

        # Multiple-testing correction
        if correction_method and p_values_for_correction:
            from vpofa6_v8.drift.multiple_testing import MultipleTestingCorrection
            corr = MultipleTestingCorrection()
            method_map = {
                "bonferroni": corr.bonferroni,
                "bh": corr.benjamini_hochberg,
                "holm": corr.holm_bonferroni,
                "by": corr.benjamini_yekutieli,
            }
            fn = method_map.get(correction_method.lower())
            if fn is not None:
                reject_flags = fn(p_values_for_correction, alpha=0.05)
                # Apply only to results with p_values (KS / chi2), in order.
                idx = 0
                for r in results:
                    if r.p_value is not None and idx < len(reject_flags):
                        r.is_drifted = bool(reject_flags[idx])
                        idx += 1

        overall = any(r.is_drifted for r in results)
        actions: list[str] = []
        if overall:
            drifted_feats = sorted({r.feature for r in results if r.is_drifted})
            actions.append(
                f"retrain model — drift detected on {len(drifted_feats)} features: "
                f"{', '.join(drift_feats[:10])}"
            )
            actions.append("refresh drift baseline using most recent window")
        else:
            actions.append("no drift — continue current model")

        return DriftReport(
            model_id=model_id,
            drift_type="data",
            overall_drift=overall,
            feature_results=results,
            recommended_actions=actions,
            timestamp=datetime.now(timezone.utc).isoformat(),
            correction_method=correction_method,
        )


__all__ = [
    "DataDriftDetector",
    "DriftReport",
    "FeatureDriftResult",
]
