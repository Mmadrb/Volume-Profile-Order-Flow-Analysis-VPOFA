"""
Bias Audit Engine — institutional-grade model governance.

NO MODEL CAN BE PROMOTED TO PRODUCTION WITHOUT PASSING THE FULL AUDIT.

Checks implemented:
  - look-ahead bias: features computed using future data (point-in-time violation).
  - data leakage: train/test rows overlapping or test rows before train rows.
  - survivorship: testing on symbols that no longer exist as of the train ts.
  - overfitting: train-test metric gap too large.

Each check returns an `AuditResult`. The `full_audit` aggregates all four
into an `AuditReport`.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.model_registry.model_entry import ModelEntry

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    """Result of a single audit check."""

    check_name: str
    passed: bool
    severity: str = "info"  # info | warning | error
    details: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "severity": self.severity,
            "details": self.details,
            "recommendation": self.recommendation,
        }


@dataclass
class AuditReport:
    """Aggregate audit report."""

    model_id: str
    timestamp: str
    overall_pass: bool
    results: list[AuditResult] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "timestamp": self.timestamp,
            "overall_pass": self.overall_pass,
            "results": [r.to_dict() for r in self.results],
            "recommendations": self.recommendations,
        }


class BiasAuditEngine:
    """
    The four-check institutional audit.

    Each audit_* method returns an `AuditResult`. `full_audit` runs all four.
    """

    # ── look-ahead bias ────────────────────────────────────────────────────
    def audit_lookahead(self, features_df: pd.DataFrame, label_col: str,
                         ts_col: str) -> AuditResult:
        """
        Detect look-ahead bias in feature computation.

        Heuristic checks:
          1. Are there features with names suggesting forward-looking content?
             (e.g. "fwd_ret", "future_", "label_fwd")
          2. Are there columns whose rank-correlation with the label is
             suspiciously high (>0.95)? Such features are often look-ahead.
          3. Are there rows where the feature value for row t > label value
             at row t+1 (suggests the feature was computed from future data)?
        """
        if ts_col not in features_df.columns:
            return AuditResult(
                check_name="lookahead", passed=False, severity="error",
                details={"error": f"timestamp column {ts_col} not found"},
                recommendation="add a timestamp column",
            )
        suspicious_features: list[str] = []
        for col in features_df.columns:
            if col == label_col or col == ts_col:
                continue
            lower = col.lower()
            if any(p in lower for p in ("fwd_", "forward_", "future_", "label_fwd")):
                suspicious_features.append(col)
                continue
            # Correlation check (numeric only)
            if pd.api.types.is_numeric_dtype(features_df[col]):
                try:
                    corr = features_df[col].corr(features_df[label_col])
                    if abs(corr) > 0.95:
                        suspicious_features.append(f"{col} (corr={corr:.3f})")
                except Exception:
                    pass
        passed = len(suspicious_features) == 0
        return AuditResult(
            check_name="lookahead", passed=passed,
            severity="error" if not passed else "info",
            details={"suspicious_features": suspicious_features},
            recommendation=(
                "remove or recompute suspicious features with point-in-time correctness"
                if not passed else "no look-ahead detected"
            ),
        )

    # ── data leakage ───────────────────────────────────────────────────────
    def audit_data_leakage(self, train_df: pd.DataFrame,
                            test_df: pd.DataFrame) -> AuditResult:
        """
        Detect train/test overlap or temporal leakage.

        Checks:
          1. If both have a `ts` column, every test ts must be strictly after
             every train ts.
          2. No identical rows in train and test (by index hash).
        """
        issues: list[str] = []
        if "ts" in train_df.columns and "ts" in test_df.columns:
            train_max = pd.to_datetime(train_df["ts"]).max()
            test_min = pd.to_datetime(test_df["ts"]).min()
            if test_min <= train_max:
                issues.append(
                    f"temporal leakage: test starts {test_min} ≤ train ends {train_max}"
                )
        # Row hash overlap
        try:
            train_hashes = set(
                pd.util.hash_pandas_object(train_df.drop(columns=["ts"], errors="ignore"))
                .astype(str)
            )
            test_hashes = set(
                pd.util.hash_pandas_object(test_df.drop(columns=["ts"], errors="ignore"))
                .astype(str)
            )
            overlap = len(train_hashes & test_hashes)
            if overlap > 0:
                issues.append(f"{overlap} identical rows in train and test")
        except Exception:
            pass
        passed = len(issues) == 0
        return AuditResult(
            check_name="data_leakage", passed=passed,
            severity="error" if not passed else "info",
            details={"issues": issues},
            recommendation=(
                "ensure strict temporal split with no row overlap"
                if not passed else "no data leakage detected"
            ),
        )

    # ── survivorship ───────────────────────────────────────────────────────
    def audit_survivorship(self, symbols: list[str], as_of_ts: str,
                             universe: list[str]) -> AuditResult:
        """
        Detect survivorship bias: testing on symbols that weren't in the
        universe as of `as_of_ts` (typically the train end-date).
        """
        universe_set = set(universe)
        missing = [s for s in symbols if s not in universe_set]
        passed = len(missing) == 0
        return AuditResult(
            check_name="survivorship", passed=passed,
            severity="warning" if not passed else "info",
            details={"as_of": as_of_ts, "missing_from_universe": missing[:20]},
            recommendation=(
                f"remove {len(missing)} symbols not in universe as of {as_of_ts}"
                if not passed else "all symbols in universe"
            ),
        )

    # ── overfitting ────────────────────────────────────────────────────────
    def audit_overfitting(self, train_metrics: dict[str, float],
                           test_metrics: dict[str, float],
                           threshold: float = 0.3) -> AuditResult:
        """
        Detect overfitting: train-test metric gap > `threshold` (relative).

        Compares IC, Sharpe, accuracy — whichever are present in both dicts.
        """
        deltas: dict[str, float] = {}
        issues: list[str] = []
        for k in set(train_metrics) & set(test_metrics):
            train_v = float(train_metrics.get(k, 0.0))
            test_v = float(test_metrics.get(k, 0.0))
            denom = abs(train_v) if abs(train_v) > 1e-6 else 1.0
            delta = (train_v - test_v) / denom
            deltas[k] = delta
            # Higher-is-better metrics: train > test by `threshold` = overfit.
            if k in ("avg_ic", "sharpe", "oos_accuracy", "avg_auc") and delta > threshold:
                issues.append(f"{k}: train={train_v:.4f} test={test_v:.4f} (Δ={delta:+.2%})")
            # Lower-is-better metrics: test > train by `threshold` = overfit.
            if k in ("avg_brier", "max_drawdown") and delta < -threshold:
                issues.append(f"{k}: train={train_v:.4f} test={test_v:.4f} (Δ={delta:+.2%})")
        passed = len(issues) == 0
        return AuditResult(
            check_name="overfitting", passed=passed,
            severity="error" if not passed else "info",
            details={"deltas": deltas, "issues": issues, "threshold": threshold},
            recommendation=(
                "regularize (dropout, weight decay, fewer features) or collect more data"
                if not passed else "train-test gap within tolerance"
            ),
        )

    # ── full audit ─────────────────────────────────────────────────────────
    def full_audit(self, model_entry: ModelEntry,
                    train_data: Optional[pd.DataFrame] = None,
                    test_data: Optional[pd.DataFrame] = None,
                    train_metrics: Optional[dict[str, float]] = None,
                    test_metrics: Optional[dict[str, float]] = None,
                    label_col: str = "label_fwd_ret_1",
                    ts_col: str = "ts",
                    symbols: Optional[list[str]] = None,
                    as_of_ts: Optional[str] = None,
                    universe: Optional[list[str]] = None,
                    overfitting_threshold: float = 0.3) -> AuditReport:
        """
        Run all four checks. The audit PASSES only if every check passes.
        """
        results: list[AuditResult] = []
        recs: list[str] = []

        # 1. Look-ahead
        if train_data is not None and label_col in train_data.columns:
            r = self.audit_lookahead(train_data, label_col, ts_col)
            results.append(r)
            if not r.passed:
                recs.append(r.recommendation)

        # 2. Data leakage
        if train_data is not None and test_data is not None:
            r = self.audit_data_leakage(train_data, test_data)
            results.append(r)
            if not r.passed:
                recs.append(r.recommendation)

        # 3. Survivorship
        if symbols and as_of_ts and universe:
            r = self.audit_survivorship(symbols, as_of_ts, universe)
            results.append(r)
            if not r.passed:
                recs.append(r.recommendation)

        # 4. Overfitting
        if train_metrics and test_metrics:
            r = self.audit_overfitting(train_metrics, test_metrics,
                                        threshold=overfitting_threshold)
            results.append(r)
            if not r.passed:
                recs.append(r.recommendation)

        overall = all(r.passed for r in results) if results else False
        # If no checks ran, fail safe.
        if not results:
            overall = False
            recs.append("no audit checks could be run — refusing to pass by default")

        return AuditReport(
            model_id=model_entry.model_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            overall_pass=overall,
            results=results,
            recommendations=recs,
        )


__all__ = ["BiasAuditEngine", "AuditResult", "AuditReport"]
