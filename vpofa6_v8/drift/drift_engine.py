"""
Drift Engine — facade that aggregates data + concept + performance drift
into a single `should_retrain(model_id)` signal.

This is the entry point used by the MLOps orchestrator and the
Monitoring agent.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from vpofa6_v8.config import DRIFT_REPORTS_DIR, DriftConfig
from vpofa6_v8.drift.baseline import DriftBaseline
from vpofa6_v8.drift.concept_drift import ConceptDriftDetector
from vpofa6_v8.drift.data_drift import DataDriftDetector, DriftReport
from vpofa6_v8.drift.performance_drift import PerformanceDriftDetector

logger = logging.getLogger(__name__)


class DriftEngine:
    """
    Facade over the three drift-detection layers + baseline storage.

    Usage:
        engine = DriftEngine(config=DRIFT)
        report = engine.check_data_drift(current_df=df, model_id="abc123")
        should, reason = engine.should_retrain(model_id="abc123")
    """

    def __init__(self, config: Any = None,
                 reports_dir: Optional[Path] = None) -> None:
        self.config: Any = config or DriftConfig()
        self.reports_dir: Path = reports_dir or DRIFT_REPORTS_DIR
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Wire up sub-detectors from config
        self.data_detector = DataDriftDetector(
            psi_threshold=getattr(self.config, "psi_threshold", 0.20),
            ks_p_value_threshold=getattr(self.config, "ks_p_value_threshold", 0.05),
            chi2_p_value_threshold=getattr(self.config, "chi2_p_value_threshold", 0.05),
            wd_threshold=getattr(self.config, "wd_threshold", 0.10),
        )
        self.concept_detector = ConceptDriftDetector()
        self.perf_detector = PerformanceDriftDetector(
            ic_decay_threshold=getattr(self.config, "ic_decay_threshold", 0.5),
            sharpe_decay_threshold=getattr(self.config, "sharpe_decay_threshold", 0.5),
        )
        self.baseline = DriftBaseline()
        self._last_reports: dict[str, DriftReport] = {}

        self.correction_method: str = getattr(self.config, "correction_method", "bonferroni")
        self.adwin_delta: float = getattr(self.config, "adwin_delta", 0.002)
        self.page_hinkley_threshold: float = getattr(self.config, "page_hinkley_threshold", 50.0)

    # ── data drift ─────────────────────────────────────────────────────────
    def check_data_drift(self, current_df: pd.DataFrame, model_id: str,
                          features: Optional[list[str]] = None) -> DriftReport:
        """Compare current feature distribution against the saved baseline."""
        ref = self.baseline.load_baseline_df(model_id)
        if ref is None or ref.empty:
            logger.warning("no baseline for %s — skipping data drift", model_id)
            return DriftReport(
                model_id=model_id, drift_type="data", overall_drift=False,
                recommended_actions=["no baseline — initialize drift baseline"],
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        report = self.data_detector.detect(
            reference_df=ref, current_df=current_df,
            features=features or list(ref.columns),
            model_id=model_id,
            correction_method=self.correction_method,
        )
        self._persist_report(report, suffix="data")
        self._last_reports[f"{model_id}:data"] = report
        return report

    # ── concept drift ──────────────────────────────────────────────────────
    def check_concept_drift(self, recent_predictions: list,
                              recent_labels: list,
                              model_id: str,
                              method: str = "adwin") -> DriftReport:
        """
        Run concept drift detection on the per-sample error stream
        |prediction - label|.
        """
        from vpofa6_v8.drift.data_drift import FeatureDriftResult

        if len(recent_predictions) != len(recent_labels):
            raise ValueError("predictions and labels must have same length")
        errors = [abs(float(p) - float(y)) for p, y in zip(recent_predictions, recent_labels)]
        drifts, warnings = self.concept_detector.detect(
            errors, method=method,
            delta=self.adwin_delta,
            threshold=self.page_hinkley_threshold,
        )
        report = DriftReport(
            model_id=model_id, drift_type="concept",
            overall_drift=bool(drifts),
            feature_results=[
                FeatureDriftResult(
                    feature="error_stream", method=method,
                    score=float(d), is_drifted=True,
                )
                for d in drifts[:100]
            ],
            recommended_actions=(
                ["retrain model — concept drift detected at indices " +
                 ", ".join(str(d) for d in drifts[:10])]
                if drifts else ["no concept drift"]
            ),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._persist_report(report, suffix="concept")
        self._last_reports[f"{model_id}:concept"] = report
        return report

    # ── performance drift ──────────────────────────────────────────────────
    def check_performance_drift(self, recent_metrics: dict[str, Any],
                                  model_id: str) -> DriftReport:
        """Run performance-drift checks (IC, Sharpe, Brier, calibration)."""
        report = self.perf_detector.detect(recent_metrics, model_id=model_id)
        self._persist_report(report, suffix="performance")
        self._last_reports[f"{model_id}:performance"] = report
        return report

    # ── aggregate ──────────────────────────────────────────────────────────
    def should_retrain(self, model_id: str) -> tuple[bool, str]:
        """
        Aggregate every available drift signal for `model_id`.

        Returns (should_retrain: bool, reason: str).
        Retrains if ANY of:
          - data drift: any feature drifted
          - concept drift: any drift index in the error stream
          - performance drift: any metric decayed
        """
        reasons: list[str] = []
        for kind in ("data", "concept", "performance"):
            r = self._last_reports.get(f"{model_id}:{kind}")
            if r and r.overall_drift:
                drifted = [fr.feature for fr in r.feature_results if fr.is_drifted]
                reasons.append(f"{kind}: {len(drifted)} drifted ({','.join(drifted[:5])})")
        if reasons:
            return True, "; ".join(reasons)
        return False, "no drift detected across data / concept / performance layers"

    # ── persistence ────────────────────────────────────────────────────────
    def _persist_report(self, report: DriftReport, suffix: str) -> None:
        try:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            model = report.model_id or "unknown"
            path = self.reports_dir / f"{model}_{suffix}_{ts}.json"
            with path.open("w") as f:
                json.dump(report.to_dict(), f, indent=2, default=str)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("failed to persist drift report: %s", exc)


__all__ = ["DriftEngine"]
