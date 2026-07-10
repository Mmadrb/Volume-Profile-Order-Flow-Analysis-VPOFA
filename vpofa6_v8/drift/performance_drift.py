"""
Performance Drift Detection — monitors model-quality metric decay.

Distinct from data drift (input distribution shift) and concept drift
(input → output relationship change), performance drift is the *observed*
degradation of business metrics: IC, Sharpe, Brier score, calibration.

Reference: Ackermann et al. (2012) on decay of alpha post-deployment.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd

from vpofa6_v8.drift.data_drift import DriftReport, FeatureDriftResult

logger = logging.getLogger(__name__)


class PerformanceDriftDetector:
    """
    Detects decay in deployed-model performance metrics.

    Each method takes a `train_*` reference value and a rolling estimate
    over recent predictions; returns True if the metric has degraded past
    the configured threshold.
    """

    def __init__(self, ic_decay_threshold: float = 0.5,
                 sharpe_decay_threshold: float = 0.5,
                 brier_degradation_threshold: float = 1.5,
                 calibration_drift_threshold: float = 0.1) -> None:
        self.ic_decay_threshold: float = ic_decay_threshold
        self.sharpe_decay_threshold: float = sharpe_decay_threshold
        self.brier_degradation_threshold: float = brier_degradation_threshold
        self.calibration_drift_threshold: float = calibration_drift_threshold

    # ── IC decay ───────────────────────────────────────────────────────────
    def ic_decay(self, train_ic: float, rolling_ic: pd.Series,
                 threshold: Optional[float] = None) -> bool:
        """
        Drift if rolling IC drops below `threshold × train_ic`.

        Args:
            train_ic: IC observed on the training/validation set.
            rolling_ic: time-series of recent IC values (e.g. 20-bar rolling).
            threshold: fraction of train_ic below which we flag drift.
        """
        threshold = threshold if threshold is not None else self.ic_decay_threshold
        if len(rolling_ic) == 0 or train_ic <= 0:
            return False
        recent = float(rolling_ic.iloc[-1])
        return recent < threshold * train_ic

    # ── Sharpe decay ───────────────────────────────────────────────────────
    def sharpe_decay(self, train_sharpe: float, rolling_sharpe: pd.Series,
                     threshold: Optional[float] = None) -> bool:
        """Drift if rolling Sharpe drops below `threshold × train_sharpe`."""
        threshold = threshold if threshold is not None else self.sharpe_decay_threshold
        if len(rolling_sharpe) == 0 or train_sharpe <= 0:
            return False
        recent = float(rolling_sharpe.iloc[-1])
        return recent < threshold * train_sharpe

    # ── Brier degradation ──────────────────────────────────────────────────
    def brier_degradation(self, train_brier: float, rolling_brier: pd.Series,
                          threshold: Optional[float] = None) -> bool:
        """
        Drift if rolling Brier score rises above `threshold × train_brier`.

        Lower Brier = better; degradation means larger values.
        """
        threshold = threshold if threshold is not None else self.brier_degradation_threshold
        if len(rolling_brier) == 0 or train_brier <= 0:
            return False
        recent = float(rolling_brier.iloc[-1])
        return recent > threshold * train_brier

    # ── Calibration drift ──────────────────────────────────────────────────
    def calibration_drift(self, train_calibration: float,
                          rolling_calibration: pd.Series,
                          threshold: Optional[float] = None) -> bool:
        """
        Drift if the rolling calibration error (e.g. ECE) exceeds
        `train_calibration + threshold`.

        Args:
            train_calibration: expected calibration error (ECE or Brier).
            rolling_calibration: time-series of recent calibration errors.
            threshold: absolute tolerance.
        """
        threshold = threshold if threshold is not None else self.calibration_drift_threshold
        if len(rolling_calibration) == 0:
            return False
        recent = float(rolling_calibration.iloc[-1])
        return abs(recent - train_calibration) > threshold

    # ── aggregate ──────────────────────────────────────────────────────────
    def detect(self, metrics: dict[str, Any],
               model_id: Optional[str] = None) -> DriftReport:
        """
        Run all four performance-drift checks.

        Expected keys in `metrics`:
            train_ic, rolling_ic (pd.Series),
            train_sharpe, rolling_sharpe (pd.Series),
            train_brier, rolling_brier (pd.Series),
            train_calibration, rolling_calibration (pd.Series).
        """
        from datetime import datetime, timezone

        results: list[FeatureDriftResult] = []
        if "rolling_ic" in metrics:
            results.append(FeatureDriftResult(
                feature="ic", method="decay",
                score=float(metrics["rolling_ic"].iloc[-1]) if len(metrics["rolling_ic"]) else 0.0,
                threshold=self.ic_decay_threshold * float(metrics.get("train_ic", 0)),
                is_drifted=self.ic_decay(
                    float(metrics.get("train_ic", 0)),
                    metrics["rolling_ic"],
                ),
            ))
        if "rolling_sharpe" in metrics:
            results.append(FeatureDriftResult(
                feature="sharpe", method="decay",
                score=float(metrics["rolling_sharpe"].iloc[-1]) if len(metrics["rolling_sharpe"]) else 0.0,
                threshold=self.sharpe_decay_threshold * float(metrics.get("train_sharpe", 0)),
                is_drifted=self.sharpe_decay(
                    float(metrics.get("train_sharpe", 0)),
                    metrics["rolling_sharpe"],
                ),
            ))
        if "rolling_brier" in metrics:
            results.append(FeatureDriftResult(
                feature="brier", method="degradation",
                score=float(metrics["rolling_brier"].iloc[-1]) if len(metrics["rolling_brier"]) else 0.0,
                threshold=self.brier_degradation_threshold * float(metrics.get("train_brier", 0)),
                is_drifted=self.brier_degradation(
                    float(metrics.get("train_brier", 0)),
                    metrics["rolling_brier"],
                ),
            ))
        if "rolling_calibration" in metrics:
            results.append(FeatureDriftResult(
                feature="calibration", method="drift",
                score=float(metrics["rolling_calibration"].iloc[-1]) if len(metrics["rolling_calibration"]) else 0.0,
                threshold=self.calibration_drift_threshold,
                is_drifted=self.calibration_drift(
                    float(metrics.get("train_calibration", 0)),
                    metrics["rolling_calibration"],
                ),
            ))

        overall = any(r.is_drifted for r in results)
        actions = ["retrain model — performance drift detected"] if overall \
                  else ["no performance drift — continue current model"]

        return DriftReport(
            model_id=model_id,
            drift_type="performance",
            overall_drift=overall,
            feature_results=results,
            recommended_actions=actions,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


__all__ = ["PerformanceDriftDetector"]
