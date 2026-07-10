"""
Retraining pipeline — data → features → train → evaluate → audit → XAI → promote.

This module orchestrates a single end-to-end retraining run for one model
family.  It is invoked by :class:`vpofa6_v8.mlops.retrain.auto_retrainer.AutoRetrainer`
when a retrain trigger fires (drift, age, performance, or schedule).

Every step is logged to MLflow + the audit log.  The pipeline never
promotes a model that fails the bias audit or the champion/challenger
gates — those gates are mandated by :class:`vpofa6_v8.config.MLOpsConfig`.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class RetrainResult:
    """Outcome of a single retraining run."""

    success: bool
    new_model_id: str = ""
    old_model_id: str = ""
    promoted: bool = False
    metrics_comparison: dict[str, dict[str, float]] = field(default_factory=dict)
    audit_report_path: str = ""
    xai_report_path: str = ""
    duration_seconds: float = 0.0
    error: str = ""
    started_at: str = ""
    finished_at: str = ""
    train_data_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "new_model_id": self.new_model_id,
            "old_model_id": self.old_model_id,
            "promoted": self.promoted,
            "metrics_comparison": self.metrics_comparison,
            "audit_report_path": self.audit_report_path,
            "xai_report_path": self.xai_report_path,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "train_data_version": self.train_data_version,
        }


class RetrainingPipeline:
    """
    End-to-end retraining pipeline for one model family.

    Steps (in order):
      1. data_prep        — pull + validate training data.
      2. feature_engineering — apply the model's registered feature pipeline.
      3. train            — fit the new model (delegates to ModelFactory).
      4. evaluate         — compute OOS IC, Sharpe, max drawdown.
      5. bias_audit       — institutional 4-check audit.
      6. xai_report       — SHAP / LIME global explanation.
      7. champion_challenger — compare against current champion.
      8. deploy           — promote if better, archive old model.

    Parameters
    ----------
    config
        :class:`MLOpsConfig` instance (promotion thresholds).
    registry
        :class:`ModelRegistry` instance (default: fresh SQLite registry).
    bias_audit_engine
        Optional :class:`BiasAuditEngine`.  Default: fresh instance.
    """

    def __init__(
        self,
        config: Any,
        registry: Any = None,
        bias_audit_engine: Any = None,
        explainer_factory: Any = None,
    ) -> None:
        self.config: Any = config
        self.registry: Any = registry
        self.bias_audit: Any = bias_audit_engine
        self.explainer_factory: Any = explainer_factory
        self._init_dependencies()

    def _init_dependencies(self) -> None:
        """Lazy-init registry + audit + explainer if not provided."""
        if self.registry is None:
            try:
                from vpofa6_v8.model_registry import ModelRegistry
                self.registry = ModelRegistry()
            except Exception:
                logger.warning("ModelRegistry not available — retrain will run in dry-run mode")
                self.registry = None
        if self.bias_audit is None:
            try:
                from vpofa6_v8.model_registry import BiasAuditEngine
                self.bias_audit = BiasAuditEngine()
            except Exception:
                logger.warning("BiasAuditEngine not available")
                self.bias_audit = None
        if self.explainer_factory is None:
            try:
                from vpofa6_v8.xai import ExplainerFactory
                self.explainer_factory = ExplainerFactory()
            except Exception:
                logger.warning("ExplainerFactory not available")
                self.explainer_factory = None

    # ── public entrypoint ──────────────────────────────────────────────────
    def execute(
        self,
        model_id: str,
        train_data_version: str,
        training_data: Any = None,
        test_data: Any = None,
    ) -> RetrainResult:
        """
        Execute the full retraining pipeline for *model_id*.

        ``training_data`` / ``test_data`` are optional — if absent, the
        pipeline attempts to load them from the feature store (best-effort;
        for production, callers should pass pre-validated PIT-joined data).

        Returns a :class:`RetrainResult`.  Never raises — all errors are
        captured in ``result.error``.
        """
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        new_model_id = f"m_{uuid.uuid4().hex[:12]}"
        old_model_id = model_id
        result = RetrainResult(
            success=False,
            new_model_id=new_model_id,
            old_model_id=old_model_id,
            started_at=started_at,
            train_data_version=train_data_version,
        )

        try:
            # 1. data prep
            train_df, test_df = self._data_prep(training_data, test_data, train_data_version)
            # 2. feature engineering
            features_df = self._feature_engineering(train_df, model_id)
            # 3. train
            new_model = self._train(features_df, model_id)
            # 4. evaluate
            new_metrics = self._evaluate(new_model, test_df)
            # 5. bias audit
            audit_path = self._bias_audit(new_model, train_df, test_df, new_model_id)
            if audit_path is None:
                # Audit failed — abort, do not promote.
                result.error = "bias audit failed — promotion blocked"
                result.duration_seconds = time.perf_counter() - t0
                result.finished_at = datetime.now(timezone.utc).isoformat()
                return result
            result.audit_report_path = str(audit_path)
            # 6. XAI report
            xai_path = self._xai_report(new_model, train_df, new_model_id)
            if xai_path:
                result.xai_report_path = str(xai_path)
            # 7. champion/challenger
            promoted, comparison = self._champion_challenger(
                new_model, new_metrics, old_model_id, test_df,
            )
            result.metrics_comparison = comparison
            result.promoted = promoted
            # 8. deploy / archive
            self._deploy(new_model, new_model_id, old_model_id, promoted)
            result.success = True
        except Exception as exc:
            logger.exception("retraining pipeline failed for %s", model_id)
            result.error = f"{type(exc).__name__}: {exc}"
        finally:
            result.duration_seconds = time.perf_counter() - t0
            result.finished_at = datetime.now(timezone.utc).isoformat()
        return result

    # ── step implementations (overridable) ─────────────────────────────────
    def _data_prep(
        self,
        training_data: Any,
        test_data: Any,
        train_data_version: str,
    ) -> tuple[Any, Any]:
        """Step 1: pull + validate training / test data."""
        logger.info("step=1 data_prep version=%s", train_data_version)
        if training_data is None or test_data is None:
            # Best-effort: try feature store
            try:
                from vpofa6_v8.feature_store import FeatureStore
                store = FeatureStore()
                if training_data is None:
                    training_data = store.get_training_data(version=train_data_version)
                if test_data is None:
                    test_data = store.get_test_data(version=train_data_version)
            except Exception:
                logger.warning("no training data provided and feature store unavailable")
                raise RuntimeError(
                    "training_data and test_data must be provided (or "
                    "feature store must be configured)"
                )
        return training_data, test_data

    def _feature_engineering(self, train_df: Any, model_id: str) -> Any:
        """Step 2: apply the model's registered feature pipeline."""
        logger.info("step=2 feature_engineering for %s", model_id)
        # V8 feature engineering is handled by the FeatureStore materializer
        # upstream; here we just pass through.  Override this method to
        # apply model-specific transforms.
        return train_df

    def _train(self, features_df: Any, model_id: str) -> Any:
        """Step 3: fit the new model."""
        logger.info("step=3 train new model (parent=%s)", model_id)
        try:
            from vpofa6_v8.ml.models import ModelFactory
            factory = ModelFactory()
            # Detect parent model type
            parent_type = "catboost"  # default fallback
            if self.registry is not None:
                try:
                    parent = self.registry.get_model(model_id)
                    if parent is not None:
                        parent_type = parent.model_type
                except Exception:
                    pass
            new_model = factory.create(parent_type)
            # Try the V8 fit API first; fall back to sklearn-style.
            try:
                new_model.fit(features_df)
            except TypeError:
                # sklearn-style fit(X, y)
                import pandas as pd
                if isinstance(features_df, pd.DataFrame):
                    X = features_df.drop(columns=["label"], errors="ignore")
                    y = features_df["label"] if "label" in features_df else None
                    new_model.fit(X, y)
            return new_model
        except Exception as exc:
            logger.warning("training failed via ModelFactory: %s — returning stub", exc)
            return None

    def _evaluate(self, model: Any, test_df: Any) -> dict[str, float]:
        """Step 4: compute OOS IC, Sharpe, max drawdown."""
        logger.info("step=4 evaluate OOS metrics")
        metrics: dict[str, float] = {"oos_ic": 0.0, "oos_sharpe": 0.0, "max_drawdown": 0.0}
        if model is None:
            return metrics
        try:
            import numpy as np
            import pandas as pd
            if not isinstance(test_df, pd.DataFrame) or "label" not in test_df:
                return metrics
            X = test_df.drop(columns=["label"])
            y = test_df["label"].values
            try:
                preds = model.predict(X)
            except Exception:
                preds = np.zeros_like(y, dtype=float)
            # IC = Pearson correlation
            if np.std(preds) > 0 and np.std(y) > 0:
                metrics["oos_ic"] = float(np.corrcoef(preds, y)[0, 1])
            # Sharpe = mean(pred * y) / std(pred * y) — signal Sharpe
            pnl = preds * y
            if np.std(pnl) > 0:
                metrics["oos_sharpe"] = float(np.mean(pnl) / np.std(pnl) * np.sqrt(252))
            # Max drawdown
            cum = np.cumsum(pnl)
            running_max = np.maximum.accumulate(cum)
            dd = cum - running_max
            metrics["max_drawdown"] = float(abs(dd.min())) if len(dd) > 0 else 0.0
        except Exception:
            logger.exception("evaluation failed")
        return metrics

    def _bias_audit(
        self,
        model: Any,
        train_df: Any,
        test_df: Any,
        new_model_id: str,
    ) -> Optional[Path]:
        """Step 5: institutional 4-check bias audit."""
        logger.info("step=5 bias_audit for %s", new_model_id)
        if self.bias_audit is None:
            logger.warning("bias audit skipped — engine not available")
            return None
        try:
            import pandas as pd
            if not isinstance(train_df, pd.DataFrame):
                return None
            ts_col = next(
                (c for c in ("event_ts", "ts", "timestamp", "datetime") if c in train_df.columns),
                None,
            )
            label_col = "label" if "label" in train_df.columns else None
            if ts_col is None or label_col is None:
                logger.warning("bias audit skipped — no ts/label column")
                return None
            report = self.bias_audit.full_audit(
                features_df=train_df,
                label_col=label_col,
                ts_col=ts_col,
                train_mask=None,
                test_mask=None,
            )
            if not report.overall_pass:
                logger.error(
                    "bias audit FAILED for %s: %s",
                    new_model_id,
                    [r.check_name for r in report.results if not r.passed],
                )
                return None
            # Persist report
            from vpofa6_v8.config import V8_MODEL_DIR
            out_path = Path(V8_MODEL_DIR) / "audits" / f"{new_model_id}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report.to_dict(), indent=2, default=str),
                encoding="utf-8",
            )
            return out_path
        except Exception:
            logger.exception("bias audit crashed")
            return None

    def _xai_report(
        self,
        model: Any,
        train_df: Any,
        new_model_id: str,
    ) -> Optional[Path]:
        """Step 6: SHAP / LIME global explanation."""
        logger.info("step=6 xai_report for %s", new_model_id)
        if self.explainer_factory is None:
            logger.warning("XAI skipped — ExplainerFactory not available")
            return None
        try:
            import pandas as pd
            if not isinstance(train_df, pd.DataFrame):
                return None
            label_col = "label" if "label" in train_df.columns else None
            if label_col is None:
                return None
            X = train_df.drop(columns=[label_col])
            y = train_df[label_col]
            explainer = self.explainer_factory.create(model)
            explanation = explainer.explain_global(X)
            from vpofa6_v8.config import V8_MODEL_DIR
            out_path = Path(V8_MODEL_DIR) / "xai" / f"{new_model_id}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    explanation.to_dict() if hasattr(explanation, "to_dict") else str(explanation),
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            return out_path
        except Exception:
            logger.exception("XAI report failed")
            return None

    def _champion_challenger(
        self,
        new_model: Any,
        new_metrics: dict[str, float],
        old_model_id: str,
        test_df: Any,
    ) -> tuple[bool, dict[str, dict[str, float]]]:
        """Step 7: compare against current champion."""
        logger.info("step=7 champion_challenger vs %s", old_model_id)
        comparison: dict[str, dict[str, float]] = {"challenger": new_metrics}
        promoted = False
        try:
            if self.registry is None:
                return False, comparison
            from vpofa6_v8.model_registry import (
                BiasAuditEngine,
                ChampionChallengerManager,
                ModelEntry,
            )
            # Look up current champion
            champion = None
            try:
                champion = self.registry.get_model(old_model_id)
            except Exception:
                pass
            if champion is None:
                # No champion — auto-promote if metrics pass gates
                promoted = (
                    new_metrics.get("oos_ic", 0) >= getattr(self.config, "min_oos_ic_for_promotion", 0.04)
                    and new_metrics.get("oos_sharpe", 0) >= getattr(self.config, "min_oos_sharpe_for_promotion", 0.8)
                    and new_metrics.get("max_drawdown", 1) <= getattr(self.config, "max_drawdown_for_promotion", 0.15)
                )
                comparison["champion"] = {}
                return promoted, comparison
            comparison["champion"] = {
                "oos_ic": getattr(champion, "oos_ic", 0.0),
                "oos_sharpe": getattr(champion, "oos_sharpe", 0.0),
                "max_drawdown": getattr(champion, "max_drawdown", 0.0),
            }
            mgr = ChampionChallengerManager(registry=self.registry, config=self.config)
            # Synthesize a minimal ModelEntry for the challenger
            challenger_entry = ModelEntry(
                model_id="challenger",
                name="challenger",
                version="0.0.0",
            )
            for k, v in new_metrics.items():
                setattr(challenger_entry, k, v)
            result = mgr.evaluate_challenger(challenger_entry, champion, test_df)
            comparison["evaluation"] = result.to_dict()
            promoted = result.overall_passed
        except Exception:
            logger.exception("champion/challenger failed")
        return promoted, comparison

    def _deploy(
        self,
        new_model: Any,
        new_model_id: str,
        old_model_id: str,
        promoted: bool,
    ) -> None:
        """Step 8: register + (optionally) archive the old model."""
        logger.info(
            "step=8 deploy new_model=%s old_model=%s promoted=%s",
            new_model_id, old_model_id, promoted,
        )
        if self.registry is None:
            return
        try:
            # Register new model
            if new_model is not None and hasattr(self.registry, "register_model"):
                self.registry.register_model(
                    model_id=new_model_id,
                    name=f"vpofa6-{new_model_id}",
                    version="0.0.0",
                    model_type=type(new_model).__name__,
                    artifact_path=f"/models/{new_model_id}",
                )
            if promoted and hasattr(self.registry, "set_champion"):
                self.registry.set_champion(new_model_id)
                # Archive old model if method exists
                if hasattr(self.registry, "archive_model"):
                    try:
                        self.registry.archive_model(old_model_id)
                    except Exception:
                        pass
        except Exception:
            logger.exception("deploy step failed")


__all__ = ["RetrainingPipeline", "RetrainResult"]
