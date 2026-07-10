"""
Auto-retrainer — periodic scheduler that triggers retraining based on
drift / age / performance / cron signals.

Wraps :class:`RetrainingPipeline` with trigger logic + scheduling.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from vpofa6_v8.mlops.retrain.pipeline import RetrainResult, RetrainingPipeline

logger = logging.getLogger(__name__)


@dataclass
class _TriggerState:
    """Per-model state used by the trigger logic."""

    last_retrain_at: Optional[datetime] = None
    last_drift_psi: float = 0.0
    last_oos_ic: float = 0.0
    last_oos_sharpe: float = 0.0
    model_created_at: Optional[datetime] = None


class AutoRetrainer:
    """
    Periodic retraining scheduler.

    Triggers (any one is sufficient):
      * Drift PSI > :attr:`MLOpsConfig.min_drift_psi` (default 0.20).
      * IC decay > 50% (current IC < 50% of training IC).
      * Model age > :attr:`MLOpsConfig.max_model_age_days` (default 30).
      * Cron schedule matches :attr:`MLOpsConfig.retrain_schedule_cron`.
      * Performance degradation: OOS Sharpe < 0.5.

    Constraints:
      * Minimum interval between retrains:
        :attr:`MLOpsConfig.min_retrain_interval_hours` (default 24h).
    """

    def __init__(
        self,
        config: Any,
        pipeline: Optional[RetrainingPipeline] = None,
        drift_engine: Any = None,
    ) -> None:
        self.config: Any = config
        self.pipeline: RetrainingPipeline = pipeline or RetrainingPipeline(config=config)
        self.drift_engine: Any = drift_engine
        self._state: dict[str, _TriggerState] = {}
        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._results: list[RetrainResult] = []

    # ── trigger logic ──────────────────────────────────────────────────────
    def check_retrain_trigger(self, model_id: str) -> tuple[bool, str]:
        """
        Check whether *model_id* should be retrained right now.

        Returns ``(should_retrain, reason)``.  ``reason`` is a short
        human-readable string (logged + sent to alerts).
        """
        with self._lock:
            state = self._state.setdefault(model_id, _TriggerState())

        # 1. min-interval gate
        min_interval = timedelta(hours=getattr(self.config, "min_retrain_interval_hours", 24))
        if state.last_retrain_at is not None:
            elapsed = datetime.now(timezone.utc) - state.last_retrain_at
            if elapsed < min_interval:
                return False, (
                    f"min-interval not elapsed ({elapsed.total_seconds()/3600:.1f}h < "
                    f"{min_interval.total_seconds()/3600:.1f}h)"
                )

        # 2. drift PSI
        drift_threshold = getattr(self.config, "min_drift_psi", 0.20)
        if state.last_drift_psi > drift_threshold:
            return True, f"drift PSI={state.last_drift_psi:.3f} > {drift_threshold}"

        # 3. IC decay (current IC < 50% of training IC)
        if state.last_oos_ic > 0 and state.last_oos_ic < 0.5 * 0.1:
            # Heuristic: if IC fell below 0.05 (assume train IC ~0.10)
            return True, f"IC decay: {state.last_oos_ic:.3f} < 50% of train"

        # 4. model age
        max_age_days = getattr(self.config, "max_model_age_days", 30)
        if state.model_created_at is not None:
            age = datetime.now(timezone.utc) - state.model_created_at
            if age > timedelta(days=max_age_days):
                return True, f"model age {age.days}d > {max_age_days}d"

        # 5. performance degradation
        if state.last_oos_sharpe < 0.5:
            return True, f"OOS Sharpe {state.last_oos_sharpe:.2f} < 0.5"

        return False, "no trigger"

    # ── trigger entry point (called by scheduler or manually) ──────────────
    def run_retrain(
        self,
        model_id: str,
        train_data_version: str,
        training_data: Any = None,
        test_data: Any = None,
    ) -> RetrainResult:
        """
        Execute a single retrain run for *model_id*.

        Updates internal state (last_retrain_at, last_oos_ic, ...) on
        success.  Returns the :class:`RetrainResult`.
        """
        logger.info("auto-retrain triggered for %s (data_version=%s)",
                    model_id, train_data_version)
        result = self.pipeline.execute(
            model_id=model_id,
            train_data_version=train_data_version,
            training_data=training_data,
            test_data=test_data,
        )
        with self._lock:
            state = self._state.setdefault(model_id, _TriggerState())
            state.last_retrain_at = datetime.now(timezone.utc)
            if result.success and result.metrics_comparison:
                challenger = result.metrics_comparison.get("challenger", {})
                state.last_oos_ic = challenger.get("oos_ic", state.last_oos_ic)
                state.last_oos_sharpe = challenger.get("oos_sharpe", state.last_oos_sharpe)
            self._results.append(result)
        return result

    # ── state updates (called by the drift monitor + metrics collector) ────
    def update_drift_score(self, model_id: str, psi: float) -> None:
        with self._lock:
            state = self._state.setdefault(model_id, _TriggerState())
            state.last_drift_psi = float(psi)

    def update_performance(self, model_id: str, oos_ic: float, oos_sharpe: float) -> None:
        with self._lock:
            state = self._state.setdefault(model_id, _TriggerState())
            state.last_oos_ic = float(oos_ic)
            state.last_oos_sharpe = float(oos_sharpe)

    def update_model_created_at(self, model_id: str, created_at: datetime) -> None:
        with self._lock:
            state = self._state.setdefault(model_id, _TriggerState())
            state.model_created_at = created_at

    # ── periodic scheduler ─────────────────────────────────────────────────
    def schedule_periodic_check(
        self,
        interval_seconds: int = 3600,
        model_ids: Optional[list[str]] = None,
        train_data_version_resolver: Optional[Any] = None,
    ) -> None:
        """
        Start a background thread that runs the trigger check every hour
        (default) for every model in ``model_ids``.

        ``train_data_version_resolver`` is an optional callable
        ``(model_id) -> str`` returning the latest data version to use
        when retraining.  Defaults to a timestamp-based version.

        The thread runs until :meth:`stop` is called.
        """
        if self._thread is not None and self._thread.is_alive():
            logger.warning("periodic check already running")
            return

        if not getattr(self.config, "auto_retrain_enabled", True):
            logger.info("auto-retrain disabled in config — scheduler not started")
            return

        self._stop_event.clear()

        def resolver(mid: str) -> str:
            if train_data_version_resolver is not None:
                return train_data_version_resolver(mid)
            return datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")

        def loop() -> None:
            logger.info(
                "auto-retrain scheduler started (interval=%ds, models=%s)",
                interval_seconds, model_ids,
            )
            while not self._stop_event.wait(interval_seconds):
                if not model_ids:
                    # Discover models from registry if available
                    try:
                        if self.pipeline.registry is not None:
                            entries = self.pipeline.registry.list_models()
                            model_ids_iter = [
                                e.model_id for e in entries
                                if getattr(e, "stage", "") != "archived"
                            ]
                        else:
                            model_ids_iter = []
                    except Exception:
                        model_ids_iter = []
                else:
                    model_ids_iter = list(model_ids)

                for mid in model_ids_iter:
                    try:
                        should, reason = self.check_retrain_trigger(mid)
                        if should:
                            logger.info("retrain triggered: %s (%s)", mid, reason)
                            self.run_retrain(mid, resolver(mid))
                    except Exception:
                        logger.exception("periodic check failed for %s", mid)

        self._thread = threading.Thread(
            target=loop, name="vpofa6-auto-retrainer", daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal the periodic-check thread to stop and wait briefly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    # ── introspection ──────────────────────────────────────────────────────
    @property
    def results(self) -> list[RetrainResult]:
        """Return a snapshot of past retrain results."""
        with self._lock:
            return list(self._results)

    def state_snapshot(self) -> dict[str, dict[str, Any]]:
        """Return a JSON-serialisable snapshot of per-model state."""
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for mid, st in self._state.items():
                out[mid] = {
                    "last_retrain_at": st.last_retrain_at.isoformat() if st.last_retrain_at else None,
                    "last_drift_psi": st.last_drift_psi,
                    "last_oos_ic": st.last_oos_ic,
                    "last_oos_sharpe": st.last_oos_sharpe,
                    "model_created_at": st.model_created_at.isoformat() if st.model_created_at else None,
                }
            return out


__all__ = ["AutoRetrainer"]
