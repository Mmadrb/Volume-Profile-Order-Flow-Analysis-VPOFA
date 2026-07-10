"""
MLflow Integration — log training runs + register models in MLflow.

`mlflow` is lazy-imported. When unavailable, every method returns a
no-op result with a logged warning so the rest of the pipeline continues.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from vpofa6_v8.config import MLFLOW_ARTIFACT_ROOT, MLFLOW_TRACKING_URI
from vpofa6_v8.model_registry.model_entry import ModelEntry

logger = logging.getLogger(__name__)

mlflow = None
_HAS_MLFLOW: Optional[bool] = None


def _ensure_mlflow():
    global mlflow, _HAS_MLFLOW
    if _HAS_MLFLOW is None:
        try:
            import mlflow as _mlflow  # type: ignore
            mlflow = _mlflow
            _HAS_MLFLOW = True
        except Exception:
            mlflow = None
            _HAS_MLFLOW = False
    if not _HAS_MLFLOW:
        raise ImportError("mlflow is not installed")
    return mlflow


def _maybe_mlflow() -> Optional[Any]:
    try:
        return _ensure_mlflow()
    except ImportError:
        return None


class MLflowIntegration:
    """
    Bridges the V8 ModelRegistry and MLflow tracking.

    Usage:
        mli = MLflowIntegration()
        run_id = mli.log_training_run(model_entry, metrics, params, artifacts)
        mli.register_model_with_mlflow(model_entry, model_uri=run_id)
        model = mli.load_model(model_entry.model_id)
    """

    def __init__(self, tracking_uri: Optional[str] = None,
                 artifact_root: Optional[str] = None,
                 default_experiment: str = "vpofa6_v8") -> None:
        self.tracking_uri: str = tracking_uri or MLFLOW_TRACKING_URI
        self.artifact_root: str = artifact_root or MLFLOW_ARTIFACT_ROOT
        self.default_experiment: str = default_experiment
        if _maybe_mlflow() is not None:
            try:
                mlflow.set_tracking_uri(self.tracking_uri)
                Path(self.artifact_root).mkdir(parents=True, exist_ok=True)
                mlflow.set_experiment(self.default_experiment)
            except Exception as exc:
                logger.warning("MLflow setup failed: %s", exc)

    # ── log training run ───────────────────────────────────────────────────
    def log_training_run(self, model_entry: ModelEntry,
                          metrics: dict[str, float],
                          params: dict[str, Any],
                          artifacts: Optional[list[Path]] = None,
                          experiment_name: Optional[str] = None) -> str:
        """
        Log one training run to MLflow.

        Returns the MLflow run_id. If mlflow is unavailable, returns "".
        """
        ml = _maybe_mlflow()
        if ml is None:
            logger.info("MLflow unavailable — skipping log_training_run")
            return ""
        try:
            if experiment_name:
                ml.set_experiment(experiment_name)
            with ml.start_run() as run:
                run_id = run.info.run_id
                # Tag with V8 metadata
                ml.set_tags({
                    "vpofa6.model_id": model_entry.model_id,
                    "vpofa6.name": model_entry.name,
                    "vpofa6.version": model_entry.version,
                    "vpofa6.model_type": model_entry.model_type,
                    "vpofa6.stage": model_entry.stage,
                })
                ml.log_params({k: str(v) for k, v in params.items()})
                ml.log_metrics({k: float(v) for k, v in metrics.items()})
                for artifact in artifacts or []:
                    if Path(artifact).exists():
                        ml.log_artifact(str(artifact))
                model_entry.mlflow_run_id = run_id
                return run_id
        except Exception as exc:
            logger.warning("MLflow log_training_run failed: %s", exc)
            return ""

    # ── run history ────────────────────────────────────────────────────────
    def get_run_history(self, experiment_name: str) -> pd.DataFrame:
        """Return a DataFrame of all runs in the experiment."""
        ml = _maybe_mlflow()
        if ml is None:
            return pd.DataFrame()
        try:
            exp = ml.get_experiment_by_name(experiment_name)
            if exp is None:
                return pd.DataFrame()
            runs = ml.search_runs([exp.experiment_id])
            return runs
        except Exception as exc:
            logger.warning("MLflow get_run_history failed: %s", exc)
            return pd.DataFrame()

    # ── register with MLflow ───────────────────────────────────────────────
    def register_model_with_mlflow(self, model_entry: ModelEntry,
                                     model_uri: str) -> str:
        """
        Register the model in MLflow's model registry.

        Returns the MLflow model registry name (typically "models:/<name>/<version>").
        """
        ml = _maybe_mlflow()
        if ml is None:
            return ""
        try:
            client = ml.tracking.MlflowClient()
            try:
                client.create_registered_model(model_entry.name)
            except Exception:
                pass  # already exists
            mv = client.create_model_version(
                name=model_entry.name,
                source=model_uri,
                tags={"vpofa6.model_id": model_entry.model_id,
                       "vpofa6.version": model_entry.version},
            )
            return f"models:/{model_entry.name}/{mv.version}"
        except Exception as exc:
            logger.warning("MLflow register_model_with_mlflow failed: %s", exc)
            return ""

    # ── load model ─────────────────────────────────────────────────────────
    def load_model(self, model_id: str) -> Any:
        """
        Load a model from MLflow by V8 model_id.

        Looks up the model by tag (vpofa6.model_id).
        """
        ml = _maybe_mlflow()
        if ml is None:
            raise ImportError("mlflow is not installed — cannot load model")
        client = ml.tracking.MlflowClient()
        # Search registered models with the tag.
        try:
            versions = client.search_model_versions(
                f"tags.vpofa6.model_id = '{model_id}'"
            )
            if not versions:
                raise KeyError(f"no MLflow model version found for model_id={model_id}")
            # Pick the latest
            latest = versions[0]
            return ml.pyfunc.load_model(latest.source)
        except Exception as exc:
            logger.warning("MLflow load_model failed: %s", exc)
            raise


__all__ = ["MLflowIntegration"]
