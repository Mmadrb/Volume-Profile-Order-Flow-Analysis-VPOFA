"""
RL Trainer — orchestrates training runs.

Responsibilities:
  - Build env + model via `PolicyFactory`.
  - Train with periodic evaluation (mean reward over N eval episodes).
  - Checkpoint to disk (SB3 native format).
  - Log metrics to MLflow (if available).
  - Early-stop when reward plateaus.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from vpofa6_v8.config import V8_MODEL_DIR

logger = logging.getLogger(__name__)

# Lazy imports
sb3_mod = None
def _ensure_sb3():
    global sb3_mod
    if sb3_mod is None:
        try:
            import stable_baselines3 as sb3  # type: ignore
            sb3_mod = sb3
        except Exception as exc:
            raise ImportError(
                "stable_baselines3 is required for RLTrainer"
            ) from exc
    return sb3_mod


@dataclass
class TrainingSummary:
    """Summary of one training run."""

    algorithm: str
    total_timesteps: int
    eval_history: list[dict[str, float]] = field(default_factory=list)
    final_mean_reward: float = 0.0
    early_stopped: bool = False
    elapsed_seconds: float = 0.0
    checkpoint_path: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "total_timesteps": self.total_timesteps,
            "eval_history": self.eval_history,
            "final_mean_reward": self.final_mean_reward,
            "early_stopped": self.early_stopped,
            "elapsed_seconds": self.elapsed_seconds,
            "checkpoint_path": self.checkpoint_path,
            "mlflow_run_id": self.mlflow_run_id,
            "error": self.error,
        }


class RLTrainer:
    """
    Drives a single SB3 training run.

    Usage:
        trainer = RLTrainer(config=RL, checkpoint_dir=Path("..."))
        summary = trainer.train(env, algorithm="ppo", total_timesteps=200_000)
    """

    def __init__(self, config: Any,
                 checkpoint_dir: Optional[Path] = None,
                 mlflow_experiment: str = "rl_training",
                 early_stop_patience: int = 5,
                 early_stop_min_delta: float = 1e-3,
                 log_to_mlflow: bool = True) -> None:
        self.config: Any = config
        self.checkpoint_dir: Path = checkpoint_dir or (V8_MODEL_DIR / "rl_checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.mlflow_experiment: str = mlflow_experiment
        self.early_stop_patience: int = early_stop_patience
        self.early_stop_min_delta: float = early_stop_min_delta
        self.log_to_mlflow: bool = log_to_mlflow

    def train(self, env: Any, algorithm: str,
              total_timesteps: Optional[int] = None,
              eval_freq: Optional[int] = None,
              n_eval_episodes: int = 10) -> dict[str, Any]:
        """
        Train one model and return a summary dict.

        Args:
            env: training env (will be wrapped in DummyVecEnv internally).
            algorithm: "ppo" | "sac" | "ddpg" | "td3" | "a2c".
            total_timesteps: override `RLConfig.total_timesteps`.
            eval_freq: evaluation cadence in env steps.
            n_eval_episodes: episodes per evaluation.
        """
        start = time.time()
        total_timesteps = total_timesteps or getattr(self.config, "total_timesteps", 100_000)
        eval_freq = eval_freq or getattr(self.config, "eval_freq", 10_000)

        try:
            sb3 = _ensure_sb3()
        except ImportError as exc:
            return TrainingSummary(
                algorithm=algorithm, total_timesteps=total_timesteps,
                error=str(exc),
            ).to_dict()

        from vpofa6_v8.rl.policies import PolicyFactory

        # Wrap env in vectorized form
        try:
            venv = sb3.common.vec_env.DummyVecEnv([lambda: env])
        except Exception as exc:  # pragma: no cover
            logger.warning("could not wrap env in DummyVecEnv: %s", exc)
            venv = env

        model = PolicyFactory.create(algorithm=algorithm, env=venv, config=self.config)

        # Optional MLflow logging
        mlflow_run_id: Optional[str] = None
        if self.log_to_mlflow:
            try:
                from vpofa6_v8.model_registry.mlflow_integration import MLflowIntegration
                mli = MLflowIntegration()
                import mlflow as _mlflow  # type: ignore
                _mlflow.set_experiment(self.mlflow_experiment)
                _mlflow.start_run()
                mlflow_run_id = _mlflow.active_run().info.run_id
                _mlflow.log_params({
                    "algorithm": algorithm,
                    "total_timesteps": total_timesteps,
                    "eval_freq": eval_freq,
                    "learning_rate": getattr(self.config, "learning_rate", None),
                    "gamma": getattr(self.config, "gamma", None),
                })
            except Exception as exc:
                logger.info("MLflow logging disabled: %s", exc)

        # Evaluation callback — uses a separate eval env (clone of training).
        eval_history: list[dict[str, float]] = []
        best_reward: float = -np.inf
        patience_counter: int = 0
        early_stopped: bool = False
        ckpt_path: Optional[str] = None

        try:
            eval_callback = sb3.common.callbacks.EvalCallback(
                venv,
                best_model_save_path=str(self.checkpoint_dir),
                log_path=str(self.checkpoint_dir),
                eval_freq=eval_freq,
                n_eval_episodes=n_eval_episodes,
                deterministic=True,
            )
            # Custom early-stopping via a passthrough callback
            early_stop_cb = _EarlyStopCallback(
                patience=self.early_stop_patience,
                min_delta=self.early_stop_min_delta,
            )
            callbacks = [eval_callback, early_stop_cb]
            model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                progress_bar=False,
            )
            # Pull evaluation history from eval_callback
            eval_history = [
                {"timestep": int(t), "mean_reward": float(r)}
                for t, r in zip(
                    eval_callback.evaluation_timesteps or [],
                    eval_callback.evaluation_results or [],
                )
            ]
            best_reward = float(max((h["mean_reward"] for h in eval_history), default=0.0))
            early_stopped = early_stop_cb.early_stopped
            # Save final checkpoint
            ckpt_path = str(self.checkpoint_dir / f"{algorithm}_final.zip")
            model.save(ckpt_path)
        except Exception as exc:
            logger.exception("RL training failed: %s", exc)
            return TrainingSummary(
                algorithm=algorithm, total_timesteps=total_timesteps,
                eval_history=eval_history, elapsed_seconds=time.time() - start,
                mlflow_run_id=mlflow_run_id, error=str(exc),
            ).to_dict()

        # Log final metrics to MLflow
        if self.log_to_mlflow and mlflow_run_id:
            try:
                import mlflow as _mlflow  # type: ignore
                _mlflow.log_metric("final_mean_reward", best_reward)
                _mlflow.log_metric("early_stopped", int(early_stopped))
                _mlflow.end_run()
            except Exception:
                pass

        summary = TrainingSummary(
            algorithm=algorithm,
            total_timesteps=total_timesteps,
            eval_history=eval_history,
            final_mean_reward=best_reward,
            early_stopped=early_stopped,
            elapsed_seconds=time.time() - start,
            checkpoint_path=ckpt_path,
            mlflow_run_id=mlflow_run_id,
        )
        return summary.to_dict()


class _EarlyStopCallback:
    """Lightweight early-stop callback (used if SB3's StopTrainingOnRewardPlateau is unavailable)."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-3) -> None:
        self.patience: int = patience
        self.min_delta: float = min_delta
        self.best: float = -np.inf
        self.counter: int = 0
        self.early_stopped: bool = False

    def __call__(self, model, callback_kwargs=None):
        # SB3 callback protocol: receives (locals_, globals_).
        return self._on_step(model)

    def _on_step(self, model) -> bool:
        # Inspect model.logger for latest ep_rew_mean
        try:
            ep_rew = float(model.logger.name_to_value.get("rollout/ep_rew_mean", 0.0))
        except Exception:
            return True
        if ep_rew > self.best + self.min_delta:
            self.best = ep_rew
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stopped = True
                return False  # stop training
        return True


__all__ = ["RLTrainer", "TrainingSummary"]
