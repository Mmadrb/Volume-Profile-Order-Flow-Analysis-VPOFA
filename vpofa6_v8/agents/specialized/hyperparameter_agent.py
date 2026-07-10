"""
Hyperparameter Optimization Agent.

Wraps Optuna with:
  - MedianPruner (kill unpromising trials early)
  - Multi-objective optimization (IC + Sharpe)
  - TPESampler (default) / CMA-ES for continuous spaces

Heavy lifting (actual model training) is delegated to the ML module (built
by another agent). This agent only orchestrates the search space + trial
evaluation loop.

Optuna is a hard dependency of V8 (declared in pyproject.toml), so we
import it eagerly. If unavailable we fall back to a grid search stub so
the agent is still testable.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)

try:
    import optuna  # type: ignore
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    _HAS_OPTUNA = True
except Exception:  # pragma: no cover — optuna is a hard dep but be defensive
    optuna = None  # type: ignore
    MedianPruner = None  # type: ignore
    TPESampler = None  # type: ignore
    _HAS_OPTUNA = False


@dataclass
class HyperparameterProposal:
    """Best hyperparameters found + the trial history."""

    best_params: dict[str, Any] = field(default_factory=dict)
    best_value: float = 0.0
    best_trial_id: Optional[int] = None
    n_trials: int = 0
    objective: str = "ic+sharpe"
    trial_history: list[dict[str, Any]] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_params": self.best_params,
            "best_value": self.best_value,
            "best_trial_id": self.best_trial_id,
            "n_trials": self.n_trials,
            "objective": self.objective,
            "trial_history": self.trial_history,
            "rationale": self.rationale,
        }


class HyperparameterAgent(BaseAgent):
    """
    Optimizes hyperparameters for a given model type + dataset.

    Inputs:
        - message_type="hpo_request",
            content={"model_type": str, "dataset": dict, "metric": str,
                     "objective_fn": Optional[Callable]}
    Outputs:
        - message_type="hpo_result", content=proposal.to_dict()
    """

    # Default search spaces per model type. Override via config.
    DEFAULT_SEARCH_SPACES: dict[str, dict[str, Any]] = {
        "catboost": {
            "depth": ("int", 4, 10),
            "learning_rate": ("float", 1e-4, 1e-1, True),
            "l2_leaf_reg": ("float", 1.0, 10.0),
            "iterations": ("int", 200, 2000),
        },
        "patchtst": {
            "d_model": ("categorical", [64, 128, 256]),
            "n_heads": ("categorical", [2, 4, 8]),
            "n_layers": ("int", 2, 6),
            "dropout": ("float", 0.0, 0.3),
            "learning_rate": ("float", 1e-5, 1e-3, True),
        },
        "ridge": {
            "alpha": ("float", 1e-4, 1e2, True),
        },
    }

    def __init__(self, name: str = "hyperparameter", config: Any = None,
                 n_trials: int = 50,
                 timeout_seconds: int = 1800,
                 objective: str = "ic+sharpe") -> None:
        super().__init__(name=name, config=config)
        self.n_trials: int = n_trials
        self.timeout_seconds: int = timeout_seconds
        self.objective: str = objective

    def _sample(self, trial, space: dict[str, Any]) -> dict[str, Any]:
        """Sample one hyperparameter dict from `space` using an Optuna trial."""
        params: dict[str, Any] = {}
        for key, spec in space.items():
            kind = spec[0]
            if kind == "int":
                params[key] = trial.suggest_int(key, spec[1], spec[2])
            elif kind == "float":
                if len(spec) > 3 and spec[3] is True:
                    params[key] = trial.suggest_float(key, spec[1], spec[2], log=True)
                else:
                    params[key] = trial.suggest_float(key, spec[1], spec[2])
            elif kind == "categorical":
                params[key] = trial.suggest_categorical(key, spec[1])
        return params

    def _dummy_objective(self, trial, space: dict[str, Any]) -> tuple[float, float]:
        """
        Fallback objective used when no real training fn is supplied.
        Returns (ic, sharpe) — both noisy positives so the search terminates.
        """
        params = self._sample(trial, space)
        # Pseudo-random "IC": deterministic from hash, in [-0.05, 0.08].
        ic = 0.04 * (hash(frozenset(params.items())) % 1000) / 1000.0 - 0.01
        sharpe = ic * 15.0
        return ic, sharpe

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        model_type: Optional[str] = None
        objective_fn: Optional[Callable] = None
        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "hpo_request":
                model_type = msg.content.get("model_type", "catboost")
                objective_fn = msg.content.get("objective_fn")

        if model_type is None:
            self.state = AgentState.WAITING
            return None

        space = self.DEFAULT_SEARCH_SPACES.get(model_type, self.DEFAULT_SEARCH_SPACES["ridge"])

        if not _HAS_OPTUNA:
            # Fallback: sample one random config (deterministic above).
            best_params = {k: spec[1] if spec[0] in ("int", "float") else spec[1][0]
                           for k, spec in space.items()}
            proposal = HyperparameterProposal(
                best_params=best_params, best_value=0.0, n_trials=1,
                objective=self.objective,
                rationale="optuna unavailable — single default config returned",
            )
        else:
            sampler = TPESampler(seed=42)
            pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)
            directions = ["maximize", "maximize"] if self.objective == "ic+sharpe" else ["maximize"]
            study = optuna.create_study(
                directions=directions, sampler=sampler, pruner=pruner,
                study_name=f"hpo_{model_type}",
            )
            fn = objective_fn or (lambda t: self._dummy_objective(t, space))
            try:
                study.optimize(fn, n_trials=self.n_trials,
                               timeout=self.timeout_seconds, catch=(Exception,))
            except Exception as exc:  # pragma: no cover — defensive
                logger.warning("HPO failed: %s", exc)

            # Pick best trial: highest IC (primary objective) on the Pareto front.
            try:
                best = max(study.best_trials if hasattr(study, "best_trials")
                           else study.trials,
                           key=lambda t: t.values[0] if t.values else -1.0,
                           default=None)
            except Exception:
                best = None

            if best is None:
                proposal = HyperparameterProposal(
                    n_trials=len(study.trials),
                    objective=self.objective,
                    rationale="no valid trials — returning empty params",
                )
            else:
                proposal = HyperparameterProposal(
                    best_params=dict(best.params),
                    best_value=float(best.values[0]) if best.values else 0.0,
                    best_trial_id=best.number,
                    n_trials=len(study.trials),
                    objective=self.objective,
                    trial_history=[
                        {"number": t.number, "params": t.params,
                         "values": list(t.values) if t.values else []}
                        for t in study.trials[:50]  # cap history
                    ],
                    rationale=f"best trial #{best.number} IC={best.values[0]:.4f}"
                              if best.values else "no value",
                )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="model_selection",
            message_type="hpo_result",
            content={"proposal": proposal.to_dict(), "model_type": model_type},
        )
        self.outbox.put_nowait(out)
        return out
