"""V8 Ensemble Learning — abstract base + concrete ensemble variants.

This subpackage implements four ensemble strategies:

  * **Stacking** — K-fold out-of-fold predictions → meta-learner.
  * **Blending** — holdout-based variant of stacking.
  * **Bayesian Model Averaging (BMA)** — IC-weighted Bayesian ensemble with
    online weight updates.
  * **Voting** — hard / soft majority voting with metric-based weights.

Plus a :class:`WeightOptimizer` that solves constrained weight-optimization
problems (max-IC, max-Sharpe, Ledoit-Wolf shrinkage, equal-weight).

The ensemble framework is model-agnostic — any model implementing the
:class:`vpofa6_v8.ml.models.base.TimeSeriesModel` contract (or any object
exposing ``predict(X) -> np.ndarray``) can participate as a base model.
This makes it trivial to combine CatBoost (V7's workhorse) with the new
V8 deep-learning models.
"""
from __future__ import annotations

from vpofa6_v8.ensemble.base import EnsembleModel
from vpofa6_v8.ensemble.stacking import StackingEnsemble
from vpofa6_v8.ensemble.blending import BlendingEnsemble
from vpofa6_v8.ensemble.bma import BayesianModelAveraging
from vpofa6_v8.ensemble.voting import VotingEnsemble
from vpofa6_v8.ensemble.weight_optimizer import WeightOptimizer

__all__ = [
    "EnsembleModel",
    "StackingEnsemble",
    "BlendingEnsemble",
    "BayesianModelAveraging",
    "VotingEnsemble",
    "WeightOptimizer",
]
