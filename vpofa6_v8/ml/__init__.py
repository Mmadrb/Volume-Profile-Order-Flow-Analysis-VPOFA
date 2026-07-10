"""V8 Machine Learning subpackage.

Hosts the advanced time-series model registry (PatchTST, TFT, N-BEATS,
Informer, DeepLOB) and the model factory.  Heavy deep-learning dependencies
(`torch`) are lazily imported inside each model file so that the package itself
imports cleanly in CPU-only / dependency-light environments.
"""
from __future__ import annotations

__all__ = ["models", "factory"]
