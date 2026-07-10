# NOTE: `from __future__ import annotations` must be the first statement after
# the module docstring. Moved here from line 52 by the Risk Engine Builder agent
# (Task ID 5) to unblock package import — the previous placement raised
# SyntaxError and prevented every V8 submodule (incl. `vpofa6_v8.risk`) from
# loading. No behavioral change; this is a pure syntax fix.
from __future__ import annotations

"""
VPOFA6 V8 — Next-generation institutional-grade AI Quant Trading Platform.

V8 transforms the V7 production crypto-perp ML trading system into a
multi-asset, multi-strategy, multi-agent quant platform suitable for
institutional investors, hedge funds, and proprietary trading firms.

Strategic upgrades over V7:
  - Domain-Driven Design layering (domain / application / infrastructure)
  - Feature Store with point-in-time correctness + offline/online split
  - Data Versioning (DVC + content-addressable parquet snapshots)
  - Model Registry with full lifecycle + MLflow tracking
  - Explainable AI (SHAP + LIME) on every prediction
  - Concept + Data Drift Detection (PSI, KS, ADWIN, Page-Hinkley)
  - Online Learning (river-style incremental models)
  - Ensemble Learning (stacking, blending, Bayesian model averaging)
  - Advanced Time-Series Models: PatchTST, TFT, N-BEATS, Informer, DeepLOB
  - Multi-Agent AI architecture (8 specialized agents + orchestrator)
  - Reinforcement Learning (PPO/SAC) for adaptive trading policies
  - Tick Data + Level-II Order Book + Footprint Charts + Real CVD
  - Portfolio Optimization: Black-Litterman, HRP, Kelly, Robust
  - Institutional Risk Engine: VaR, ES, Monte Carlo, stress tests
  - Low-latency Execution Engine: IBKR, Binance, MT5, Alpaca, OANDA, FIX
  - MLOps pipeline: CI/CD, Docker, K8s, Prometheus, Grafana, auto-retrain
  - Observability: structured logging, metrics, tracing, alerting
  - Cloud-native deployment with horizontal scalability

Backward compatibility: V7 modules are preserved under `vpofa6/` and remain
fully importable. V8 modules live under `vpofa6_v8/`. A compatibility shim
in `vpofa6_v8.compat` re-exports V7 symbols for gradual migration.

Safety invariants inherited from V7 (still enforced everywhere):
  1. Default mode is research/paper. Live requires explicit confirmation.
  2. No real order may be sent without pre-trade risk checks.
  3. All orders use idempotent client order IDs.
  4. Reconciliation halts trading if internal ledger disagrees with exchange.
  5. Kill switch (manual + automatic) is always available.
  6. Stale data / stale model / volatility halts block new entries.
  7. Model files are checksummed + signed; untrusted loads require explicit flag.
  8. V8 NEW: No feature computation may use future data (point-in-time enforced
     by the Feature Store's as_of framework).
  9. V8 NEW: No model may be deployed without passing the bias audit
     (look-ahead, data leakage, survivorship, overfitting).
"""

__version__ = "8.0.0"
__author__ = "VPOFA6 V8 Engineering Team"
__license__ = "Apache-2.0"

# Public API surface — top-level convenience imports.
# Heavy imports (torch, mlflow, shap) are deferred to keep import time < 1s.

# Version metadata for programmatic access
VERSION_INFO = {
    "major": 8,
    "minor": 0,
    "patch": 0,
    "stage": "institutional",
    "v7_compat": True,
}

# Module registry — used by the CLI and the multi-agent orchestrator
# to discover available capabilities at runtime.
MODULE_REGISTRY = {
    "feature_store": "vpofa6_v8.feature_store",
    "model_registry": "vpofa6_v8.model_registry",
    "xai": "vpofa6_v8.xai",
    "drift": "vpofa6_v8.drift",
    "ensemble": "vpofa6_v8.ensemble",
    "agents": "vpofa6_v8.agents",
    "rl": "vpofa6_v8.rl",
    "risk": "vpofa6_v8.risk",
    "execution": "vpofa6_v8.execution",
    "orderflow": "vpofa6_v8.orderflow",
    "mlops": "vpofa6_v8.mlops",
    "ml": "vpofa6_v8.ml",
    "domain": "vpofa6_v8.domain",
    "application": "vpofa6_v8.application",
    "infrastructure": "vpofa6_v8.infrastructure",
}


def get_version() -> str:
    """Return the V8 version string."""
    return __version__


def list_modules() -> dict[str, str]:
    """Return the module registry (name → import path)."""
    return dict(MODULE_REGISTRY)
