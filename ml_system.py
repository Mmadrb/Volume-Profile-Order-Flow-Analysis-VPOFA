"""DEPRECATED compatibility wrapper for the retired ml_system.py (ADR-001).

Old callers imported LiveInferenceEngine, TradingSystem, RefitEngine and
PaperTrader from here. This wrapper keeps those names for one migration
period and forwards to the new engines:

  LiveInferenceEngine -> engine_contracts + ml_engine (one CCXT/frozen data path)
  TradingSystem       -> trading_runner.TradingRunner (separate process)
  RefitEngine         -> learning_jobs.run_learning_job (scheduled, gate-checked)
  PaperTrader         -> execution_service HTTP client (paper mode only)

Rules kept from the old file's failure modes:
  - No Yahoo Finance. Market data comes only from the Data Engine.
  - No scaling before the train/validation split. The fold pipeline fits
    medians, model and calibration inside the training fold only.
  - No promotion on "IC > 0". Model promotion needs all gates and an admin.
  - No live order placement from this module.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import pandas as pd

_DEPRECATION = (
    "ml_system.py is retired (ADR-001). Use engine_contracts, ml_engine, "
    "trading_runner, learning_jobs and execution_service directly."
)


def _warn(stname: str) -> None:
    warnings.warn(f"{stname}: {_DEPRECATION}", DeprecationWarning, stacklevel=3)


def data_source() -> str:
    """The old file mixed CCXT dashboard data and Yahoo predictions. Now: one source."""
    _warn("data_source")
    return "ccxt/frozen via engine_contracts.fetch_market_snapshot"


class LiveInferenceEngine:
    """Deprecated. Returns a RegimeContext from the shared Data Engine."""

    def __init__(self, detector: Any = None, model_meta: Optional[dict[str, Any]] = None,
                 min_confidence: float = 0.45) -> None:
        _warn("LiveInferenceEngine")
        from ml_engine import load_champion
        if detector is None and model_meta is None:
            detector, model_meta = load_champion()
        self.detector = detector
        self.model_meta = model_meta
        self.min_confidence = float(min_confidence)

    def predict(self, symbol: str, timeframe: str, *, source: str = "auto",
                snapshot: Any = None, now: Optional[pd.Timestamp] = None) -> Any:
        _warn("LiveInferenceEngine.predict")
        from engine_contracts import fetch_market_snapshot
        from ml_engine import detect_regime
        snap = snapshot if snapshot is not None else fetch_market_snapshot(
            symbol, timeframe, source=source, now=now,
        )
        return detect_regime(
            snap, self.detector, self.model_meta,
            min_confidence=self.min_confidence, now=now,
        )


class RefitEngine:
    """Deprecated. Refitting is a scheduled Learning Job under the gate rules."""

    def run(self, **kwargs: Any) -> dict[str, Any]:
        _warn("RefitEngine")
        from learning_jobs import run_learning_job
        return run_learning_job(**kwargs)


class PaperTrader:
    """Deprecated. Paper orders go through the Execution Service HTTP API."""

    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None) -> None:
        _warn("PaperTrader")
        from trading_runner import HttpExecutionClient
        self.client = HttpExecutionClient(base_url=base_url, token=token)

    def state(self) -> dict[str, Any]:
        return self.client.get_state()

    def trades(self) -> list[dict[str, Any]]:
        return self.client.get_trades()

    def place_order(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.client.place_order(body)


class TradingSystem:
    """Deprecated. The Trading Runner is a separate process (ADR-002)."""

    def __init__(self, **runner_kwargs: Any) -> None:
        _warn("TradingSystem")
        from trading_runner import TradingRunner
        self.runner = TradingRunner(**runner_kwargs)

    def run_once(self, now: Optional[pd.Timestamp] = None) -> dict[str, Any]:
        return self.runner.run_cycle(now=now, force=True)
