"""
V8 Institutional Risk Engine — top-level package.

Single import surface for the V8 risk subsystem. Re-exports the
public classes:

  * :class:`RiskEngine`               — top-level facade.
  * :class:`ValueAtRisk`              — VaR (historical, parametric, CF, MC).
  * :class:`PortfolioVaR`             — portfolio VaR + component / marginal.
  * :class:`ExpectedShortfall`        — ES (historical, parametric, MC, spectral).
  * :class:`MonteCarloSimulator`      — multi-method portfolio MC simulation.
  * :class:`StressTestEngine`         — historical crisis scenario battery.
  * :class:`PositionSizer`            — Kelly, vol-target, risk parity, optimal-f.
  * :class:`MarkowitzOptimizer`       — mean-variance optimization.
  * :class:`BlackLittermanOptimizer`  — Black-Litterman with views.
  * :class:`HierarchicalRiskParityOptimizer` — HRP (López de Prado 2016).
  * :class:`RobustOptimizer`          — worst-case (box uncertainty) optimization.
  * :class:`PortfolioOptimizerFactory`— config-driven optimizer selection.
  * :class:`CircuitBreakerEngine`     — pre/post-trade risk guard (12 breakers).
  * :class:`RiskReport`, :class:`TradeDecision` — public dataclasses.

Example
-------
>>> from vpofa6_v8.risk import RiskEngine
>>> engine = RiskEngine()  # uses vpofa6_v8.config.RISK_ENGINE defaults
"""

from __future__ import annotations

from vpofa6_v8.risk.var.var import ValueAtRisk
from vpofa6_v8.risk.var.portfolio_var import PortfolioVaR
from vpofa6_v8.risk.es.es import ExpectedShortfall
from vpofa6_v8.risk.montecarlo.montecarlo import MonteCarloSimulator
from vpofa6_v8.risk.stress.stress_test import StressTestEngine
from vpofa6_v8.risk.sizing.sizing import PositionSizer
from vpofa6_v8.risk.portfolio.markowitz import MarkowitzOptimizer
from vpofa6_v8.risk.portfolio.black_litterman import BlackLittermanOptimizer
from vpofa6_v8.risk.portfolio.hrp import HierarchicalRiskParityOptimizer
from vpofa6_v8.risk.portfolio.robust import RobustOptimizer
from vpofa6_v8.risk.portfolio import PortfolioOptimizerFactory
from vpofa6_v8.risk.circuit_breakers import (
    CircuitBreaker,
    CircuitBreakerEngine,
    KillSwitch,
)
from vpofa6_v8.risk.engine import RiskEngine, RiskReport, TradeDecision

__all__ = [
    # Facade + report types
    "RiskEngine",
    "RiskReport",
    "TradeDecision",
    # Subsystems
    "ValueAtRisk",
    "PortfolioVaR",
    "ExpectedShortfall",
    "MonteCarloSimulator",
    "StressTestEngine",
    "PositionSizer",
    "CircuitBreakerEngine",
    "CircuitBreaker",
    "KillSwitch",
    # Optimizers
    "MarkowitzOptimizer",
    "BlackLittermanOptimizer",
    "HierarchicalRiskParityOptimizer",
    "RobustOptimizer",
    "PortfolioOptimizerFactory",
]

__version__ = "8.0.0"
