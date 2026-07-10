"""
Risk Engine Facade — single entry point for V8 risk operations.

The :class:`RiskEngine` orchestrates all V8 risk subsystems:

  * :class:`ValueAtRisk`            — historical, parametric, CF, MC.
  * :class:`ExpectedShortfall`      — historical, parametric, MC, spectral.
  * :class:`MonteCarloSimulator`    — multi-method path simulation.
  * :class:`StressTestEngine`       — historical crisis scenarios.
  * :class:`PositionSizer`          — Kelly, vol-target, risk parity, etc.
  * :class:`CircuitBreakerEngine`   — pre/post-trade risk guard.

Two public entry points:

  * :meth:`RiskEngine.assess_portfolio` → :class:`RiskReport`
  * :meth:`RiskEngine.approve_trade`    → :class:`TradeDecision`

The facade is intentionally *thin* — the heavy lifting lives in the
subsystem classes. This keeps the audit trail clean and the call sites
in the trading stack easy to reason about.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from vpofa6_v8.risk.var.var import ValueAtRisk
from vpofa6_v8.risk.var.portfolio_var import PortfolioVaR
from vpofa6_v8.risk.es.es import ExpectedShortfall
from vpofa6_v8.risk.montecarlo.montecarlo import MonteCarloSimulator
from vpofa6_v8.risk.stress.stress_test import StressTestEngine
from vpofa6_v8.risk.sizing.sizing import PositionSizer
from vpofa6_v8.risk.circuit_breakers import CircuitBreakerEngine
from vpofa6_v8.risk.portfolio import PortfolioOptimizerFactory

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Public dataclasses
# ─────────────────────────────────────────────────────────────────────
@dataclass
class RiskReport:
    """Comprehensive portfolio risk assessment.

    All VaR / ES numbers are POSITIVE (loss magnitudes).
    """
    var_95: float = 0.0
    var_99: float = 0.0
    es_95: float = 0.0
    es_99: float = 0.0
    var_by_method: dict[str, float] = field(default_factory=dict)
    es_by_method: dict[str, float] = field(default_factory=dict)
    stress_results: dict[str, float] = field(default_factory=dict)
    sizing_recommendation: float = 0.0
    sizing_method: str = ""
    breaker_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    portfolio_metrics: dict[str, float] = field(default_factory=dict)
    timestamp: str = ""

    def as_dict(self) -> dict:
        return {
            "var_95": self.var_95,
            "var_99": self.var_99,
            "es_95": self.es_95,
            "es_99": self.es_99,
            "var_by_method": self.var_by_method,
            "es_by_method": self.es_by_method,
            "stress_results": self.stress_results,
            "sizing_recommendation": self.sizing_recommendation,
            "sizing_method": self.sizing_method,
            "breaker_status": self.breaker_status,
            "recommendations": self.recommendations,
            "portfolio_metrics": self.portfolio_metrics,
            "timestamp": self.timestamp,
        }


@dataclass
class TradeDecision:
    """Decision returned by :meth:`RiskEngine.approve_trade`."""
    approved: bool
    size: float
    reason: str
    breaker_triggered: str | None
    risk_metrics: dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────
# Facade
# ─────────────────────────────────────────────────────────────────────
class RiskEngine:
    """Top-level V8 risk facade.

    Parameters
    ----------
    config : RiskEngineConfig, optional
        If None, the default :data:`vpofa6_v8.config.RISK_ENGINE`
        singleton is used.
    """

    def __init__(self, config=None) -> None:
        if config is None:
            from vpofa6_v8.config import RISK_ENGINE as _cfg
            config = _cfg
        self.config = config
        self.var = ValueAtRisk()
        self.portfolio_var = PortfolioVaR(confidence=config.var_confidence_levels[-1])
        self.es = ExpectedShortfall()
        self.mc = MonteCarloSimulator(seed=config.mc_random_seed)
        self.stress = StressTestEngine(
            shock_magnitude=config.stress_shock_magnitude,
        )
        self.sizer = PositionSizer(
            kelly_fraction=config.kelly_fraction,
            max_position_size_pct=config.max_position_size_pct,
            min_position_size_pct=getattr(config, "min_position_size_pct", 0.001),
        )
        self.breakers = CircuitBreakerEngine(config)
        self.optimizer_factory = PortfolioOptimizerFactory(config)
        logger.info(
            "RiskEngine initialized: var_method=%s mc_sims=%d optimizer=%s",
            config.var_method, config.mc_simulations,
            self.optimizer_factory.optimizer_name,
        )

    # ───────────────────────────────────────────────────────────────────
    # Portfolio risk assessment
    # ───────────────────────────────────────────────────────────────────
    def assess_portfolio(
        self,
        portfolio: Mapping[str, Any],
        returns: pd.DataFrame,
        weights: np.ndarray | None = None,
    ) -> RiskReport:
        """Full risk assessment of a portfolio.

        Computes VaR and ES at all configured confidence levels using
        the configured VaR method (and additionally reports all four
        methods for triangulation), runs every stress scenario, sizes
        a hypothetical new position via the configured sizing method,
        and returns the circuit-breaker status.

        Parameters
        ----------
        portfolio : Mapping
            ``{symbol: {"weight": w, ...}}`` or ``{symbol: w}``.
            Used for stress testing and breaker context.
        returns : DataFrame
            Historical returns sample.
        weights : ndarray, optional
            Weight vector aligned with ``returns.columns``. If None,
            weights are extracted from ``portfolio``.
        """
        from datetime import datetime, timezone

        # ── 1. VaR / ES at configured levels ──
        var_method = self.config.var_method
        c_levels = self.config.var_confidence_levels
        var_by_method = {
            "historical": self.var.historical(returns, c_levels[-1], 1),
            "parametric": self.var.parametric(returns, c_levels[-1], 1),
            "cornish_fisher": self.var.cornish_fisher(returns, c_levels[-1], 1),
            "monte_carlo": self.var.monte_carlo(
                returns, c_levels[-1], 1,
                n_sims=self.config.mc_simulations,
                seed=self.config.mc_random_seed,
            ),
        }
        es_by_method = {
            "historical": self.es.historical(returns, c_levels[-1], 1),
            "parametric": self.es.parametric(returns, c_levels[-1], 1),
            "monte_carlo": self.es.monte_carlo(
                returns, c_levels[-1], 1,
                n_sims=self.config.mc_simulations,
                seed=self.config.mc_random_seed,
            ),
        }
        # Primary figures from the configured method.
        primary_var_method = {
            "historical": self.var.historical,
            "parametric": self.var.parametric,
            "monte_carlo": lambda r, c, h: self.var.monte_carlo(
                r, c, h, n_sims=self.config.mc_simulations,
                seed=self.config.mc_random_seed,
            ),
            "cornish_fisher": self.var.cornish_fisher,
        }[var_method]
        primary_es_method = {
            "historical": self.es.historical,
            "parametric": self.es.parametric,
            "monte_carlo": lambda r, c, h: self.es.monte_carlo(
                r, c, h, n_sims=self.config.mc_simulations,
                seed=self.config.mc_random_seed,
            ),
        }.get(var_method, self.es.historical)

        var_95 = float(primary_var_method(returns, 0.95, 1))
        var_99 = float(primary_var_method(returns, 0.99, 1))
        es_95 = float(primary_es_method(returns, 0.95, 1))
        es_99 = float(primary_es_method(returns, 0.99, 1))

        # ── 2. Stress tests ──
        stress_df = self.stress.run_all_scenarios(portfolio, returns)
        stress_results = stress_df["portfolio_pnl_pct"].to_dict() if not stress_df.empty else {}

        # ── 3. Sizing recommendation ──
        sizing_method = self.config.sizing_method
        sizing_rec = self._compute_sizing(sizing_method, returns)

        # ── 4. Breaker status ──
        breaker_status = self.breakers.status()

        # ── 5. Portfolio-level metrics ──
        if weights is None:
            weights = self._weights_from_portfolio(portfolio, returns)
        portfolio_metrics = self._portfolio_metrics(returns, weights)

        # ── 6. Recommendations ──
        recommendations: list[str] = []
        if var_95 > self.config.max_var_95:
            recommendations.append(
                f"Reduce position size: 1d 95% VaR {var_95:.4%} exceeds "
                f"limit {self.config.max_var_95:.4%}."
            )
        worst_scenario = stress_df.index[0] if not stress_df.empty else None
        if worst_scenario is not None:
            worst_loss = float(stress_df.iloc[0]["portfolio_pnl_pct"])
            if worst_loss < -0.10:
                recommendations.append(
                    f"Worst stress scenario '{worst_scenario}' projects "
                    f"{worst_loss:.2%} loss — consider hedging or de-risking."
                )
        if portfolio_metrics.get("gross_exposure", 0) > self.config.max_gross_exposure:
            recommendations.append(
                "Gross exposure above limit — trim before adding new positions."
            )
        if not recommendations:
            recommendations.append("All risk metrics within configured limits.")

        return RiskReport(
            var_95=var_95, var_99=var_99,
            es_95=es_95, es_99=es_99,
            var_by_method=var_by_method,
            es_by_method=es_by_method,
            stress_results=stress_results,
            sizing_recommendation=sizing_rec,
            sizing_method=sizing_method,
            breaker_status=breaker_status,
            recommendations=recommendations,
            portfolio_metrics=portfolio_metrics,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    # ───────────────────────────────────────────────────────────────────
    # Trade approval
    # ───────────────────────────────────────────────────────────────────
    def approve_trade(
        self,
        signal: Mapping[str, Any],
        portfolio: Mapping[str, Any] | None = None,
        returns: pd.DataFrame | None = None,
    ) -> TradeDecision:
        """Run pre-trade breakers + compute size for a new signal.

        Parameters
        ----------
        signal : Mapping
            Trade signal — required keys are typically ``symbol``,
            ``side``, ``win_prob``, ``win_loss_ratio``, and
            ``signal_strength`` (z-score of conviction). Any breaker-
            relevant fields (``daily_pnl_pct``, ``gross_exposure``,
            ``net_bias``, ``var_95``, etc.) are passed through to the
            breakers.
        portfolio : Mapping, optional
            Current portfolio snapshot.
        returns : DataFrame, optional
            Historical returns sample for Kelly / vol-target sizing.

        Returns
        -------
        TradeDecision
        """
        portfolio = portfolio or {}
        allowed, reason = self.breakers.check_pre_trade(
            signal=signal, portfolio=portfolio,
        )
        if not allowed:
            triggered = self._first_breaker_name(reason)
            logger.info("Trade rejected by %s: %s", triggered, reason)
            return TradeDecision(
                approved=False, size=0.0, reason=reason,
                breaker_triggered=triggered,
                risk_metrics={"signal": dict(signal)},
            )

        # Approved — size the trade.
        size, sizing_method = self._size_signal(signal, returns)
        return TradeDecision(
            approved=True, size=size,
            reason=f"Approved; sizing via {sizing_method}",
            breaker_triggered=None,
            risk_metrics={
                "sizing_method": sizing_method,
                "signal": dict(signal),
                "var_95_signal": float(signal.get("var_95", 0.0)),
                "gross_exposure": float(signal.get("gross_exposure", 0.0)),
            },
        )

    # ───────────────────────────────────────────────────────────────────
    # Sizing helpers
    # ───────────────────────────────────────────────────────────────────
    def _compute_sizing(
        self,
        sizing_method: str,
        returns: pd.DataFrame,
    ) -> float:
        """Compute a sizing recommendation per the configured method."""
        if returns is None or returns.empty:
            return 0.0
        if sizing_method in ("kelly", "kelly_fractional"):
            return self.sizer.kelly_from_returns(returns)
        if sizing_method == "vol_target":
            return self.sizer.volatility_target(
                returns.mean(axis=1) if isinstance(returns, pd.DataFrame) else returns,
                target_vol=self.config.vol_target_annual,
            )
        if sizing_method == "risk_parity":
            if isinstance(returns, pd.DataFrame) and returns.shape[1] > 1:
                w = self.sizer.risk_parity(np.cov(returns, rowvar=False))
                return float(np.max(w))
            return 0.0
        if sizing_method == "fixed":
            return self.config.max_position_size_pct * 0.5
        # Default to Kelly-from-returns.
        return self.sizer.kelly_from_returns(returns)

    def _size_signal(
        self,
        signal: Mapping[str, Any],
        returns: pd.DataFrame | None,
    ) -> tuple[float, str]:
        """Pick a sizing method for an approved trade and return (size, method)."""
        method = self.config.sizing_method
        if method in ("kelly", "kelly_fractional"):
            if "win_prob" in signal and "win_loss_ratio" in signal:
                size = self.sizer.kelly(
                    float(signal["win_prob"]),
                    float(signal["win_loss_ratio"]),
                )
                return size, method
            if returns is not None:
                size = self.sizer.kelly_from_returns(returns.mean(axis=1) if isinstance(returns, pd.DataFrame) else returns)
                return size, method
        if method == "vol_target" and returns is not None:
            rets = returns.mean(axis=1) if isinstance(returns, pd.DataFrame) else returns
            size = self.sizer.volatility_target(
                rets, target_vol=self.config.vol_target_annual,
            )
            return size, method
        if method == "risk_parity" and returns is not None and isinstance(returns, pd.DataFrame):
            w = self.sizer.risk_parity(np.cov(returns, rowvar=False))
            return float(np.max(w)), method
        # Dynamic fallback: signal-strength based.
        base = self.config.max_position_size_pct * 0.5
        size = self.sizer.dynamic_size(
            signal_strength=float(signal.get("signal_strength", 1.0)),
            base_size=base,
            regime=str(signal.get("regime", "neutral")),
        )
        return size, "dynamic_size"

    # ───────────────────────────────────────────────────────────────────
    # Misc helpers
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _first_breaker_name(reason: str) -> str | None:
        """Extract the first breaker name from a multi-failure reason string."""
        if not reason:
            return None
        # Reasons look like "daily_loss: ...; weekly_loss: ..."
        return reason.split(":")[0].strip()

    @staticmethod
    def _weights_from_portfolio(
        portfolio: Mapping[str, Any],
        returns: pd.DataFrame,
    ) -> np.ndarray:
        """Extract a weight vector aligned with ``returns.columns``."""
        cols = list(returns.columns)
        w = np.zeros(len(cols))
        for i, sym in enumerate(cols):
            spec = portfolio.get(sym, 0.0)
            if isinstance(spec, Mapping):
                w[i] = float(spec.get("weight", 0.0))
            else:
                w[i] = float(spec)
        total = w.sum()
        if total > 0:
            w = w / total
        return w

    @staticmethod
    def _portfolio_metrics(returns: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
        """Compute summary portfolio stats from returns + weights."""
        if returns is None or returns.empty:
            return {}
        try:
            cov = np.cov(returns.to_numpy(dtype=float), rowvar=False)
            port_vol = float(np.sqrt(weights @ cov @ weights)) if cov.size else 0.0
            gross = float(np.sum(np.abs(weights)))
            net = float(np.sum(weights))
            long_exposure = float(np.sum(weights[weights > 0]))
            short_exposure = float(-np.sum(weights[weights < 0]))
            net_bias = float(net / gross) if gross > 0 else 0.0
            return {
                "portfolio_vol": port_vol,
                "gross_exposure": gross,
                "net_exposure": net,
                "long_exposure": long_exposure,
                "short_exposure": short_exposure,
                "net_bias": net_bias,
                "n_positions": int(np.sum(np.abs(weights) > 1e-9)),
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("portfolio_metrics failed: %s", exc)
            return {}
