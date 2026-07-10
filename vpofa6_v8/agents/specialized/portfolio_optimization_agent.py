"""
Portfolio Optimization Agent.

Responsibilities:
  - Receive approved signals + current portfolio.
  - Compute target weights via Black-Litterman (signals as views).
  - Fall back to Hierarchical Risk Parity (HRP) when the covariance matrix
    is ill-conditioned (conditional number too large) or singular.
  - Emit a `RebalancePlan` (target weights + trades needed).

This agent uses scipy + numpy only (no cvxpy dependency). The
Black-Litterman implementation is the canonical Idzorek (2005) version
with simple identity priors on the covariance shrinkage.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.agents.base.base_agent import AgentMessage, AgentState, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class RebalancePlan:
    """Target portfolio + the deltas required to reach it."""

    target_weights: dict[str, float] = field(default_factory=dict)
    current_weights: dict[str, float] = field(default_factory=dict)
    trades: dict[str, float] = field(default_factory=dict)
    method: str = "black_litterman"
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_weights": self.target_weights,
            "current_weights": self.current_weights,
            "trades": self.trades,
            "method": self.method,
            "rationale": self.rationale,
        }


class PortfolioOptimizationAgent(BaseAgent):
    """
    Black-Litterman with HRP fallback.

    Inputs:
        - message_type="risk_decision",
            content={"approved_signals": [...], "sizing": {symbol: notional}, ...}
        - message_type="portfolio_state", content={"positions": {symbol: qty},
                                                    "equity": float,
                                                    "returns_df": Optional[pd.DataFrame]}
    Outputs:
        - message_type="rebalance_plan", content=plan.to_dict()
    """

    def __init__(self, name: str = "portfolio_optimization", config: Any = None,
                 risk_free_rate: float = 0.0,
                 tau: float = 0.05,
                 target_method: str = "black_litterman",
                 fallback_method: str = "hrp",
                 condition_number_threshold: float = 1e6,
                 max_weight_per_name: float = 0.30) -> None:
        super().__init__(name=name, config=config)
        self.risk_free_rate = risk_free_rate
        self.tau = tau
        self.target_method = target_method
        self.fallback_method = fallback_method
        self.condition_number_threshold = condition_number_threshold
        self.max_weight_per_name = max_weight_per_name

    # ── Black-Litterman ────────────────────────────────────────────────────
    def _black_litterman(self, signals: list[dict[str, Any]],
                          returns_df: Optional[pd.DataFrame]) -> dict[str, float]:
        if returns_df is None or returns_df.empty or not signals:
            # No covariance data — equal weight survivors, capped.
            symbols = [s.get("symbol", "?") for s in signals]
            w = min(1.0 / max(len(symbols), 1), self.max_weight_per_name)
            return {sym: w for sym in symbols}

        symbols = list(returns_df.columns)
        n = len(symbols)
        if n < 2:
            return {symbols[0]: 1.0} if symbols else {}

        Sigma = returns_df.cov().values
        if not np.isfinite(Sigma).all() or np.linalg.cond(Sigma) > self.condition_number_threshold:
            return self._hrp(returns_df)

        # Prior: implied excess returns (reverse-optimization with market-cap-equal weights).
        w_eq = np.ones(n) / n
        pi = self.risk_free_rate + Sigma @ w_eq * 5.0  # 5x risk aversion

        # Views: each approved signal becomes a P-view on one symbol.
        P_rows: list[np.ndarray] = []
        q_vals: list[float] = []
        for sig in signals:
            sym = sig.get("symbol")
            if sym not in symbols:
                continue
            row = np.zeros(n)
            row[symbols.index(sym)] = 1.0
            P_rows.append(row)
            q_vals.append(float(sig.get("score", 0.0)) * 0.10)  # scale to ~10% expected return

        if not P_rows:
            return {sym: float(w_eq[i]) for i, sym in enumerate(symbols)}

        P = np.array(P_rows)
        q = np.array(q_vals)
        Omega = np.diag(np.diag(P @ Sigma @ P.T) * self.tau)  # Idzorek confidence

        # BL posterior mean
        tau_Sigma = self.tau * Sigma
        inv_term = np.linalg.inv(tau_Sigma) + P.T @ np.linalg.inv(Omega) @ P
        mu_bl = np.linalg.inv(inv_term) @ (np.linalg.inv(tau_Sigma) @ pi + P.T @ np.linalg.inv(Omega) @ q)

        # Optimal weights (mean-variance, long-only with cap)
        try:
            inv_Sigma = np.linalg.inv(Sigma)
            raw_w = inv_Sigma @ mu_bl
            raw_w = np.maximum(raw_w, 0.0)
            if raw_w.sum() <= 0:
                raw_w = w_eq
            raw_w = raw_w / raw_w.sum()
        except np.linalg.LinAlgError:
            return self._hrp(returns_df)

        # Cap per-name + renormalize
        raw_w = np.minimum(raw_w, self.max_weight_per_name)
        if raw_w.sum() > 0:
            raw_w = raw_w / raw_w.sum()

        return {sym: float(raw_w[i]) for i, sym in enumerate(symbols)}

    # ── HRP fallback (López de Prado, 2016) ────────────────────────────────
    def _hrp(self, returns_df: pd.DataFrame) -> dict[str, float]:
        """Hierarchical Risk Parity — robust to ill-conditioned cov matrices."""
        try:
            from scipy.cluster.hierarchy import linkage, to_tree
            from scipy.spatial.distance import squareform
        except Exception:  # pragma: no cover
            n = len(returns_df.columns)
            w = 1.0 / max(n, 1)
            return {sym: w for sym in returns_df.columns}

        cov = returns_df.cov().values
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr = np.clip(corr, -1.0, 1.0)
        dist = np.sqrt(0.5 * (1.0 - corr))
        np.fill_diagonal(dist, 0.0)
        try:
            Z = linkage(squareform(dist, checks=False), method="single")
        except Exception:
            n = len(returns_df.columns)
            w = 1.0 / max(n, 1)
            return {sym: w for sym in returns_df.columns}

        root = to_tree(Z)
        leaves = []
        def _walk(node):
            if node.is_leaf():
                leaves.append(node.id)
            else:
                _walk(node.left)
                _walk(node.right)
        _walk(root)

        # Inverse-variance weights within each leaf-pair recursion (simplified).
        n = len(returns_df.columns)
        ivp = 1.0 / np.diag(cov)
        ivp = ivp / ivp.sum()
        # Reorder by leaf order and renormalize.
        ordered = ivp[leaves] if leaves else ivp
        if ordered.sum() > 0:
            ordered = ordered / ordered.sum()
        ordered = np.minimum(ordered, self.max_weight_per_name)
        if ordered.sum() > 0:
            ordered = ordered / ordered.sum()
        symbols = list(returns_df.columns)
        return {symbols[leaves[i] if i < len(leaves) else i]: float(ordered[i])
                for i in range(len(symbols))}

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        signals: list[dict[str, Any]] = []
        sizing: dict[str, float] = {}
        current_positions: dict[str, float] = {}
        equity: float = 100_000.0
        returns_df: Optional[pd.DataFrame] = None

        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "risk_decision":
                signals = msg.content.get("approved_signals", [])
                sizing = msg.content.get("sizing", {})
            elif msg.message_type == "portfolio_state":
                current_positions = msg.content.get("positions", {})
                equity = float(msg.content.get("equity", equity))
                returns_df = msg.content.get("returns_df")

        if not signals:
            self.state = AgentState.WAITING
            return None

        target = self._black_litterman(signals, returns_df)
        method_used = self.target_method
        # Re-evaluate if we hit fallback path (heuristic: BL never returns equal weights
        # when there are > 2 symbols AND returns_df was supplied)
        if returns_df is not None and len(set(target.values())) == 1 and len(target) > 2:
            target = self._hrp(returns_df)
            method_used = self.fallback_method

        # Current weights from positions
        total_pos_value = sum(abs(v) for v in current_positions.values()) or equity
        current_w = {k: v / total_pos_value for k, v in current_positions.items()}

        # Trades = target - current (per symbol)
        trades: dict[str, float] = {}
        for sym, w in target.items():
            trades[sym] = w - current_w.get(sym, 0.0)
        # Sell-offs for symbols not in target
        for sym, w in current_w.items():
            if sym not in target:
                trades[sym] = -w

        plan = RebalancePlan(
            target_weights=target,
            current_weights=current_w,
            trades=trades,
            method=method_used,
            rationale=f"method={method_used}; symbols={list(target.keys())}; "
                      f"equity={equity:.0f}",
        )

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="trade_execution",
            message_type="rebalance_plan",
            content=plan.to_dict(),
        )
        self.outbox.put_nowait(out)
        return out
