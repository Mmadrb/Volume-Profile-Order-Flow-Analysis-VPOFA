"""
Strategy Generation Agent.

Responsibilities:
  - Receive a feature proposal + current market regime.
  - Programmatically generate candidate strategies by combining top features
    with logical / threshold operators.
  - Score each candidate by walk-forward Sharpe (or IC).
  - Emit a `StrategyProposal` for the Hyperparameter agent (or directly to
    Model Selection if hyperparameters are inherited).

Strategies are intentionally simple rule-based combinatorial constructs —
the heavy lifting is delegated to ML models. This agent's job is to surface
*trading-rule* alpha that complements the model's signal.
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
class StrategyProposal:
    """A candidate trading strategy proposed by the Strategy Generation agent."""

    name: str
    entry_rule: str  # human-readable e.g. "feature_z > 1.5 AND feature_y_rsi < 30"
    exit_rule: str
    position_sizing: str  # "kelly_0.25" | "vol_target_15pct" | "fixed_1pct"
    regime_conditions: dict[str, Any] = field(default_factory=dict)
    walk_forward_sharpe: float = 0.0
    walk_forward_ic: float = 0.0
    n_trades: int = 0
    max_drawdown: float = 0.0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entry_rule": self.entry_rule,
            "exit_rule": self.exit_rule,
            "position_sizing": self.position_sizing,
            "regime_conditions": self.regime_conditions,
            "walk_forward_sharpe": self.walk_forward_sharpe,
            "walk_forward_ic": self.walk_forward_ic,
            "n_trades": self.n_trades,
            "max_drawdown": self.max_drawdown,
            "rationale": self.rationale,
        }


class StrategyGenerationAgent(BaseAgent):
    """
    Generates candidate strategies from features + regime context.

    Inputs:
        - message_type="feature_proposal"
        - message_type="regime_update", content={"regime": str, "volatility": float}
    Outputs:
        - message_type="strategy_proposal", content={"strategies": [StrategyProposal...]}
    """

    def __init__(self, name: str = "strategy_generation", config: Any = None,
                 min_sharpe_to_propose: float = 0.3,
                 max_strategies: int = 10,
                 wf_train_frac: float = 0.6) -> None:
        super().__init__(name=name, config=config)
        self.min_sharpe_to_propose: float = min_sharpe_to_propose
        self.max_strategies: int = max_strategies
        self.wf_train_frac: float = wf_train_frac
        self._cached_features: dict[str, float] = {}
        self._current_regime: str = "unknown"

    # ── strategy synthesis ─────────────────────────────────────────────────
    def _generate_candidates(self, top_features: list[str]) -> list[dict[str, Any]]:
        """
        Combinatorial generation:
          - For every pair (f1, f2) of top features, generate a long/short
            threshold-cross strategy.
          - Add a momentum + mean-reversion variant for each single feature.
        """
        candidates: list[dict[str, Any]] = []
        for f in top_features[:6]:
            candidates.append({
                "name": f"momentum_{f}",
                "entry_rule": f"{f}_zscore > 1.0",
                "exit_rule": f"{f}_zscore < 0.0",
                "position_sizing": "vol_target_15pct",
                "feature_cols": [f],
                "direction": 1,
            })
            candidates.append({
                "name": f"revert_{f}",
                "entry_rule": f"{f}_zscore < -2.0",
                "exit_rule": f"{f}_zscore > -0.5",
                "position_sizing": "vol_target_15pct",
                "feature_cols": [f],
                "direction": -1,
            })
        # Pair combinations
        for i, f1 in enumerate(top_features[:4]):
            for f2 in top_features[i + 1 : 4]:
                candidates.append({
                    "name": f"pair_{f1}_{f2}",
                    "entry_rule": f"{f1}_zscore > 1.0 AND {f2}_zscore < -1.0",
                    "exit_rule": f"abs({f1}_zscore) < 0.3",
                    "position_sizing": "kelly_0.25",
                    "feature_cols": [f1, f2],
                    "direction": 1,
                })
        return candidates

    def _backtest_walk_forward(self, candidate: dict[str, Any],
                                df: pd.DataFrame, label_col: str) -> dict[str, float]:
        """
        Walk-forward: train threshold on first `wf_train_frac` of data,
        evaluate on the rest. Returns Sharpe, IC, n_trades, max_dd.
        """
        feat_cols = [c for c in candidate["feature_cols"] if c in df.columns]
        if not feat_cols or label_col not in df.columns:
            return {"sharpe": 0.0, "ic": 0.0, "n_trades": 0, "max_dd": 0.0}

        n = len(df)
        split = int(n * self.wf_train_frac)
        test = df.iloc[split:]
        if len(test) < 30:
            return {"sharpe": 0.0, "ic": 0.0, "n_trades": 0, "max_dd": 0.0}

        # Simple signal: sign of feature zscore × direction
        signal = test[feat_cols[0]] * candidate["direction"]
        # Threshold to define trade entry/exit (mimic candidate["entry_rule"])
        # Approximate: long when signal > 1.0, flat otherwise.
        position = (signal > 1.0).astype(int).diff().fillna(0)
        rets = test[label_col] * (signal > 1.0).astype(int)
        if rets.std() < 1e-9:
            return {"sharpe": 0.0, "ic": 0.0, "n_trades": int(position.abs().sum()),
                    "max_dd": 0.0}
        sharpe = float(rets.mean() / rets.std() * math.sqrt(252)) if rets.std() > 0 else 0.0
        ic = float(signal.corr(test[label_col], method="spearman"))
        cum = rets.cumsum()
        max_dd = float((cum - cum.cummax()).min()) if len(cum) else 0.0
        return {
            "sharpe": sharpe,
            "ic": ic,
            "n_trades": int(position.abs().sum()),
            "max_dd": max_dd,
        }

    def process(self) -> Optional[AgentMessage]:
        if self.inbox.empty():
            return None
        self.state = AgentState.PROCESSING

        proposal: Optional[dict[str, Any]] = None
        df: Optional[pd.DataFrame] = None
        label_col: str = "label_fwd_ret_1"

        while not self.inbox.empty():
            msg = self.inbox.get_nowait()
            if msg.message_type == "feature_proposal":
                proposal = msg.content.get("proposal", {})
            elif msg.message_type == "regime_update":
                self._current_regime = msg.content.get("regime", "unknown")
            elif msg.message_type == "raw_market_data":
                df = msg.content.get("df")
                label_col = msg.content.get("label", label_col)

        if proposal is None:
            self.state = AgentState.WAITING
            return None

        top_features = list(proposal.get("ic_scores", {}).keys())[:6]
        candidates = self._generate_candidates(top_features)

        strategies: list[StrategyProposal] = []
        for cand in candidates:
            metrics = self._backtest_walk_forward(cand, df, label_col) if df is not None else \
                {"sharpe": 0.0, "ic": 0.0, "n_trades": 0, "max_dd": 0.0}
            if metrics["sharpe"] < self.min_sharpe_to_propose:
                continue
            sp = StrategyProposal(
                name=cand["name"],
                entry_rule=cand["entry_rule"],
                exit_rule=cand["exit_rule"],
                position_sizing=cand["position_sizing"],
                regime_conditions={"regime": self._current_regime},
                walk_forward_sharpe=metrics["sharpe"],
                walk_forward_ic=metrics["ic"],
                n_trades=metrics["n_trades"],
                max_drawdown=metrics["max_dd"],
                rationale=f"sharpe={metrics['sharpe']:.2f} ic={metrics['ic']:.3f} "
                          f"regime={self._current_regime}",
            )
            strategies.append(sp)

        # Rank by Sharpe descending
        strategies.sort(key=lambda s: s.walk_forward_sharpe, reverse=True)
        strategies = strategies[: self.max_strategies]

        self.state = AgentState.IDLE
        out = AgentMessage(
            sender=self.name, recipient="model_selection",
            message_type="strategy_proposal",
            content={
                "strategies": [s.to_dict() for s in strategies],
                "regime": self._current_regime,
            },
        )
        self.outbox.put_nowait(out)
        return out
