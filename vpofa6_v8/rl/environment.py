"""
Reinforcement Learning environment for trading.

Implements a `gym.Env`-compatible trading env with:
  - Point-in-time correct feature access (no look-ahead).
  - Continuous ([-1,1] position target) or discrete ({short, flat, long}) actions.
  - Configurable reward shaping (differential Sharpe, P&L, Sortino).
  - Transaction costs + slippage modeled as bps of notional traded.

`gym` / `gymnasium` are lazy-imported so this module is importable without
RL deps installed. The class itself is registered as a gym Env only if
gym/gymnasium is available at instantiation time.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from vpofa6_v8.rl.reward_shaping import RewardShaper

logger = logging.getLogger(__name__)

# Lazy-import gym/gymnasium
gym = None
_gym_version: Optional[str] = None
try:
    import gymnasium as gym  # type: ignore
    _gym_version = "gymnasium"
except Exception:
    try:
        import gym as gym  # type: ignore
        _gym_version = "gym"
    except Exception:
        gym = None  # type: ignore
        _gym_version = None


# If no gym, define a minimal stub so the class can still be defined.
if gym is None:  # pragma: no cover — exercised only when gym absent
    class _GymStub:
        class Env:
            metadata: dict = {"render_modes": []}

            def reset(self, *args, **kwargs):  # noqa: D401
                raise RuntimeError("gym/gymnasium not installed")

            def step(self, action):  # noqa: D401
                raise RuntimeError("gym/gymnasium not installed")

            def render(self, *args, **kwargs):
                pass

        class spaces:
            @staticmethod
            def Box(low, high, shape, dtype):
                return {"low": low, "high": high, "shape": shape, "dtype": dtype}

            @staticmethod
            def Discrete(n):
                return {"n": n}

    gym = _GymStub  # type: ignore


class TradingEnvironment(gym.Env):  # type: ignore[misc]
    """
    Walk-forward trading environment.

    Args:
        features_df: pd.DataFrame indexed by timestamp, columns = features.
        returns_series: pd.Series indexed by timestamp, forward returns (label).
        lookback: number of past bars in the observation.
        action_type: "continuous" (Box [-1,1]) or "discrete" {short, flat, long}.
        reward_shaping: "differential_sharpe" | "pnl" | "sortino" | "risk_adjusted_pnl" |
                        "transaction_cost_aware".
        transaction_cost_bps: cost per unit of notional traded (e.g. 5.0 = 5 bps).
        slippage_bps: additional slippage per unit traded.
        max_position: max |position| as a fraction (typically 1.0).
        initial_capital: starting equity for accounting.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        features_df: pd.DataFrame,
        returns_series: pd.Series,
        lookback: int = 32,
        action_type: str = "continuous",
        reward_shaping: str = "differential_sharpe",
        transaction_cost_bps: float = 5.0,
        slippage_bps: float = 2.0,
        max_position: float = 1.0,
        initial_capital: float = 100_000.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if len(features_df) != len(returns_series):
            raise ValueError(
                f"features ({len(features_df)}) and returns ({len(returns_series)}) "
                "must have same length"
            )
        self.features_df: pd.DataFrame = features_df.reset_index(drop=True)
        self.returns_series: pd.Series = returns_series.reset_index(drop=True)
        self.lookback: int = lookback
        self.action_type: str = action_type
        self.reward_shaping: str = reward_shaping
        self.transaction_cost_bps: float = transaction_cost_bps
        self.slippage_bps: float = slippage_bps
        self.max_position: float = max_position
        self.initial_capital: float = initial_capital
        self._rng = np.random.default_rng(seed)

        n_features = features_df.shape[1]
        self.observation_shape = (lookback, n_features + 3)  # + position + pnl + equity
        self.action_space = self._make_action_space()
        self.observation_space = self._make_observation_space()

        # Internal state
        self._t: int = 0
        self._position: float = 0.0
        self._equity: float = initial_capital
        self._returns_history: list[float] = []
        self._shaper = RewardShaper()

    # ── spaces ─────────────────────────────────────────────────────────────
    def _make_action_space(self):
        if self.action_type == "continuous":
            return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        elif self.action_type == "discrete":
            return gym.spaces.Discrete(3)  # 0=short, 1=flat, 2=long
        raise ValueError(f"unknown action_type: {self.action_type}")

    def _make_observation_space(self):
        return gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=self.observation_shape, dtype=np.float32,
        )

    # ── helpers ────────────────────────────────────────────────────────────
    def _action_to_position(self, action: Any) -> float:
        if self.action_type == "continuous":
            a = float(np.asarray(action).flatten()[0])
            return float(np.clip(a, -1.0, 1.0)) * self.max_position
        # discrete
        a = int(action)
        if a == 0:
            return -self.max_position
        if a == 2:
            return self.max_position
        return 0.0

    def _get_observation(self) -> np.ndarray:
        start = max(0, self._t - self.lookback + 1)
        window = self.features_df.iloc[start : self._t + 1].values
        if len(window) < self.lookback:
            pad = np.zeros((self.lookback - len(window), window.shape[1]), dtype=np.float32)
            window = np.vstack([pad, window])
        # Append [position, pnl_t, equity] columns broadcast across the window
        extra = np.tile(
            np.array([self._position, self.returns_series.iloc[max(0, self._t - 1)] if self._t > 0 else 0.0, self._equity / self.initial_capital], dtype=np.float32),
            (self.lookback, 1),
        )
        obs = np.hstack([window.astype(np.float32), extra])
        return obs.astype(np.float32)

    # ── gym API ────────────────────────────────────────────────────────────
    def reset(self, *args, **kwargs):
        """Reset to the start of the walk-forward window."""
        self._t = self.lookback  # skip first `lookback` bars (need a full window)
        self._position = 0.0
        self._equity = self.initial_capital
        self._returns_history = []
        obs = self._get_observation()
        if _gym_version == "gymnasium":
            return obs, {"info": "reset"}
        return obs

    def step(self, action: Any):
        """
        Advance one bar. Returns (obs, reward, terminated, truncated, info) —
        gymnasium style — or (obs, reward, done, info) — gym style.
        """
        if self._t >= len(self.features_df) - 1:
            # End of data
            obs = self._get_observation()
            if _gym_version == "gymnasium":
                return obs, 0.0, True, True, {"info": "end_of_data"}
            return obs, 0.0, True, {"info": "end_of_data"}

        target_position = self._action_to_position(action)
        prev_position = self._position
        delta_position = target_position - prev_position

        # Forward return for the bar we're stepping into
        fwd_ret = float(self.returns_series.iloc[self._t])

        # Transaction cost + slippage on the traded notional
        cost_bps = self.transaction_cost_bps + self.slippage_bps
        cost = abs(delta_position) * (cost_bps / 10_000.0)

        # P&L for this bar
        gross_pnl = prev_position * fwd_ret
        net_pnl = gross_pnl - cost
        self._equity *= (1.0 + net_pnl)
        self._position = target_position
        self._returns_history.append(net_pnl)
        self._t += 1

        # Reward shaping
        returns = pd.Series(self._returns_history)
        try:
            reward = float(self._shaper.shape(
                returns, method=self.reward_shaping,
                trades=[abs(delta_position)],
                cost_per_trade=cost_bps / 10_000.0,
            ).iloc[-1])
        except Exception as exc:  # pragma: no cover
            logger.warning("reward shaping failed: %s", exc)
            reward = float(net_pnl)

        terminated = self._equity <= 0.0
        truncated = self._t >= len(self.features_df) - 1
        obs = self._get_observation()
        info = {
            "t": self._t,
            "position": self._position,
            "equity": self._equity,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "cost": cost,
            "delta_position": delta_position,
        }
        if _gym_version == "gymnasium":
            return obs, reward, bool(terminated), bool(truncated), info
        return obs, reward, bool(terminated or truncated), info

    def render(self, mode: str = "human") -> None:  # pragma: no cover
        print(f"t={self._t} pos={self._position:.3f} equity={self._equity:.2f}")

    # ── utilities ──────────────────────────────────────────────────────────
    def get_state(self) -> dict[str, Any]:
        return {
            "t": self._t,
            "position": self._position,
            "equity": self._equity,
            "n_returns": len(self._returns_history),
            "cum_return": float(np.sum(self._returns_history)) if self._returns_history else 0.0,
        }


__all__ = ["TradingEnvironment"]
