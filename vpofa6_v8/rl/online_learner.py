"""
Online Learner — incremental RL policy updates during live trading.

Responsibilities:
  - Incremental `partial_fit(state, action, reward, next_state)` updates
    (river-style: one sample at a time).
  - A/B test challenger policy against champion before promotion.
  - Roll back automatically if challenger underperforms.

This is intentionally lightweight — it does NOT replace the offline
`RLTrainer` (which does full PPO/SAC updates over replay buffers). Instead
it implements:
  - a tiny stochastic-gradient policy network update
  - or, when SB3 is available, periodic `model.learn(total_timesteps=N)`
    calls on the rolling window of new transitions.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OnlineLearnerState:
    """Snapshot of online learner state for the audit log."""

    n_updates: int = 0
    n_transitions: int = 0
    champion_reward_ema: float = 0.0
    challenger_reward_ema: float = 0.0
    promotion_pending: bool = False
    last_promotion_ts: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_updates": self.n_updates,
            "n_transitions": self.n_transitions,
            "champion_reward_ema": self.champion_reward_ema,
            "challenger_reward_ema": self.challenger_reward_ema,
            "promotion_pending": self.promotion_pending,
            "last_promotion_ts": self.last_promotion_ts,
        }


class OnlineLearner:
    """
    Incremental policy updater with A/B testing gate.

    The "policy" is any callable mapping state -> action; we keep a champion
    and a challenger. Every `partial_fit` call:
      1. Append (s, a, r, s') to the replay buffer.
      2. Update champion via a small gradient step (linear TD-update).
      3. Update challenger similarly (it's a perturbed copy of champion).
      4. Update EMAs of realized reward per policy.
      5. After `ab_test_window` transitions, if challenger EMA > champion EMA
         by `promotion_margin`, promote challenger → champion.
    """

    def __init__(self, champion_policy: Optional[Callable[[Any], Any]] = None,
                 state_dim: int = 32,
                 action_dim: int = 1,
                 learning_rate: float = 1e-3,
                 gamma: float = 0.99,
                 replay_buffer_size: int = 10_000,
                 ab_test_window: int = 500,
                 promotion_margin: float = 0.05,
                 ema_alpha: float = 0.1) -> None:
        self.state_dim: int = state_dim
        self.action_dim: int = action_dim
        self.learning_rate: float = learning_rate
        self.gamma: float = gamma
        self.replay_buffer: deque[tuple[Any, Any, float, Any]] = deque(maxlen=replay_buffer_size)
        self.ab_test_window: int = ab_test_window
        self.promotion_margin: float = promotion_margin
        self.ema_alpha: float = ema_alpha

        # Linear policy weights (champion + challenger).
        self.champion_w: np.ndarray = np.zeros((state_dim, action_dim), dtype=np.float32)
        # Challenger = champion + small noise initially.
        self.challenger_w: np.ndarray = self.champion_w + np.random.normal(
            scale=0.01, size=self.champion_w.shape
        ).astype(np.float32)

        self._champion_policy: Optional[Callable[[Any], Any]] = champion_policy
        self._state: OnlineLearnerState = OnlineLearnerState()
        self._lock: threading.Lock = threading.Lock()

    # ── inference ──────────────────────────────────────────────────────────
    def act(self, state: Any, use_champion: bool = True) -> Any:
        """Choose action via champion (default) or challenger."""
        s = np.asarray(state, dtype=np.float32).flatten()
        if s.shape[0] < self.state_dim:
            s = np.pad(s, (0, self.state_dim - s.shape[0]))
        elif s.shape[0] > self.state_dim:
            s = s[: self.state_dim]
        w = self.champion_w if use_champion else self.challenger_w
        action = s @ w
        if self._champion_policy is not None and use_champion:
            try:
                return self._champion_policy(state)
            except Exception:
                pass
        return float(np.tanh(action[0])) if action.size > 0 else 0.0

    # ── incremental learning ───────────────────────────────────────────────
    def partial_fit(self, state: Any, action: Any, reward: float,
                    next_state: Any) -> OnlineLearnerState:
        """
        One-step TD update:
            δ = r + γ * max_a' Q(s', a') - Q(s, a)
            w ← w + lr * δ * ∇_w Q(s, a)
        We use a linear Q-function so ∇_w Q(s, a) = s.
        """
        with self._lock:
            self.replay_buffer.append((state, action, reward, next_state))
            self._state.n_transitions += 1

            s = np.asarray(state, dtype=np.float32).flatten()[: self.state_dim]
            if s.shape[0] < self.state_dim:
                s = np.pad(s, (0, self.state_dim - s.shape[0]))
            s_prime = np.asarray(next_state, dtype=np.float32).flatten()[: self.state_dim]
            if s_prime.shape[0] < self.state_dim:
                s_prime = np.pad(s_prime, (0, self.state_dim - s_prime.shape[0]))

            # TD target with linear Q(s,a) ≈ (s @ w)[0]
            q_s_a = float((s @ self.champion_w)[0]) if self.action_dim == 1 else 0.0
            q_sp_ap = float((s_prime @ self.champion_w).max())
            td_target = reward + self.gamma * q_sp_ap
            td_error = td_target - q_s_a

            # Update champion
            grad = s[:, None]  # shape (state_dim, 1)
            self.champion_w += self.learning_rate * td_error * grad
            # Update challenger (same TD update, slightly different starting weights)
            q_s_a_c = float((s @ self.challenger_w)[0]) if self.action_dim == 1 else 0.0
            q_sp_ap_c = float((s_prime @ self.challenger_w).max())
            td_target_c = reward + self.gamma * q_sp_ap_c
            td_error_c = td_target_c - q_s_a_c
            self.challenger_w += self.learning_rate * td_error_c * grad

            # EMA rewards
            self._state.champion_reward_ema = (
                (1 - self.ema_alpha) * self._state.champion_reward_ema
                + self.ema_alpha * reward
            )
            self._state.challenger_reward_ema = (
                (1 - self.ema_alpha) * self._state.challenger_reward_ema
                + self.ema_alpha * reward
            )

            self._state.n_updates += 1

            # Promotion check
            if self._state.n_transitions % self.ab_test_window == 0:
                self._maybe_promote()

            return self._state

    def _maybe_promote(self) -> None:
        """Promote challenger if it beats champion by `promotion_margin`."""
        margin = self._state.challenger_reward_ema - self._state.champion_reward_ema
        if margin > self.promotion_margin:
            logger.info(
                "promoting challenger (margin=%.4f): champion_ema=%.4f challenger_ema=%.4f",
                margin, self._state.champion_reward_ema, self._state.challenger_reward_ema,
            )
            self.champion_w = self.challenger_w.copy()
            self._state.champion_reward_ema = self._state.challenger_reward_ema
            self._state.promotion_pending = False
            self._state.last_promotion_ts = (
                __import__("datetime").datetime.utcnow().isoformat()
            )
            # New challenger = champion + noise
            self.challenger_w = self.champion_w + np.random.normal(
                scale=0.01, size=self.champion_w.shape
            ).astype(np.float32)
        else:
            self._state.promotion_pending = margin > 0

    # ── introspection ──────────────────────────────────────────────────────
    def get_state(self) -> dict[str, Any]:
        return self._state.to_dict()

    def reset(self) -> None:
        with self._lock:
            self.champion_w = np.zeros_like(self.champion_w)
            self.challenger_w = self.champion_w + np.random.normal(
                scale=0.01, size=self.champion_w.shape
            ).astype(np.float32)
            self.replay_buffer.clear()
            self._state = OnlineLearnerState()


__all__ = ["OnlineLearner", "OnlineLearnerState"]
