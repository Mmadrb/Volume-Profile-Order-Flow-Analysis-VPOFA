"""
Policy factory — wraps stable-baselines3 algorithms behind a uniform API.

Supported algorithms: PPO, SAC, DDPG, TD3, A2C.
Supported policies: MlpPolicy (default), MlpLstmPolicy (recurrent).

`stable_baselines3` is lazy-imported; the factory raises a clear
`ImportError` if a training run is requested without SB3 installed.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Lazy import — populated on first `create()`.
sb3 = None
_HAS_SB3: Optional[bool] = None


def _ensure_sb3():
    global sb3, _HAS_SB3
    if _HAS_SB3 is None:
        try:
            import stable_baselines3 as sb3_mod  # type: ignore
            sb3 = sb3_mod
            _HAS_SB3 = True
        except Exception:
            sb3 = None
            _HAS_SB3 = False
    if not _HAS_SB3:
        raise ImportError(
            "stable_baselines3 is required for RL training. Install with: "
            "pip install stable-baselines3[extra]"
        )
    return sb3


_ALGORITHM_REGISTRY = {
    "ppo": "PPO",
    "sac": "SAC",
    "ddpg": "DDPG",
    "td3": "TD3",
    "a2c": "A2C",
}


class PolicyFactory:
    """
    Creates an SB3 model with sensible defaults from `RLConfig`.

    Usage:
        factory = PolicyFactory()
        model = factory.create(algorithm="ppo", env=env, config=RL)
        model.learn(total_timesteps=100_000)
    """

    @staticmethod
    def create(algorithm: str, env: Any, config: Any = None,
               policy: Optional[str] = None,
               policy_kwargs: Optional[dict] = None,
               **kwargs: Any) -> Any:
        """
        Instantiate an SB3 model.

        Args:
            algorithm: one of "ppo", "sac", "ddpg", "td3", "a2c" (case-insensitive).
            env: a gym/gymnasium env (already instantiated).
            config: an `RLConfig` dataclass (or any object with the right attrs).
            policy: "MlpPolicy" (default) or "MlpLstmPolicy" for recurrent.
            policy_kwargs: passed through to SB3.
            **kwargs: override any SB3 model hyperparameter.
        """
        sb3_mod = _ensure_sb3()
        algo_key = algorithm.lower().strip()
        if algo_key not in _ALGORITHM_REGISTRY:
            raise ValueError(
                f"unknown algorithm {algorithm!r}; valid: {list(_ALGORITHM_REGISTRY)}"
            )
        algo_cls_name = _ALGORITHM_REGISTRY[algo_key]
        algo_cls = getattr(sb3_mod, algo_cls_name, None)
        if algo_cls is None:  # pragma: no cover
            raise ImportError(f"SB3 does not expose {algo_cls_name}")

        # Pull hyperparameters from config (defaults from RLConfig).
        cfg = config or {}
        # `cfg` may be a dataclass or a dict
        def _get(name: str, default: Any = None) -> Any:
            if hasattr(cfg, name):
                return getattr(cfg, name)
            if isinstance(cfg, dict):
                return cfg.get(name, default)
            return default

        policy = policy or _get("policy", "MlpPolicy")
        learning_rate = _get("learning_rate", 3e-4)
        n_steps = _get("n_steps", 2048)
        batch_size = _get("batch_size", 64)
        gamma = _get("gamma", 0.99)
        gae_lambda = _get("gae_lambda", 0.95)
        clip_range = _get("clip_range", 0.2)
        ent_coef = _get("ent_coef", 0.01)
        vf_coef = _get("vf_coef", 0.5)
        max_grad_norm = _get("max_grad_norm", 0.5)
        n_epochs = _get("n_epochs", 10)

        common_kwargs: dict[str, Any] = dict(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            gamma=gamma,
            verbose=0,
            policy_kwargs=policy_kwargs or {},
        )

        # PPO-specific
        if algo_key == "ppo":
            common_kwargs.update(
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
            )
        # SAC-specific
        if algo_key == "sac":
            common_kwargs.update(
                batch_size=batch_size,
                tau=0.005,  # soft target update
                ent_coef="auto",
                target_update_interval=1,
            )
        # DDPG / TD3
        if algo_key in ("ddpg", "td3"):
            common_kwargs.update(
                batch_size=batch_size,
                tau=0.005,
            # TD3 specific (policy_delay)
                policy_delay=2 if algo_key == "td3" else None,
            )
            common_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}

        # A2C
        if algo_key == "a2c":
            common_kwargs.update(
                n_steps=n_steps,
                gae_lambda=gae_lambda,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
            )

        # User overrides win
        common_kwargs.update(kwargs)
        return algo_cls(**common_kwargs)

    @staticmethod
    def list_algorithms() -> list[str]:
        return list(_ALGORITHM_REGISTRY.keys())


__all__ = ["PolicyFactory"]
