"""Portfolio optimization subpackage.

Provides Markowitz, Black-Litterman, HRP, and Robust optimizers, plus
a :class:`PortfolioOptimizerFactory` that selects an optimizer based on
the V8 ``RISK_ENGINE.portfolio_optimizer`` config string.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
import pandas as pd

from vpofa6_v8.risk.portfolio.markowitz import MarkowitzOptimizer
from vpofa6_v8.risk.portfolio.black_litterman import BlackLittermanOptimizer
from vpofa6_v8.risk.portfolio.hrp import HierarchicalRiskParityOptimizer
from vpofa6_v8.risk.portfolio.robust import RobustOptimizer

logger = logging.getLogger(__name__)


class PortfolioOptimizer(Protocol):
    """Structural protocol every portfolio optimizer satisfies."""

    def optimize(self, returns: pd.DataFrame, *args, **kwargs) -> np.ndarray: ...


class PortfolioOptimizerFactory:
    """Select a portfolio optimizer by config string.

    Examples
    --------
    >>> from vpofa6_v8.config import RISK_ENGINE
    >>> factory = PortfolioOptimizerFactory(RISK_ENGINE)
    >>> factory.optimizer_name
    'black_litterman'
    """

    _REGISTRY: dict[str, type] = {
        "markowitz": MarkowitzOptimizer,
        "black_litterman": BlackLittermanOptimizer,
        "hrp": HierarchicalRiskParityOptimizer,
        "robust": RobustOptimizer,
    }

    def __init__(self, config=None) -> None:
        # Lazy import to avoid circulars.
        if config is None:
            from vpofa6_v8.config import RISK_ENGINE as _cfg
            config = _cfg
        self.config = config
        name = str(getattr(config, "portfolio_optimizer", "black_litterman"))
        if name not in self._REGISTRY:
            raise ValueError(
                f"Unknown portfolio_optimizer {name!r}; "
                f"valid choices: {list(self._REGISTRY)}"
            )
        self.optimizer_name = name

    def create(self, **kwargs):
        """Instantiate the configured optimizer with optional overrides."""
        cls = self._REGISTRY[self.optimizer_name]
        # Merge sensible defaults from the config object with caller kwargs.
        defaults = self._default_kwargs()
        defaults.update(kwargs)
        logger.debug("PortfolioOptimizerFactory.create(%s, %s)", cls.__name__, defaults)
        return cls(**defaults)

    def _default_kwargs(self) -> dict:
        cfg = self.config
        name = self.optimizer_name
        if name == "markowitz":
            return {
                "long_only": True,
                "risk_free_rate": 0.0,
                "annualization_factor": 252,
                "max_weight": float(getattr(cfg, "max_single_name_exposure", 0.30)),
            }
        if name == "black_litterman":
            return {
                "risk_free_rate": 0.0,
                "tau": 0.025,
                "delta": 2.5,
                "long_only": True,
                "annualization_factor": 252,
                "max_weight": float(getattr(cfg, "max_single_name_exposure", 0.30)),
            }
        if name == "hrp":
            return {"linkage_method": "single"}
        if name == "robust":
            return {
                "uncertainty_factor": 0.1,
                "risk_aversion": 1.0,
                "long_only": True,
                "max_weight": float(getattr(cfg, "max_single_name_exposure", 0.30)),
            }
        return {}


__all__ = [
    "MarkowitzOptimizer",
    "BlackLittermanOptimizer",
    "HierarchicalRiskParityOptimizer",
    "RobustOptimizer",
    "PortfolioOptimizerFactory",
    "PortfolioOptimizer",
]
