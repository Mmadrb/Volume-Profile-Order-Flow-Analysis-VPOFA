"""
Stress Testing Engine — historical crisis scenarios + reverse stress tests.

V8's stress engine tests the current portfolio against a battery of
historical crisis scenarios, each calibrated to the actual asset-class
moves observed during the event. The engine also supports:

  * ``run_all_scenarios`` — matrix of scenario × portfolio P&L.
  * ``reverse_stress_test`` — find the smallest shock magnitude that
    would cause a target loss (binary-search on the shock multiplier).
  * ``correlation_stress`` — uniformly scale up off-diagonal
    correlations to model crisis-time co-movement.

Scenario definitions
--------------------
Each scenario returns a dict mapping asset *class* (or *symbol* if
provided) to a shock percentage. The portfolio is mapped onto these
buckets via a configurable asset-class taxonomy.

  * ``dotcom_2000``       — Tech selloff: equities −25%, crypto −10%.
  * ``gfc_2008``          — Broad market crash: equities −35%, vol +50%,
                            crypto −15%.
  * ``flash_crash_2010``  — Sudden liquidity event: equities −10% intra-day.
  * ``covid_2020``        — Pandemic: equities −30%, crypto −40%, vol +30%.
  * ``lutti_2021``        — Crypto deleveraging (May 2021): crypto −40%.
  * ``ftx_2022``          — Exchange collapse: crypto −50%, crypto-adjacent −15%.
  * ``rate_hike_2022``    — Rates shock: equities −20%, bonds −25%, crypto −30%.
  * ``custom_portfolio_shock`` — 3σ correlated shock on every position.

References
----------
* Basel Committee on Banking Supervision (2009). *Principles for Sound
  Stress Testing Practices and Supervision*.
* IMF (2014). *Staff Guidance Note on Macroprudential Policy*.
* Glasserman, Kang & Kang (2015). "Stress Scenario Selection by
  Empirical Likelihood," *Management Science*, 61(1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# Asset-class taxonomy
# ─────────────────────────────────────────────────────────────────────
# Each bucket is matched case-insensitively against the symbol or
# asset-class field on the position. Symbols not matching any pattern
# fall into the ``"equity"`` bucket by default (most conservative).

DEFAULT_TAXONOMY: dict[str, tuple[str, ...]] = {
    "crypto": (
        "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "AVAX", "DOT", "MATIC",
        "LINK", "UNI", "ATOM", "LTC", "DOGE", "SHIB", "PEPE",
        "crypto", "perp", "spot",
    ),
    "crypto_adjacent": (
        "COIN", "MSTR", "MARA", "RIOT", "GLXY", "HUT", "BITF",
        "crypto_adjacent", "miner",
    ),
    "equity": (
        "SPY", "QQQ", "IWM", "VTI", "VOO", "AAPL", "MSFT", "NVDA", "TSLA",
        "AMZN", "META", "GOOGL", "equity", "stock", "etf",
    ),
    "bond": (
        "TLT", "IEF", "AGG", "BND", "HYG", "LQD", "bond", "treasury",
    ),
    "volatility": (
        "VIX", "VXX", "UVXY", "SVXY", "volatility", "vol",
    ),
}


def classify_symbol(symbol: str, taxonomy: Mapping[str, Sequence[str]] | None = None) -> str:
    """Map a symbol to an asset-class bucket using pattern matching."""
    tax = taxonomy or DEFAULT_TAXONOMY
    sym_upper = str(symbol).upper()
    for asset_class, patterns in tax.items():
        for p in patterns:
            if p.upper() in sym_upper:
                return asset_class
    return "equity"  # default


# ─────────────────────────────────────────────────────────────────────
# Scenario library — calibrated to actual historical moves
# ─────────────────────────────────────────────────────────────────────
def _scenario_library() -> dict[str, dict[str, float]]:
    """Return the catalog of historical stress scenarios.

    Each value is a dict mapping asset-class bucket → shock_pct.
    Positive numbers mean gains, negative mean losses. Volatility
    baskets typically have positive shocks (long-vol P&L).
    """
    return {
        # Dot-com bust: NASDAQ −78% peak-to-trough (Mar 2000–Oct 2002),
        # we use the acute first-month leg (−25% on equities, −10% on
        # crypto as proxy for "risk-off").
        "dotcom_2000": {
            "equity": -0.25, "crypto": -0.10, "crypto_adjacent": -0.20,
            "bond": +0.02, "volatility": +0.30,
        },
        # Global Financial Crisis: S&P −35% in 2008, VIX spiked to 80
        # (+200% from 25 baseline; we use +50% as a conservative single-
        # shock proxy), Bitcoin was negligibly correlated but proxy −15%.
        "gfc_2008": {
            "equity": -0.35, "crypto": -0.15, "crypto_adjacent": -0.40,
            "bond": -0.05, "volatility": +0.50,
        },
        # Flash Crash: Dow −9% intraday May 6 2010, mostly recovered.
        "flash_crash_2010": {
            "equity": -0.10, "crypto": -0.05, "crypto_adjacent": -0.08,
            "bond": +0.01, "volatility": +0.40,
        },
        # COVID crash: S&P −34% Feb–Mar 2020, BTC −40% Mar 12 2020,
        # VIX +180% (we use +30% conservative).
        "covid_2020": {
            "equity": -0.30, "crypto": -0.40, "crypto_adjacent": -0.45,
            "bond": -0.03, "volatility": +0.30,
        },
        # May 19 2021 crypto crash: BTC −30%, ETH −40%, altcoins −50%.
        # We use blended −40% on crypto basket.
        "lutti_2021": {
            "crypto": -0.40, "crypto_adjacent": -0.30, "equity": -0.02,
        },
        # FTX collapse Nov 2022: BTC −25%, FTT −95%, SOL −60%. We model
        # a −50% crypto basket shock and −15% on crypto-adjacent.
        "ftx_2022": {
            "crypto": -0.50, "crypto_adjacent": -0.15, "equity": -0.03,
            "volatility": +0.15,
        },
        # 2022 rate-hike cycle: SPY −25%, TLT −31%, BTC −65%. We use
        # conservative single-shock numbers.
        "rate_hike_2022": {
            "equity": -0.20, "bond": -0.25, "crypto": -0.30,
            "crypto_adjacent": -0.20, "volatility": +0.10,
        },
    }


@dataclass
class StressTestResult:
    """Result of a single scenario application."""
    scenario: str
    portfolio_pnl_pct: float
    asset_shocks: dict[str, float] = field(default_factory=dict)
    position_impacts: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "scenario": self.scenario,
            "portfolio_pnl_pct": self.portfolio_pnl_pct,
            "asset_shocks": self.asset_shocks,
            "position_impacts": self.position_impacts,
        }


class StressTestEngine:
    """Battery of historical stress scenarios + reverse stress testing.

    Parameters
    ----------
    shock_magnitude : float, default 3.0
        Default σ multiplier for the custom portfolio shock scenario.
    taxonomy : Mapping, optional
        Custom asset-class taxonomy (defaults to :data:`DEFAULT_TAXONOMY`).
    """

    def __init__(
        self,
        shock_magnitude: float = 3.0,
        taxonomy: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.shock_magnitude = float(shock_magnitude)
        self.taxonomy = dict(taxonomy) if taxonomy else dict(DEFAULT_TAXONOMY)
        self._library = _scenario_library()

    # ───────────────────────────────────────────────────────────────────
    # Scenario access
    # ───────────────────────────────────────────────────────────────────
    def list_scenarios(self) -> list[str]:
        """Return the names of all available scenarios."""
        return list(self._library.keys()) + ["custom_portfolio_shock"]

    def get_scenario(self, scenario_name: str) -> dict[str, float]:
        """Return the asset-class shocks for a named scenario."""
        if scenario_name == "custom_portfolio_shock":
            # Returned dynamically by apply_scenario using vol estimates.
            return {"__custom__": self.shock_magnitude}
        if scenario_name not in self._library:
            raise KeyError(
                f"Unknown scenario: {scenario_name!r}. "
                f"Available: {self.list_scenarios()}"
            )
        return dict(self._library[scenario_name])

    # ───────────────────────────────────────────────────────────────────
    # Scenario application
    # ───────────────────────────────────────────────────────────────────
    def apply_scenario(
        self,
        portfolio: Mapping[str, Mapping[str, float]],
        scenario_name: str,
        returns: pd.DataFrame | None = None,
    ) -> StressTestResult:
        """Apply a named scenario to the portfolio and return P&L.

        Parameters
        ----------
        portfolio : Mapping
            ``{symbol: {"weight": w, "asset_class": "..." (optional)}}``
            OR ``{symbol: weight}`` (bare weights).
        scenario_name : str
            One of :meth:`list_scenarios`.
        returns : DataFrame, optional
            Required for ``custom_portfolio_shock`` to estimate per-asset
            σ (the shock magnitude is in σ units).

        Returns
        -------
        StressTestResult
        """
        weights, asset_classes = self._parse_portfolio(portfolio)

        if scenario_name == "custom_portfolio_shock":
            if returns is None:
                raise ValueError(
                    "custom_portfolio_shock requires `returns` to estimate σ"
                )
            shocks = self._custom_shocks(weights, returns)
        else:
            scenario = self.get_scenario(scenario_name)
            shocks = {
                sym: scenario.get(asset_classes.get(sym, "equity"), 0.0)
                for sym in weights
            }

        position_impacts = {
            sym: float(weights[sym] * shocks.get(sym, 0.0))
            for sym in weights
        }
        total_pnl = float(sum(position_impacts.values()))

        result = StressTestResult(
            scenario=scenario_name,
            portfolio_pnl_pct=total_pnl,
            asset_shocks={
                sym: float(shocks.get(sym, 0.0)) for sym in weights
            },
            position_impacts=position_impacts,
        )
        logger.info(
            "Stress test '%s' → portfolio P&L = %.4f%%",
            scenario_name, total_pnl * 100,
        )
        return result

    def run_all_scenarios(
        self,
        portfolio: Mapping[str, Mapping[str, float]],
        returns: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Run every scenario in the library.

        Returns
        -------
        DataFrame
            Rows = scenarios, columns = ``["scenario", "portfolio_pnl_pct",
            "worst_position", "worst_position_loss_pct"]``.
        """
        rows = []
        for scenario in self.list_scenarios():
            try:
                res = self.apply_scenario(portfolio, scenario, returns)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Scenario %s failed: %s", scenario, exc)
                continue
            worst_sym = min(res.position_impacts, key=res.position_impacts.get) \
                if res.position_impacts else None
            worst_loss = res.position_impacts.get(worst_sym, 0.0) if worst_sym else 0.0
            rows.append({
                "scenario": scenario,
                "portfolio_pnl_pct": res.portfolio_pnl_pct,
                "worst_position": worst_sym,
                "worst_position_loss_pct": worst_loss,
            })
        df = pd.DataFrame(rows).set_index("scenario")
        df = df.sort_values("portfolio_pnl_pct")
        return df

    # ───────────────────────────────────────────────────────────────────
    # Reverse stress test
    # ───────────────────────────────────────────────────────────────────
    def reverse_stress_test(
        self,
        portfolio: Mapping[str, Mapping[str, float]],
        target_loss: float,
        returns: pd.DataFrame | None = None,
        max_multiplier: float = 10.0,
        tol: float = 1e-3,
    ) -> dict:
        """Find the smallest shock multiplier that produces ``target_loss``.

        Performs a binary search over a scalar ``k`` that scales every
        scenario's shocks by ``k``. Returns the scenario name, the
        multiplier, and the realized loss at that multiplier.

        Parameters
        ----------
        portfolio, returns
            See :meth:`apply_scenario`.
        target_loss : float
            Desired portfolio loss as a POSITIVE fraction (e.g. 0.20 = 20%).
        max_multiplier : float
            Upper bound for the binary search.
        tol : float
            Tolerance on the loss match.

        Returns
        -------
        dict with keys ``scenario``, ``multiplier``, ``realized_loss``,
        ``converged``.
        """
        if target_loss <= 0:
            raise ValueError("target_loss must be positive (loss as positive number)")
        weights, _ = self._parse_portfolio(portfolio)
        best: dict = {
            "scenario": None, "multiplier": None,
            "realized_loss": None, "converged": False,
        }
        for scenario in self.list_scenarios():
            # Skip custom since its base loss depends on `returns`.
            if scenario == "custom_portfolio_shock":
                continue
            base = self._scaled_loss(
                weights, portfolio, scenario, returns, k=1.0
            )
            # Skip scenarios where the base loss has the wrong sign.
            if base <= 0:
                continue

            # Binary search for k such that k * base ≈ target_loss.
            lo, hi = 0.0, max_multiplier
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                loss = self._scaled_loss(
                    weights, portfolio, scenario, returns, k=mid
                )
                if abs(loss - target_loss) < tol:
                    lo = hi = mid
                    break
                if loss < target_loss:
                    lo = mid
                else:
                    hi = mid
            k = 0.5 * (lo + hi)
            final_loss = self._scaled_loss(
                weights, portfolio, scenario, returns, k=k
            )
            if best["multiplier"] is None or k < best["multiplier"]:
                best = {
                    "scenario": scenario,
                    "multiplier": float(k),
                    "realized_loss": float(final_loss),
                    "converged": bool(abs(final_loss - target_loss) < 5 * tol),
                }
        logger.info(
            "Reverse stress: target=%.4f → scenario=%s k=%.4f loss=%.4f",
            target_loss, best["scenario"], best["multiplier"] or float("nan"),
            best["realized_loss"] or float("nan"),
        )
        return best

    # ───────────────────────────────────────────────────────────────────
    # Correlation stress
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def correlation_stress(
        cov_matrix: np.ndarray | pd.DataFrame,
        stress_factor: float = 1.5,
    ) -> np.ndarray:
        """Stress correlations upward by ``stress_factor`` (default 1.5×).

        Decompose Σ = D · R · D where R is the correlation matrix,
        scale off-diagonal entries of R by ``stress_factor`` (clipped to
        remain in [−1, 1]), and reconstruct:

            Σ' = D · R_stressed · D

        Diagonal variances are preserved; only pairwise correlations
        change. ``stress_factor > 1`` models crisis-time correlation
        breakdown (e.g. equities and BTC both selling off together).

        Returns
        -------
        ndarray
            Stressed covariance matrix of the same shape.
        """
        if isinstance(cov_matrix, pd.DataFrame):
            sigma = cov_matrix.to_numpy(dtype=float)
        else:
            sigma = np.asarray(cov_matrix, dtype=float)
        if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
            raise ValueError("cov_matrix must be square 2-D")
        d = np.sqrt(np.diag(sigma))
        d_safe = np.where(d == 0.0, 1.0, d)
        # Correlation matrix.
        R = sigma / np.outer(d_safe, d_safe)
        np.fill_diagonal(R, 1.0)
        # Stress off-diagonal.
        R_stressed = R.copy()
        off_mask = ~np.eye(sigma.shape[0], dtype=bool)
        R_stressed[off_mask] = np.clip(
            R[off_mask] * stress_factor, -1.0, 1.0
        )
        # Reconstruct Σ'.
        stressed = R_stressed * np.outer(d, d)
        stressed = 0.5 * (stressed + stressed.T)
        return stressed

    # ───────────────────────────────────────────────────────────────────
    # Helpers
    # ───────────────────────────────────────────────────────────────────
    def _parse_portfolio(
        self,
        portfolio: Mapping[str, Mapping[str, float]],
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Normalize portfolio into (weights, asset_classes)."""
        weights: dict[str, float] = {}
        asset_classes: dict[str, str] = {}
        for sym, spec in portfolio.items():
            if isinstance(spec, Mapping):
                weights[sym] = float(spec.get("weight", 0.0))
                asset_classes[sym] = str(
                    spec.get("asset_class") or classify_symbol(sym, self.taxonomy)
                )
            else:
                weights[sym] = float(spec)
                asset_classes[sym] = classify_symbol(sym, self.taxonomy)
        if not weights:
            raise ValueError("portfolio is empty")
        return weights, asset_classes

    def _custom_shocks(
        self,
        weights: dict[str, float],
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """Compute per-asset 3σ (or ``shock_magnitude`` σ) shocks.

        Uses the historical σ of each asset in ``returns``. If a symbol
        in the portfolio is missing from ``returns``, falls back to a
        15% adverse shock.
        """
        shocks: dict[str, float] = {}
        if isinstance(returns, pd.DataFrame):
            stds = returns.std(axis=0, ddof=1)
            for sym in weights:
                if sym in stds.index:
                    sigma = float(stds[sym])
                    shocks[sym] = -self.shock_magnitude * sigma
                else:
                    shocks[sym] = -0.15
        else:
            # Single Series — apply same shock to all.
            sigma = float(pd.Series(returns).std(ddof=1))
            for sym in weights:
                shocks[sym] = -self.shock_magnitude * sigma
        return shocks

    def _scaled_loss(
        self,
        weights: dict[str, float],
        portfolio: Mapping[str, Mapping[str, float]],
        scenario: str,
        returns: pd.DataFrame | None,
        k: float,
    ) -> float:
        """Compute the portfolio loss (positive) when scenario is k-scaled."""
        # Temporarily scale the scenario via a copy of the engine library.
        original = self._library.get(scenario, {})
        scaled = {cls: k * shock for cls, shock in original.items()}
        try:
            self._library[scenario] = scaled
            res = self.apply_scenario(portfolio, scenario, returns)
            # Loss is positive; P&L is negative.
            return max(-res.portfolio_pnl_pct, 0.0)
        finally:
            self._library[scenario] = original
