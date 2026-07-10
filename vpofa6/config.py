"""
vpofa6.config — static constants for the whole system.

v7 split: this module owns ONLY static, compile-time constants:
  - Per-exchange fee / funding tables
  - Per-timeframe label horizons (in BARS, derived from a calendar target)
  - Strategy constants (ATR multipliers, direction weights)
  - Model / training defaults
  - Portfolio risk defaults (base values — overridden by Settings at runtime)

Runtime configuration (paths, mode, API keys, risk limit overrides) lives in
`vpofa6.settings.Settings`, which loads from environment variables. The
runtime RiskLimits / PortfolioConfig dataclasses below are seeded from
Settings so legacy code that reads `config.RISK.max_risk_per_trade` still
works — the values just come from env vars now.

Downstream modules must NEVER hardcode fees, horizons, or ATR multipliers.
If a number is missing here, add it here — do not sprinkle it through code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — v7: defer to Settings, but keep module-level constants for
# backward compatibility. The values are resolved lazily so importing this
# module never crashes if env vars are missing.
# ─────────────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent


def _settings_or_default(key: str, default: Any, cast: type = str) -> Any:
    """Read a path/value from vpofa6.settings if available, else default.

    Imported lazily so this module is import-safe even if pydantic-settings
    isn't installed yet (e.g. during a fresh `pip install -e .`).
    """
    try:
        from .settings import get_settings
        s = get_settings()
        return getattr(s, key)
    except Exception:
        # Fall back to env var, then default
        import os
        env_key = f"VPOFA6_{key.upper()}"
        v = os.environ.get(env_key)
        if v is None:
            return default
        try:
            return cast(v)
        except (TypeError, ValueError):
            return v


DATA_DIR    = _settings_or_default("data_dir",   ROOT_DIR / "vpofa6_data",   Path)
MODEL_DIR   = _settings_or_default("model_dir",  ROOT_DIR / "vpofa6_models", Path)
PLAN_DIR    = _settings_or_default("plan_dir",   ROOT_DIR / "vpofa6_plans",  Path)
FILL_LOG    = _settings_or_default("ledger_path", DATA_DIR / "fills.csv",     Path)
REGISTRY    = MODEL_DIR / "registry.json"    # always relative to MODEL_DIR

for _d in (DATA_DIR, MODEL_DIR, PLAN_DIR):
    try:
        Path(_d).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# EXCHANGE FEE / FUNDING TABLES
# Source: each exchange's public perp fee schedule + default funding cadence.
# Funding is per-8h in fraction-of-notional; the live rate varies and is
# fetched at runtime — these are conservative *defaults* for backtest/plan
# when no live rate is available.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExchangeCosts:
    name: str
    maker_fee: float          # fraction of notional, per side
    taker_fee: float          # fraction of notional, per side
    funding_period_hours: int # funding cadence (8 for standard perps)
    default_funding_8h: float # default per-8h funding rate if live unknown

# All fees as FRACTIONS (0.0005 = 5 bps = 0.05%).  Verified against public
# schedules as of 2025-Q4; re-verify quarterly — exchanges change these.
EXCHANGE_COSTS: dict[str, ExchangeCosts] = {
    "binance": ExchangeCosts("binance", 0.0002, 0.0005, 8, 0.0001),
    "bybit":   ExchangeCosts("bybit",   0.0002, 0.00055, 8, 0.0001),
    "okx":     ExchangeCosts("okx",     0.0002, 0.0005, 8, 0.0001),
    "kucoin":  ExchangeCosts("kucoin",  0.0002, 0.0006, 8, 0.0001),
}

# Preferred fetch order for each symbol (first available wins).
DEFAULT_EXCHANGE_ORDER: tuple[str, ...] = ("binance", "bybit", "okx", "kucoin")


# ─────────────────────────────────────────────────────────────────────────────
# TIMEFRAME TABLE
# The audit found label_horizon=10 applied identically to 5m and 1d bars —
# nonsensical. Here every TF carries its own horizon (in bars), its own
# bars-per-day (for Sharpe annualization), and its own slippage sensitivity.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TimeframeSpec:
    tf: str                   # ccxt timeframe string
    label: str                # human label
    minutes_per_bar: int      # bar length in minutes
    bars_per_day: int         # 24h / bar — for Sharpe annualization
    # Target hold time ~24h, expressed in bars per TF.  This is the DEFAULT;
    # labels.py may override per symbol if an instrument trades thinly.
    label_horizon_bars: int
    # How much a stop tends to slip relative to ATR at this TF.
    # Intraday orders compete with HFT; daily stops get filled closer to level.
    slippage_atr_mult: float

TF_SPECS: dict[str, TimeframeSpec] = {
    "5m":  TimeframeSpec("5m",  "5 min",    5,    288, 288, 0.25),
    "15m": TimeframeSpec("15m", "15 min",   15,    96,  96, 0.20),
    "1h":  TimeframeSpec("1h",  "1 hour",   60,    24,  24, 0.15),
    "4h":  TimeframeSpec("4h",  "4 hour",   240,    6,   6, 0.10),
    "1d":  TimeframeSpec("1d",  "Daily",   1440,    1,   1, 0.05),
}

SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("5m", "15m", "1h", "4h", "1d")
DEFAULT_TIMEFRAMES: tuple[str, ...] = ("1h", "4h", "1d")   # plan default

# Calendar-year trading days factor for Sharpe.  Crypto trades 24/7/365, so
# the annualization uses bars_per_year, not 252.
BARS_PER_YEAR: dict[str, int] = {
    tf: spec.bars_per_day * 365 for tf, spec in TF_SPECS.items()
}


# ─────────────────────────────────────────────────────────────────────────────
# LABEL / STRATEGY CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StrategyConstants:
    # Triple-barrier multipliers (ATR units). 2.5:1.5 reward:risk.
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 2.5
    # Smoothed ATR for stop/target distances (reduces single-bar noise).
    atr_period: int = 14
    atr_smooth: int = 10
    # Direction multi-factor weights (audit: hand-tuned but at least explicit
    # and in ONE place now, not duplicated in 3 functions).
    w_cvd: float = 0.40
    w_ma: float  = 0.30
    w_imb: float = 0.30
    # Direction thresholds.
    imb_long: float  = 1.20
    imb_short: float = 0.80
    # Entry proximity to a VP level, in ATR units.
    entry_proximity_atr: float = 1.0
    # R:R bounds for a *plausible* signal (reject degenerate levels).
    min_rr: float = 1.5
    max_rr: float = 8.0

STRATEGY = StrategyConstants()


# ─────────────────────────────────────────────────────────────────────────────
# RISK LIMITS — v7: seeded from Settings (env vars), falling back to the
# v6.1 hardcoded defaults if Settings is unavailable.
# ─────────────────────────────────────────────────────────────────────────────

def _risk_setting(key: str, default: float, cast: type = float) -> float:
    """Read a risk limit from Settings, falling back to default."""
    try:
        from .settings import get_settings
        s = get_settings()
        return float(getattr(s, key))
    except Exception:
        return default


@dataclass(frozen=True)
class RiskLimits:
    # Per-trade risk as fraction of equity (stop distance × size).
    max_risk_per_trade: float = 0.01   # 1% default
    # Gross exposure cap across all open signals.
    max_gross_exposure: float = 2.00   # 200% — allows some leverage but bounded
    # Net long/short bias cap (|longs - shorts| / gross).
    max_net_bias: float = 0.80
    # Portfolio 1-day VaR (95%) cap as fraction of equity.
    max_var_95: float = 0.03           # 3%
    # Correlation-cluster damping: if avg pairwise corr > this, apply haircut.
    corr_haircut_threshold: float = 0.50
    # Daily / weekly / trailing-30d drawdown circuit breakers.
    daily_loss_limit: float = 0.02     # 2% → stop trading for the day
    weekly_loss_limit: float = 0.05    # 5% → stop for the week
    trailing_30d_drawdown_limit: float = 0.10  # 10% — v7 NEW
    # Minimum live trades before Kelly sizing is permitted at all.
    min_trades_for_kelly: int = 200
    # Minimum abs IC for a model to be considered "live-tradable" at all.
    min_abs_ic: float = 0.04
    # v7 NEW — hard caps
    max_open_positions: int = 10
    max_order_notional: float = 50_000.0
    max_leverage: float = 3.0
    max_spread: float = 0.001
    max_slippage: float = 0.002
    per_symbol_exposure_cap: float = 0.30
    per_category_exposure_cap: float = 0.60
    stale_data_seconds: int = 60
    stale_model_hours: int = 168


# Build the runtime RISK instance from Settings, with safe fallbacks.
RISK = RiskLimits(
    max_risk_per_trade=_risk_setting("max_risk_per_trade", 0.01),
    max_gross_exposure=_risk_setting("max_gross_exposure", 2.0),
    max_net_bias=_risk_setting("max_net_bias", 0.80),
    max_var_95=_risk_setting("max_var_95", 0.03),
    corr_haircut_threshold=0.50,  # static
    daily_loss_limit=_risk_setting("daily_loss_limit", 0.02),
    weekly_loss_limit=_risk_setting("weekly_loss_limit", 0.05),
    trailing_30d_drawdown_limit=_risk_setting("trailing_30d_drawdown_limit", 0.10),
    min_trades_for_kelly=200,
    min_abs_ic=0.04,
    max_open_positions=int(_risk_setting("max_open_positions", 10)),
    max_order_notional=_risk_setting("max_order_notional", 50_000.0),
    max_leverage=_risk_setting("max_leverage", 3.0),
    max_spread=_risk_setting("max_spread", 0.001),
    max_slippage=_risk_setting("max_slippage", 0.002),
    per_symbol_exposure_cap=_risk_setting("per_symbol_exposure_cap", 0.30),
    per_category_exposure_cap=_risk_setting("per_category_exposure_cap", 0.60),
    stale_data_seconds=int(_risk_setting("stale_data_seconds", 60)),
    stale_model_hours=int(_risk_setting("stale_model_hours", 168)),
)


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO RISK — Phase-2 refactor.
# v6.0 defined RISK.max_gross_exposure, max_net_bias, corr_haircut_threshold,
# max_var_95 but NOTHING in the package actually enforced them. The backtest
# was per-symbol only; the plan CLI didn't exist; sizing was per-signal. This
# refactor adds vpofa6.portfolio.PortfolioRiskManager that consumes these
# values, and this dataclass keeps them grouped for it.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PortfolioConfig:
    # Hard cap on sum(|position_notional|) / equity across all open positions.
    max_gross_exposure: float = RISK.max_gross_exposure
    # Hard cap on |net_position_notional| / gross. 0.80 means at most 80% net.
    max_net_bias: float = RISK.max_net_bias
    # If average pairwise |corr| of recently-traded symbols exceeds this,
    # apply a linear haircut to each new position size, scaling to 0 at corr=1.
    corr_haircut_threshold: float = RISK.corr_haircut_threshold
    # VaR confidence level (0.95 → 95%).
    var_confidence: float = 0.95
    # Window (in bars) for the rolling correlation / vol estimate used in VaR.
    risk_window_bars: int = 250
    # Min number of overlapping bars required before computing pairwise corr.
    min_corr_overlap: int = 100
    # When True, the daily_loss_limit / weekly_loss_limit circuit breakers
    # are checked at plan-emit time and the plan is refused if tripped.
    enforce_drawdown_breakers: bool = True

PORTFOLIO = PortfolioConfig()


# ─────────────────────────────────────────────────────────────────────────────
# MODEL / TRAINING DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelConfig:
    primary_model: str = "catboost"
    # Walk-forward
    n_folds: int = 5
    embargo_multiplier: int = 1     # embargo = multiplier × label_horizon_bars
    min_train_bars: int = 1000      # raised from 200 — small data = noise fit
    min_test_bars: int = 150
    # Feature selection (run INSIDE each fold's train split — never on full set)
    top_n_features: int = 20
    # CatBoost
    catboost_depth: int = 6
    catboost_l2_leaf_reg: float = 3.0
    catboost_learning_rate: float = 0.05
    catboost_iterations: int = 400
    catboost_early_stopping: int = 50
    # Optuna HPO (constrained to fold-train only)
    use_optuna: bool = True
    optuna_trials: int = 40         # lowered from 100 — 40 is plenty with CV
    # v6.0 used optuna_hpo_folds=1 — HPO on fold 0 only, then reused everywhere.
    # This overfits to fold 0's particular sample. Phase-2 raises to 2 so HPO
    # sees two disjoint train/val windows; final_train_indices still excludes
    # both HPO validation regions from the deployed model's training data.
    optuna_hpo_folds: int = 2
    # Calibration
    calibrate: bool = True          # isotonic on a held-out fold
    min_calibration_bars: int = 300 # else fall back to Platt scaling
    # Champion/challenger: promote challenger only if its OOS IC beats champ
    # by at least this margin (absolute IC).
    challenger_ic_margin: float = 0.005
    # v6.0 auto-promoted the FIRST model as champion unconditionally, so a
    # model trained on noise could become the baseline all future challengers
    # are compared against. Phase-2 gates first-time promotion behind a
    # minimum absolute IC: if the first challenger's |avg_ic| < this, the
    # system refuses to deploy it and writes the model to challenger_ only.
    first_model_min_abs_ic: float = RISK.min_abs_ic
    # Drift-triggered retrain thresholds
    drift_psi_threshold: float = 0.20
    drift_ic_threshold: float = 0.50  # rolling IC drops to <50% of train IC
    drift_min_bars: int = 100         # need this many live bars before judging
    # Minimum (calibrated) ML score to emit a signal in the plan.
    min_ml_score: float = 0.55
    # CatBoost GPU support — set True to use task_type='GPU'. Auto-detected
    # at runtime in model.py if None; force-off by setting False.
    use_gpu: bool | None = None

MODEL = ModelConfig()
