"""
VPOFA ML Pipeline — v4.3.1
==========================
v4.3 adds optional Kronos foundation-model forecast features and a
cost-aware decision layer (see kronos_engine.py, decision_engine.py).
With use_kronos=False (default) the pipeline behaves as in v4.2.
v4.3.1: one shared decision function for live and backtest, net PnL,
no test-fold leakage, fail-closed Kronos data, grouped drift PSI.

Major changes from v3.0:

IMMEDIATE:
  - Shared cost settings (cost_settings): labels, backtest, Kronos evaluation, gate
  - Smoothed ATR (10-period SMA) for stop/target distances
  - Kelly minimum raised to 20 closed trades
  - Correlation size reduction: 1/sqrt(n) for grouped signals

MEDIUM-TERM:
  - Ensemble: LightGBM + CatBoost + XGBoost with IC-weighted averaging
  - Multi-timeframe feature fusion (5m + 15m + 1h)
  - Portfolio risk management: VaR + correlation-adjusted sizing
  - Online learning: LightGBM incremental refit after drift
  - Incremental VP computation (rolling, not from scratch)
  - Autoencoder feature compression (optional PyTorch)
  - Real LOB WebSocket handler (Binance depth stream)
  - Regime-aware sub-model selection

LONG-TERM:
  - Full vectorized backtester with slippage, commission, early exit
  - Adaptive min_ml_score based on recent performance
  - Execution helper: execution_service.py (paper/testnet orders, not live)
  - Transformer model stub (Informer/PatchTST)
  - RL hybrid decision layer stub
  - Prometheus metrics export
  - Funding rate + liquidation simulation in backtester

Dependencies:
  pip install lightgbm scikit-learn shap pandas numpy scipy optuna joblib ccxt
  pip install catboost xgboost   # for ensemble
  pip install torch              # for autoencoder
  pip install websocket-client   # for real LOB
  pip install prometheus_client  # for monitoring
  pip install river              # for online learning
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm

# v4.3: Kronos forecast feature names (kronos_engine does not import this module).
from kronos_engine import KRONOS_FEATURES

# FIX 4.1: Targeted suppression only — never silence all warnings globally.
# Global "ignore" hides LightGBM convergence failures, sklearn leakage
# heuristics, and pandas index-alignment warnings that are all actionable.
warnings.filterwarnings("ignore", category=UserWarning,  module=r"lightgbm")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"lightgbm")
warnings.filterwarnings("ignore", category=UserWarning,  module=r"sklearn")
log = logging.getLogger("vpofa.ml")

# ─────────────────────────────────────────────────────────────────────────────
# VERSION
# ─────────────────────────────────────────────────────────────────────────────
MODEL_VERSION = "4.3.2"

# ─────────────────────────────────────────────────────────────────────────────
# DEPENDENCY MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

def _try_import(module_name: str) -> tuple[Any, bool]:
    try:
        mod = importlib.import_module(module_name)
        _ = getattr(mod, "__version__", None) or getattr(mod, "__name__")
        return mod, True
    except Exception as exc:
        log.debug("Optional dependency '%s' unavailable: %s", module_name, exc)
        return None, False


def check_dependencies() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for pkg in ("lightgbm", "sklearn", "shap", "optuna", "joblib",
                "catboost", "xgboost", "torch", "huggingface_hub", "websocket",
                "prometheus_client", "river"):
        _, ok = _try_import(pkg)
        results[pkg] = ok
    return results


def _get_version_info() -> dict[str, str]:
    info: dict[str, str] = {"model_version": MODEL_VERSION}
    for pkg in ("lightgbm", "sklearn", "numpy", "pandas", "joblib",
                "catboost", "xgboost", "torch", "river"):
        mod, ok = _try_import(pkg)
        info[pkg] = getattr(mod, "__version__", "unknown") if ok else "missing"
    import sys
    info["python"] = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return info


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MLConfig:
    # Feature engineering
    return_windows: tuple      = (1, 3, 5, 10, 20)
    vol_windows: tuple         = (5, 20)
    cvd_slope_windows: tuple   = (3, 10)
    of_lookback: int           = 5
    rsi_period: int            = 14
    bb_period: int             = 20
    bb_std: float              = 2.0

    # Labeling
    label_horizon: int         = 10
    label_type: str            = "tp_hit"
    sl_atr_mult: float         = 1.5
    tp_atr_mult: float         = 2.5
    direction_threshold: float = 0.002
    transaction_cost: float    = 0.0005  # Deprecated (v4.3): labels use cost_settings()
    neutral_threshold: float   = 0.3
    adaptive_neutral: bool     = True
    # v4.0: Slippage modelling
    slippage_factor: float     = 0.005   # Deprecated (v4.3): labels use cost_settings()
    # v4.0: Smoothed ATR for stops/targets
    use_smoothed_atr: bool     = True
    atr_smooth_period: int     = 10      # SMA period for ATR smoothing
    # v4.1: Volume profile uses only this many past bars (no future data).
    # The Live tab, labels, features and backtest all use the same window.
    vp_window_bars: int        = 200

    # Walk-forward validation
    n_folds: int               = 5
    embargo_bars: int          = 10
    min_train_bars: int        = 200
    min_test_bars: int         = 50

    # Model
    n_estimators: int          = 400
    learning_rate: float       = 0.05
    max_depth: int             = 5
    num_leaves: int            = 31
    min_child_samples: int     = 20
    subsample: float           = 0.8
    colsample_bytree: float    = 0.8
    reg_alpha: float           = 0.1
    reg_lambda: float          = 0.1
    early_stopping_rounds: int = 50

    # Optuna HPO
    use_optuna: bool           = False
    optuna_trials: int         = 30
    optuna_folds: int          = 2

    # Strategy integration
    min_ml_score: float        = 0.55
    score_to_size: dict        = field(default_factory=lambda: {
        0.80: 1.00, 0.65: 0.75, 0.55: 0.50,
    })
    use_kelly: bool            = False
    kelly_min_trades: int      = 20      # v4.0: raised from 5 to 20

    # v4.0: Adaptive min_ml_score
    use_adaptive_threshold: bool = False
    adaptive_lookback: int     = 20      # last N trades for threshold calc
    adaptive_min_score: float  = 0.55
    adaptive_max_score: float  = 0.80

    # Drift detection
    rolling_ic_window: int     = 50
    adwin_delta: float         = 0.002
    use_bonferroni: bool       = False   # v4.3.1: PSI is grouped; no per-feature cut
    drift_psi_threshold: float = 0.20    # v4.3.1: fixed threshold on feature groups

    # Feature pruning
    shap_prune_threshold: float = 0.001

    # Persistence
    model_dir: str             = "vpofa_models"

    # Meta-labeling
    use_meta_labeling: bool    = False
    meta_label_threshold: float = 0.5

    # v4.3: Kronos foundation-model forecast features and decision gate
    use_kronos: bool           = False
    # v4.3.1: split features and gate so the A/B/C/D arms can run separately.
    # Both default True: with use_kronos=True the v4.3 behaviour is kept.
    kronos_use_features: bool  = True
    kronos_use_gate: bool      = True
    kronos_model: str          = "NeoQuasar/Kronos-mini"
    kronos_lookback: int       = 400
    kronos_pred_len: int       = 10
    kronos_sample_count: int   = 8       # v4.3.1: < 8 gives no usable path share
    kronos_temperature: float  = 1.0
    kronos_top_p: float        = 0.9
    kronos_required: bool      = True        # when use_kronos: no forecast -> NO_TRADE
    kronos_min_expected_move_atr: float = 0.10   # floor in ATR units (cost floor also applies)
    kronos_min_edge: float     = 0.10        # min |expected return| / uncertainty
    kronos_min_up_prob: float  = 0.55        # min probability in the trade direction
    kronos_max_uncertainty_pct: float = 5.0  # max forecast uncertainty (% of price)
    kronos_size_scaling: bool  = True
    kronos_min_size_factor: float = 0.25

    # v4.0: Ensemble
    use_ensemble: bool         = False
    ensemble_models: tuple     = ("lightgbm", "catboost", "xgboost")
    ensemble_weight_method: str = "ic"    # "ic" | "equal" | "accuracy"

    # v4.0: Multi-timeframe
    use_multi_tf: bool         = False
    multi_tf_timeframes: tuple = ("5m", "15m", "1h")

    # v4.0: Portfolio risk
    max_portfolio_risk_pct: float = 2.0   # max % of portfolio at risk
    var_confidence: float      = 0.95     # VaR confidence level
    correlation_lookback: int  = 50       # bars for correlation matrix

    # v4.0: Online learning
    use_online_learning: bool  = False
    online_refit_bars: int     = 100      # bars between incremental refits

    # v4.0: Autoencoder
    use_autoencoder: bool      = False
    ae_latent_dim: int         = 10
    ae_epochs: int             = 50

    # v4.0: Regime-aware
    use_regime_models: bool    = False

    # v4.0: Backtester
    backtest_commission: float = 0.001    # 0.1% taker fee
    backtest_slippage_bps: int = 5        # slippage in basis points
    backtest_funding_rate: float = 0.0001 # per 8h funding rate

    # v4.0: Real LOB
    use_real_lob: bool         = False
    lob_ws_url: str            = "wss://stream.binance.com:9443/ws"
    lob_depth_levels: int      = 20

    # v4.0: Prometheus
    use_prometheus: bool       = False
    prometheus_port: int       = 8000


ML_CFG = MLConfig()


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_GROUPS: dict[str, list[str]] = {
    "price_returns": [
        "log_ret_1", "log_ret_3", "log_ret_5", "log_ret_10", "log_ret_20",
        "realized_vol_5", "realized_vol_20",
        "hl_range_atr", "momentum_10", "close_vs_open_pct",
    ],
    "volume_profile": [
        "dist_poc_pct", "dist_vah_pct", "dist_val_pct",
        "in_value_area", "va_width_atr",
        "nearest_hvn_dist_pct", "nearest_hvz_dist_pct",
        "profile_shape_enc", "va_position",
    ],
    "order_flow": [
        "delta_zscore", "delta_ma_ratio",
        "cvd_slope_3", "cvd_slope_10",
        "bull_div_flag", "bear_div_flag",
        "imb_ratio", "imb_ratio_ma5",
        "absorption_5bar", "stk_bid_5bar", "stk_ask_5bar",
        "delta_shift_up_5bar", "delta_shift_down_5bar",
        "buy_pressure_ratio",
    ],
    "technical": [
        "ma_ratio_20_50", "vwap_dist_pct", "vwap_sd_band",
        "atr_pct", "rsi_14", "bb_position",
        "vol_regime_pct", "trend_strength",
    ],
    "lob_proxies": [
        "effective_spread_proxy",
        "depth_imbalance",
        "order_flow_toxicity",
        "amihud_illiquidity",
        "kyle_lambda_proxy",
        "cancel_rate_proxy",
        "add_rate_proxy",
        "partial_exec_proxy",
    ],
    "lob_real": [   # v4.0: Real LOB features (populated by WebSocket)
        "real_bid_ask_spread",
        "real_depth_imbalance",
        "real_bid_depth",
        "real_ask_depth",
        "real_mid_price",
        "real_weighted_mid",
        "real_book_pressure",
    ],
    "vpofa_gates": [
        "gate1_in_range", "gate2_tests",
        "gate3_wick_ratio", "gate3_vol_ratio",
        "gate4_score", "tier_numeric",
        "is_dynamic_level", "lvn_dist_atr",
    ],
    "regime": [
        "is_ranging", "is_trending_up", "is_trending_down",
        "regime_persistence", "vol_trend",
    ],
    "multi_tf": [   # v4.0: Multi-timeframe features
        "mtf_ret_5m", "mtf_ret_15m", "mtf_ret_1h",
        "mtf_vol_5m", "mtf_vol_15m", "mtf_vol_1h",
        "mtf_trend_5m", "mtf_trend_15m", "mtf_trend_1h",
        "mtf_rsi_5m", "mtf_rsi_15m", "mtf_rsi_1h",
    ],
    "kronos": list(KRONOS_FEATURES),   # v4.3: Kronos foundation-model forecast features
    "latent": [],    # v4.0: Autoencoder latent features (dynamic)
}

ALL_FEATURES: list[str] = [
    f for group in FEATURE_GROUPS.values() for f in group
]


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _cfg_hash(cfg: MLConfig) -> str:
    # FIX 2.4: Include ALL fields (including dict fields like score_to_size).
    # Original excluded isinstance(v, dict) fields, so two configs differing
    # only in score_to_size produced the same hash — silent model collision.
    d = asdict(cfg)
    # Ensure nested dicts are deterministically serialized
    return hashlib.md5(
        json.dumps(d, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]


def _to_float(val, fallback: float = np.nan) -> float:
    if val is None: return fallback
    if isinstance(val, np.ndarray):
        if val.ndim == 0: val = val.item()
        else: return fallback
    if isinstance(val, np.generic): val = val.item()
    if isinstance(val, bool): return float(val)
    if isinstance(val, (int, float)): return float(val)
    return fallback


def _empty_features() -> dict[str, float]:
    return {f: np.nan for f in ALL_FEATURES}


# ─────────────────────────────────────────────────────────────────────────────
# KELLY CRITERION
# ─────────────────────────────────────────────────────────────────────────────

def kelly_fraction(win_rate: float, avg_win_loss_ratio: float) -> float:
    if avg_win_loss_ratio <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0
    f = (win_rate * avg_win_loss_ratio - (1 - win_rate)) / avg_win_loss_ratio
    return float(np.clip(f, 0.0, 1.0))


def kelly_half(win_rate: float, avg_win_loss_ratio: float) -> float:
    return kelly_fraction(win_rate, avg_win_loss_ratio) * 0.5


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL CORRELATION CHECK  — v4.0: with size reduction 1/sqrt(n)
# ─────────────────────────────────────────────────────────────────────────────

def check_signal_correlation(
    signals: list[dict],
    correlation_threshold: float = 0.70,
) -> list[dict]:
    """
    v4.0: Apply 1/sqrt(n) size reduction for correlated signal groups.
    If n signals share the same direction, each gets size reduced by 1/sqrt(n).
    """
    if len(signals) <= 1:
        for sig in signals:
            sig["correlation_warning"] = None
            sig["correlation_reduction"] = 1.0
        return signals

    longs  = [s for s in signals if s.get("dir") == "LONG"]
    shorts = [s for s in signals if s.get("dir") == "SHORT"]

    for group, label in [(longs, "LONG"), (shorts, "SHORT")]:
        n = len(group)
        if n > 1:
            reduction = 1.0 / np.sqrt(n)   # v4.0: 1/sqrt(n) reduction
            for sig in group:
                sig["correlation_warning"] = (
                    f"⚠️ {n} correlated {label} signals — "
                    f"size reduced to {reduction:.2f}× (1/√{n})"
                )
                sig["correlation_reduction"] = round(reduction, 3)
                # Apply reduction to size
                original_size = sig.get("ml_size_mult", sig.get("size_mult", 1.0))
                sig["ml_size_mult"] = round(float(original_size) * reduction, 3)

    for sig in signals:
        if "correlation_warning" not in sig:
            sig["correlation_warning"] = None
            sig["correlation_reduction"] = 1.0

    return signals


# ─────────────────────────────────────────────────────────────────────────────
# PORTFOLIO RISK MANAGEMENT  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PortfolioRisk:
    """v4.0: Portfolio-level risk metrics and position sizing."""
    total_risk_pct: float       = 0.0     # total portfolio at risk (%)
    var_95: float               = 0.0     # Value at Risk (95%)
    cvar_95: float              = 0.0     # Conditional VaR
    correlation_matrix: Any     = None    # correlation matrix between symbols
    position_sizes: dict        = field(default_factory=dict)
    max_risk_breached: bool     = False


def compute_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    position_size: float = 1.0,
) -> tuple[float, float]:
    """
    Compute VaR and CVaR (Expected Shortfall) from returns distribution.
    Returns (VaR, CVaR) as positive numbers representing potential loss.
    """
    if len(returns) < 30:
        return 0.0, 0.0
    sorted_returns = np.sort(returns)
    idx = int((1 - confidence) * len(sorted_returns))
    var = abs(sorted_returns[idx]) * position_size
    cvar = abs(sorted_returns[:idx+1].mean()) * position_size
    return float(var), float(cvar)


def compute_correlation_matrix(
    price_data: dict[str, pd.Series],
    lookback: int = 50,
) -> pd.DataFrame:
    """
    Compute correlation matrix from price series.
    price_data: {symbol: close_price_series}
    """
    if len(price_data) < 2:
        return pd.DataFrame()
    returns = {}
    for sym, prices in price_data.items():
        if len(prices) > lookback:
            returns[sym] = prices.pct_change().tail(lookback).values
    if len(returns) < 2:
        return pd.DataFrame()
    ret_df = pd.DataFrame(returns).dropna()
    if ret_df.empty or len(ret_df) < 10:
        return pd.DataFrame()
    return ret_df.corr()


def portfolio_risk_check(
    signals: list[dict],
    price_data: dict[str, pd.Series],
    cfg: MLConfig = ML_CFG,
) -> tuple[list[dict], PortfolioRisk]:
    """
    v4.0: Check portfolio-level risk and adjust sizes.
    - Computes VaR and CVaR
    - Checks total risk vs max_portfolio_risk_pct
    - Adjusts sizes using correlation-adjusted risk parity
    """
    if not signals:
        return signals, PortfolioRisk()

    # Compute correlation matrix
    corr_matrix = compute_correlation_matrix(
        price_data, cfg.correlation_lookback
    )

    price_keys = list(price_data.keys())

    def _resolve_symbol(sig: dict) -> str:
        # v4.1: signals from the dashboard do not always carry a symbol key
        sym = str(sig.get("symbol", "") or "")
        if sym in price_data:
            return sym
        return price_keys[0] if len(price_keys) == 1 else ""

    # Compute VaR for each signal
    total_risk = 0.0
    for sig in signals:
        sym = _resolve_symbol(sig)
        if sym in price_data and len(price_data[sym]) > 30:
            rets = price_data[sym].pct_change().tail(cfg.correlation_lookback).dropna().values
            size = float(sig.get("ml_size_mult", 0.5))
            var, cvar = compute_var(rets, cfg.var_confidence, size)
            sig["var_95"] = round(var, 4)
            sig["cvar_95"] = round(cvar, 4)
            total_risk += var

    # Check max risk
    max_risk = cfg.max_portfolio_risk_pct / 100.0
    risk_breached = total_risk > max_risk

    if risk_breached and total_risk > 0:
        scale = max_risk / total_risk
        for sig in signals:
            sig["ml_size_mult"] = round(float(sig.get("ml_size_mult", 0.5)) * scale, 3)

    pr = PortfolioRisk(
        total_risk_pct=round(total_risk * 100, 2),
        var_95=float(total_risk),
        correlation_matrix=corr_matrix,
        max_risk_breached=risk_breached,
    )

    # Apply correlation-adjusted sizing if matrix available
    if not corr_matrix.empty and len(signals) > 1:
        syms = [_resolve_symbol(s) for s in signals]
        available = [s for s in syms if s in corr_matrix.columns]
        if len(available) >= 2:
            sub_corr = corr_matrix.loc[available, available].values
            avg_corr = float(sub_corr[np.triu_indices_from(sub_corr, k=1)].mean())
            if avg_corr > 0.5:
                corr_damp = 1.0 / (1.0 + avg_corr)
                for sig in signals:
                    if _resolve_symbol(sig) in available:
                        sig["ml_size_mult"] = round(
                            float(sig.get("ml_size_mult", 0.5)) * corr_damp, 3
                        )

    return signals, pr


# ─────────────────────────────────────────────────────────────────────────────
# REAL LOB WEBSOCKET HANDLER  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

class BinanceLOBFeed:
    """
    v4.0: Real-time Level-2 order book data from Binance WebSocket.
    Computes real depth imbalance, bid-ask spread, and book pressure.
    """
    def __init__(self, symbol: str, depth: int = 20, ws_url: str = ""):
        self.symbol = symbol.lower().replace("/", "")
        self.depth = depth
        self.ws_url = ws_url or f"wss://stream.binance.com:9443/ws/{self.symbol}@depth{depth}@100ms"
        self.bids: deque = deque(maxlen=depth)
        self.asks: deque = deque(maxlen=depth)
        self.last_update = None
        self._ws = None
        self._thread = None
        self._running = False

    def start(self) -> None:
        ws_mod, ok = _try_import("websocket")
        if not ok:
            log.warning("websocket-client not installed — LOB feed unavailable")
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_ws, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._ws:
            try:
                self._ws.close()
            except OSError as exc:
                # FIX 4.2: Never bare-except. WS close errors on shutdown are benign.
                log.debug("LOB WS close error (benign): %s", exc)

    def _run_ws(self) -> None:
        ws_mod, _ = _try_import("websocket")
        if not ws_mod: return
        try:
            self._ws = ws_mod.WebSocketApp(
                self.ws_url,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
            )
            self._ws.run_forever(ping_interval=30)
        except Exception as exc:
            log.warning("LOB WebSocket error: %s", exc)

    def _on_message(self, ws, message: str) -> None:
        try:
            data = json.loads(message)
            if "b" in data:
                self.bids = deque(
                    [(float(p), float(q)) for p, q in data["b"][:self.depth]],
                    maxlen=self.depth
                )
            if "a" in data:
                self.asks = deque(
                    [(float(p), float(q)) for p, q in data["a"][:self.depth]],
                    maxlen=self.depth
                )
            self.last_update = datetime.now(timezone.utc)
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            # FIX 4.2: Catch specific exceptions. A malformed LOB message should
            # be logged at debug level and skipped — not silently swallowed.
            log.debug("LOB message parse error (skipping): %s", exc)

    def _on_error(self, ws, error) -> None:
        log.warning("LOB WS error: %s", error)

    def _on_close(self, ws, close_status, close_msg) -> None:
        log.info("LOB WS closed")

    def get_features(self) -> dict[str, float]:
        """Compute real LOB features from current order book snapshot."""
        if not self.bids or not self.asks:
            return {f: np.nan for f in FEATURE_GROUPS["lob_real"]}

        best_bid = self.bids[0][0] if self.bids else np.nan
        best_ask = self.asks[0][0] if self.asks else np.nan
        spread = best_ask - best_bid if not np.isnan(best_bid) else np.nan
        mid = (best_bid + best_ask) / 2 if not np.isnan(best_bid) else np.nan

        bid_depth = sum(q for _, q in self.bids)
        ask_depth = sum(q for _, q in self.asks)
        total_depth = bid_depth + ask_depth

        depth_imbalance = (bid_depth - ask_depth) / total_depth if total_depth > 0 else 0.0

        # Weighted mid price (size-weighted)
        bid_val = sum(p * q for p, q in self.bids)
        ask_val = sum(p * q for p, q in self.asks)
        weighted_mid = (bid_val + ask_val) / (bid_depth + ask_depth) if (bid_depth + ask_depth) > 0 else mid

        # Book pressure: (bid depth - ask depth) / total
        book_pressure = depth_imbalance

        return {
            "real_bid_ask_spread":  _to_float(spread),
            "real_depth_imbalance": _to_float(depth_imbalance),
            "real_bid_depth":       _to_float(bid_depth),
            "real_ask_depth":       _to_float(ask_depth),
            "real_mid_price":       _to_float(mid),
            "real_weighted_mid":    _to_float(weighted_mid),
            "real_book_pressure":   _to_float(book_pressure),
        }


# ─────────────────────────────────────────────────────────────────────────────
# VOLUME PROFILE — one shared engine (v4.1)
# Used by the Live tab, build_feature_matrix, generate_labels and run_backtest.
# Every call gets PAST bars only, so no future data can leak into a feature.
# ─────────────────────────────────────────────────────────────────────────────

def _vp_dict_from_arrays(
    highs: np.ndarray, lows: np.ndarray, volumes: np.ndarray, bins: int = 80,
) -> dict:
    """Build one volume-profile dictionary from OHLCV arrays."""
    from scipy.signal import find_peaks
    if len(highs) < 2:
        return {}
    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    if not np.isfinite(p_min) or not np.isfinite(p_max) or p_min >= p_max:
        return {}
    edges   = np.linspace(p_min, p_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    ranges  = np.where(highs != lows, highs - lows, 1e-9)
    overlap = np.maximum(
        0.0,
        np.minimum(highs[None, :], edges[1:, None])
        - np.maximum(lows[None, :], edges[:-1, None]),
    )
    profile = (overlap * volumes[None, :] / ranges[None, :]).sum(axis=1)
    total   = float(profile.sum())
    if total <= 0:
        return {}
    poc_idx = int(np.argmax(profile))
    poc     = centers[poc_idx]
    target  = total * 0.70
    lo = hi = poc_idx
    va_vol  = profile[poc_idx]
    while va_vol < target:
        up = profile[hi + 1] if hi < bins - 1 else 0.0
        dn = profile[lo - 1] if lo > 0 else 0.0
        if up == 0 and dn == 0:
            break
        if up >= dn and hi < bins - 1:
            hi += 1
            va_vol += profile[hi]
        elif lo > 0:
            lo -= 1
            va_vol += profile[lo]
        else:
            break
    hvn_idx, _ = find_peaks(profile, height=np.percentile(profile, 60), distance=3)
    hvz_mask   = profile >= np.percentile(profile, 90)
    return dict(
        centers=centers, profile=profile, poc=poc,
        vah=centers[hi], val=centers[lo],
        hvn=centers[hvn_idx], hvz=centers[hvz_mask],
        p_min=p_min, p_max=p_max,
        bin_w=(p_max - p_min) / bins, shape="D-shape",
    )


def _vp_arrays_at(
    highs: np.ndarray, lows: np.ndarray, volumes: np.ndarray,
    i: int, bins: int = 80, max_bars: int = 200,
) -> dict:
    """VP for bar i from bars [i-max_bars+1 .. i] only — never future bars."""
    lo = max(0, i - int(max_bars) + 1) if max_bars and max_bars > 0 else 0
    return _vp_dict_from_arrays(
        highs[lo:i + 1], lows[lo:i + 1], volumes[lo:i + 1], bins,
    )


def compute_vp(df: pd.DataFrame, bins: int = 80, max_bars: int = 200) -> dict:
    """Volume profile from the last `max_bars` bars of df (past data only)."""
    if df is None or len(df) == 0:
        return {}
    if max_bars and max_bars > 0 and len(df) > max_bars:
        df = df.tail(int(max_bars))
    return _vp_dict_from_arrays(
        df["high"].to_numpy(dtype=float),
        df["low"].to_numpy(dtype=float),
        df["volume"].to_numpy(dtype=float),
        bins,
    )


def compute_vp_at(df: pd.DataFrame, i: int, bins: int = 80, max_bars: int = 200) -> dict:
    """VP for bar position i of df, from that bar and up to max_bars-1 past bars."""
    return _vp_arrays_at(
        df["high"].to_numpy(dtype=float),
        df["low"].to_numpy(dtype=float),
        df["volume"].to_numpy(dtype=float),
        i, bins, max_bars,
    )


# ─────────────────────────────────────────────────────────────────────────────
# INCREMENTAL VOLUME PROFILE  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

class IncrementalVP:
    """
    v4.0: Rolling volume profile that updates incrementally.
    Avoids recomputing from scratch each bar.
    """
    def __init__(self, n_bins: int = 80, max_bars: int = 200):
        self.n_bins = n_bins
        self.max_bars = max_bars
        self.profile = np.zeros(n_bins)
        self.edges: Optional[np.ndarray] = None
        self.centers: Optional[np.ndarray] = None
        self.p_min = np.inf
        self.p_max = -np.inf
        self._bar_buffer: deque = deque(maxlen=max_bars)
        self._needs_recompute = True

    def update(self, high: float, low: float, volume: float) -> None:
        """Add a new bar and update profile incrementally."""
        if self.edges is None or high > self.p_max or low < self.p_min:
            self._bar_buffer.append((high, low, volume))
            self._needs_recompute = True
            self.p_min = min(self.p_min, low)
            self.p_max = max(self.p_max, high)
            if self._needs_recompute and len(self._bar_buffer) >= 20:
                self._recompute()
            return

        # v4.1: Subtract the bar that drops out of the rolling buffer.
        # The old code kept adding volume forever, so the 'rolling' profile
        # accumulated stale bars until a new price extreme forced a recompute.
        if len(self._bar_buffer) == self._bar_buffer.maxlen:
            old_h, old_l, old_v = self._bar_buffer[0]
            old_range = old_h - old_l if old_h != old_l else 1e-9
            for i in range(self.n_bins):
                overlap_old = max(0.0, min(old_h, self.edges[i + 1]) - max(old_l, self.edges[i]))
                self.profile[i] = max(0.0, self.profile[i] - old_v * overlap_old / old_range)
        self._bar_buffer.append((high, low, volume))
        ranges = high - low if high != low else 1e-9
        for i in range(self.n_bins):
            lo_edge = self.edges[i]
            hi_edge = self.edges[i + 1]
            overlap = max(0.0, min(high, hi_edge) - max(low, lo_edge))
            self.profile[i] += volume * overlap / ranges

    def _recompute(self) -> None:
        if not self._bar_buffer:
            return
        self.p_min = min(b[1] for b in self._bar_buffer)
        self.p_max = max(b[0] for b in self._bar_buffer)
        if self.p_min >= self.p_max:
            return
        self.edges = np.linspace(self.p_min, self.p_max, self.n_bins + 1)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.profile = np.zeros(self.n_bins)

        # FIX 3.1: Replace nested Python loops (O(max_bars × n_bins) iterations
        # in pure Python) with NumPy broadcasting.  The dashboard's _compute_vp
        # already demonstrates the correct vectorised approach — mirror it here.
        highs_arr = np.array([b[0] for b in self._bar_buffer])   # (B,)
        lows_arr  = np.array([b[1] for b in self._bar_buffer])   # (B,)
        vols_arr  = np.array([b[2] for b in self._bar_buffer])   # (B,)
        ranges_arr = np.where(highs_arr != lows_arr, highs_arr - lows_arr, 1e-9)  # (B,)

        # Vectorised over bins — shape (n_bins, B) via broadcasting
        lo_edges = self.edges[:-1, None]   # (n_bins, 1)
        hi_edges = self.edges[1:,  None]   # (n_bins, 1)
        overlap = np.maximum(
            0.0,
            np.minimum(highs_arr[None, :], hi_edges) - np.maximum(lows_arr[None, :], lo_edges)
        )  # (n_bins, B)
        self.profile = (overlap * vols_arr[None, :] / ranges_arr[None, :]).sum(axis=1)
        self._needs_recompute = False

    def get_vp_dict(self) -> dict:
        """Return VP dictionary compatible with existing code."""
        if self.centers is None or self.profile.sum() == 0:
            return {}
        from scipy.signal import find_peaks
        poc_idx = int(np.argmax(self.profile))
        poc = self.centers[poc_idx]
        total = self.profile.sum()
        target = total * 0.70
        lo = hi = poc_idx
        va_vol = self.profile[poc_idx]
        while va_vol < target:
            up = self.profile[hi + 1] if hi < self.n_bins - 1 else 0.0
            dn = self.profile[lo - 1] if lo > 0 else 0.0
            if up == 0 and dn == 0: break
            if up >= dn and hi < self.n_bins - 1:
                hi += 1; va_vol += self.profile[hi]
            elif lo > 0:
                lo -= 1; va_vol += self.profile[lo]
            else: break
        hvn_idx, _ = find_peaks(self.profile, height=np.percentile(self.profile, 60), distance=3)
        hvz_mask = self.profile >= np.percentile(self.profile, 90)
        return dict(
            centers=self.centers, profile=self.profile,
            poc=poc, vah=self.centers[hi], val=self.centers[lo],
            hvn=self.centers[hvn_idx], hvz=self.centers[hvz_mask],
            p_min=self.p_min, p_max=self.p_max,
            bin_w=(self.p_max - self.p_min) / self.n_bins, shape="D-shape",
        )


# ─────────────────────────────────────────────────────────────────────────────
# REGIME DETECTOR  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

def detect_regime(df: pd.DataFrame, lookback: int = 50) -> str:
    """
    v4.0: Classify market regime as TRENDING_UP, TRENDING_DOWN, RANGING, or VOLATILE.
    Uses ADX-like logic + volatility regime.
    """
    if len(df) < lookback:
        return "UNKNOWN"

    closes = df["close"].tail(lookback)

    # Trend strength: R² of linear regression
    x = np.arange(len(closes))
    y = closes.values
    if len(x) < 10:
        return "UNKNOWN"
    coeffs = np.polyfit(x, y, 1)
    y_pred = np.polyval(coeffs, x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    # Volatility regime
    rets = closes.pct_change().dropna()
    vol = float(rets.std()) if len(rets) > 5 else 0
    vol_median = float(df["close"].pct_change().tail(200).std()) if len(df) > 200 else vol
    is_volatile = vol > vol_median * 1.5 if vol_median > 0 else False

    # Direction
    slope = coeffs[0]
    price_range = y[-1] - y[0]
    pct_move = price_range / y[0] * 100 if y[0] > 0 else 0

    if is_volatile:
        return "VOLATILE"
    if r_squared > 0.5:
        if pct_move > 1.0:
            return "TRENDING_UP"
        elif pct_move < -1.0:
            return "TRENDING_DOWN"
    return "RANGING"


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE ML SCORE THRESHOLD  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

def compute_adaptive_threshold(
    closed_trades: list[dict],
    cfg: MLConfig = ML_CFG,
) -> float:
    """
    v4.0: Adaptively adjust min_ml_score based on recent performance.
    If recent win rate < 40%, raise threshold (more conservative).
    If recent win rate > 65%, lower threshold (more aggressive).
    """
    if not closed_trades or len(closed_trades) < 10:
        return cfg.min_ml_score

    recent = closed_trades[-cfg.adaptive_lookback:]
    wins = sum(1 for t in recent if t.get("outcome") == "TP Hit")
    wr = wins / len(recent) if recent else 0.5

    if wr < 0.40:
        # Poor performance — raise threshold
        new_threshold = min(cfg.min_ml_score + 0.10, cfg.adaptive_max_score)
    elif wr < 0.50:
        # Below average — slightly raise
        new_threshold = min(cfg.min_ml_score + 0.05, cfg.adaptive_max_score)
    elif wr > 0.65:
        # Strong performance — lower threshold
        new_threshold = max(cfg.min_ml_score - 0.05, cfg.adaptive_min_score)
    else:
        new_threshold = cfg.min_ml_score

    return round(new_threshold, 2)


# ─────────────────────────────────────────────────────────────────────────────
# AUTOENCODER FEATURE COMPRESSION  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

class FeatureAutoencoder:
    """
    v4.0: Train a simple autoencoder on the feature matrix.
    Replace raw features with latent representation for denoising.
    """
    def __init__(self, input_dim: int, latent_dim: int = 10):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = None
        self.decoder = None
        self.is_trained = False
        self._torch_ok = False

    def train(self, X: pd.DataFrame, epochs: int = 50, lr: float = 0.001) -> None:
        torch_mod, ok = _try_import("torch")
        if not ok:
            log.warning("PyTorch not available — autoencoder disabled")
            return
        self._torch_ok = True

        X_filled = X.fillna(0).values.astype(np.float32)
        n_samples, n_features = X_filled.shape
        self.input_dim = n_features

        nn = torch_mod.nn
        optim = torch_mod.optim

        class Encoder(nn.Module):
            def __init__(self, inp, hid, lat):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(inp, hid), nn.ReLU(),
                    nn.Linear(hid, lat),
                )
            def forward(self, x): return self.net(x)

        class Decoder(nn.Module):
            def __init__(self, lat, hid, inp):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(lat, hid), nn.ReLU(),
                    nn.Linear(hid, inp),
                )
            def forward(self, x): return self.net(x)

        hid = max(32, (n_features + self.latent_dim) // 2)
        self.encoder = Encoder(n_features, hid, self.latent_dim)
        self.decoder = Decoder(self.latent_dim, hid, n_features)

        X_tensor = torch_mod.tensor(X_filled)
        dataset = torch_mod.utils.data.TensorDataset(X_tensor)
        loader = torch_mod.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

        optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=lr,
        )
        criterion = nn.MSELoss()

        self.encoder.train()
        self.decoder.train()
        for epoch in range(epochs):
            total_loss = 0
            for (batch,) in loader:
                optimizer.zero_grad()
                latent = self.encoder(batch)
                reconstructed = self.decoder(latent)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                log.info("AE epoch %d/%d loss=%.6f", epoch+1, epochs, total_loss/len(loader))

        self.is_trained = True

    def encode(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_trained or not self._torch_ok:
            return X
        torch_mod, _ = _try_import("torch")
        if torch_mod is None: return X

        X_filled = X.fillna(0).values.astype(np.float32)
        X_tensor = torch_mod.tensor(X_filled)
        self.encoder.eval()
        with torch_mod.no_grad():
            latent = self.encoder(X_tensor).numpy()
        cols = [f"latent_{i}" for i in range(self.latent_dim)]
        return pd.DataFrame(latent, index=X.index, columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# MARKET CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def _classify_market_local(df: pd.DataFrame, vp: dict) -> str:
    return detect_regime(df)  # v4.0: use regime detector


# ─────────────────────────────────────────────────────────────────────────────
# SMOOTHED ATR COMPUTATION  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

def compute_smoothed_atr(df: pd.DataFrame, period: int = 14, smooth: int = 10) -> pd.Series:
    """
    v4.0: Compute ATR smoothed with SMA to reduce short-term noise impact.
    Used for stop/target distances instead of raw ATR.
    """
    hl  = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"]  - df["close"].shift()).abs()
    atr = pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(period).mean()
    # Smooth with SMA
    return atr.rolling(smooth).mean() if smooth > 1 else atr


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING — single bar
# ─────────────────────────────────────────────────────────────────────────────

def compute_order_flow(df: pd.DataFrame, timeframe: str = "5m") -> pd.DataFrame:
    """Add the order-flow, ATR, VWAP and divergence columns to OHLCV bars."""
    df  = df.copy()
    rng = (df["high"] - df["low"]).replace(0, 1e-9)
    df["buy_vol"]  = (df["close"] - df["low"])  / rng * df["volume"]
    df["sell_vol"] = (df["high"]  - df["close"]) / rng * df["volume"]
    df["delta"]    = df["buy_vol"] - df["sell_vol"]
    df["cvd"]      = df["delta"].cumsum()
    df["imb_ratio"] = (
        df["buy_vol"] / df["sell_vol"].replace(0, 1e-9)
    ).clip(0, 10)

    hl  = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"]  - df["close"].shift()).abs()
    df["atr"] = (
        pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(14).mean()
    )
    df["atr_smoothed"] = compute_smoothed_atr(df, period=14, smooth=10)

    typ = (df["high"] + df["low"] + df["close"]) / 3
    _bars_per_session = {"5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}
    session_bars      = _bars_per_session.get(timeframe, 96)

    if session_bars == 1 or timeframe == "1d":
        df["vwap"]    = typ
        df["vwap_sd"] = pd.Series(0.0, index=df.index)
    else:
        session_id     = np.arange(len(df)) // session_bars
        session_series = pd.Series(session_id, index=df.index)
        typ_vol        = typ * df["volume"]
        df["vwap"]     = (
            typ_vol.groupby(session_series).cumsum()
            / df["volume"].groupby(session_series).cumsum().replace(0, np.nan)
        )
        cum_tv2       = (
            (typ ** 2) * df["volume"]
        ).groupby(session_series).cumsum()
        cum_v         = df["volume"].groupby(session_series).cumsum()
        df["vwap_sd"] = (
            (cum_tv2 / cum_v) - df["vwap"] ** 2
        ).clip(lower=0).pow(0.5)

    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()

    dpc     = df["close"].pct_change().abs() * 100
    avg_dpc = dpc.rolling(20).mean()
    df["absorption"]      = (
        (df["delta"].abs() / df["volume"] > 0.25) & (dpc < avg_dpc * 0.5)
    )
    df["stk_bid"] = (
        (df["imb_ratio"] > 3)
        & (df["imb_ratio"].shift(1) > 3)
        & (df["imb_ratio"].shift(2) > 3)
    )
    df["stk_ask"] = (
        (df["imb_ratio"] < 0.33)
        & (df["imb_ratio"].shift(1) < 0.33)
        & (df["imb_ratio"].shift(2) < 0.33)
    )

    w = 15
    df["bull_div"] = (
        (df["close"] == df["close"].rolling(w).min())
        & (df["cvd"] > df["cvd"].rolling(w).min())
    )
    df["bear_div"] = (
        (df["close"] == df["close"].rolling(w).max())
        & (df["cvd"] < df["cvd"].rolling(w).max())
    )
    df["delta_shift_up"]   = (df["delta"] > 0) & (df["delta"].shift(1) < 0)
    df["delta_shift_down"] = (df["delta"] < 0) & (df["delta"].shift(1) > 0)

    return df.dropna(subset=["open", "high", "low", "close", "volume"])


def engineer_features(
    df: pd.DataFrame,
    vp: dict,
    signal: Optional[dict] = None,
    cfg: MLConfig = ML_CFG,
    lob_feed: Optional[BinanceLOBFeed] = None,
    multi_tf_data: Optional[dict[str, pd.DataFrame]] = None,
    kronos_features: Optional[dict] = None,
) -> dict[str, float]:
    """
    Compute one feature vector for df.iloc[-1].
    v4.0: Includes real LOB features, multi-timeframe features.
    """
    if df is None or df.empty or not vp:
        return _empty_features()

    cur   = df.iloc[-1]
    close = _to_float(cur["close"])
    if np.isnan(close) or close <= 0:
        return _empty_features()

    feat: dict[str, float] = {}

    hi_   = _to_float(cur["high"])
    lo_   = _to_float(cur["low"])
    op_   = _to_float(cur["open"])
    vol_  = _to_float(cur["volume"])

    # v4.0: Use smoothed ATR if configured
    if cfg.use_smoothed_atr and "atr_smoothed" in df.columns:
        atr = _to_float(cur["atr_smoothed"])
    elif "atr" in df.columns:
        atr = _to_float(cur["atr"])
    else:
        atr = np.nan
    atr_ok = (not np.isnan(atr)) and atr > 0

    closes   = df["close"]
    log_rets = np.log(closes / closes.shift(1))

    # ── 1. Price & Returns ────────────────────────────────────────────────
    for w in cfg.return_windows:
        key = f"log_ret_{w}"
        feat[key] = (
            _to_float(log_rets.iloc[-1]) if w == 1 else
            (float(np.log(close / float(closes.iloc[-w]))) if len(closes) > w else np.nan)
        )
    for w in cfg.vol_windows:
        feat[f"realized_vol_{w}"] = float(log_rets.tail(w).std()) if len(log_rets) > w else np.nan
    feat["hl_range_atr"]      = (hi_ - lo_) / atr if atr_ok else np.nan
    feat["momentum_10"]       = float(np.log(close / float(closes.iloc[-10]))) if len(closes) > 10 else np.nan
    feat["close_vs_open_pct"] = (close - op_) / op_ * 100 if op_ else np.nan

    # ── 2. Volume Profile ─────────────────────────────────────────────────
    poc      = _to_float(vp.get("poc", close), close)
    vah      = _to_float(vp.get("vah", close), close)
    val      = _to_float(vp.get("val", close), close)
    va_width = vah - val
    feat["dist_poc_pct"]  = (close - poc) / poc * 100 if poc else np.nan
    feat["dist_vah_pct"]  = (close - vah) / vah * 100 if vah else np.nan
    feat["dist_val_pct"]  = (close - val) / val * 100 if val else np.nan
    feat["in_value_area"] = float(min(val, vah) <= close <= max(val, vah))
    feat["va_width_atr"]  = va_width / atr if atr_ok else np.nan
    hvns = [_to_float(h) for h in list(vp.get("hvn", []))]
    hvzs = [_to_float(h) for h in list(vp.get("hvz", []))]
    hvns = [h for h in hvns if not np.isnan(h)]
    hvzs = [h for h in hvzs if not np.isnan(h)]
    feat["nearest_hvn_dist_pct"] = min(abs(close - h) / close * 100 for h in hvns) if hvns else np.nan
    feat["nearest_hvz_dist_pct"] = min(abs(close - h) / close * 100 for h in hvzs) if hvzs else np.nan
    shape_map = {"P-shape": 1.0, "b-shape": -1.0, "D-shape": 0.0, "B-shape": 0.5, "Unknown": np.nan}
    feat["profile_shape_enc"] = shape_map.get(str(vp.get("shape", "Unknown")), np.nan)
    feat["va_position"]       = (close - val) / va_width if va_width > 0 else 0.5

    # ── 3. Order Flow ─────────────────────────────────────────────────────
    delta = df["delta"] if "delta" in df.columns else pd.Series(dtype=float)
    cvd   = df["cvd"]   if "cvd"   in df.columns else pd.Series(dtype=float)
    if not delta.empty:
        d_mean = _to_float(delta.rolling(20).mean().iloc[-1])
        d_std  = _to_float(delta.rolling(20).std().iloc[-1])
        d_cur  = _to_float(delta.iloc[-1])
        feat["delta_zscore"]   = (d_cur - d_mean) / d_std if (not np.isnan(d_std) and d_std > 0) else 0.0
        feat["delta_ma_ratio"] = d_cur / d_mean if (not np.isnan(d_mean) and d_mean != 0) else np.nan
    else:
        feat["delta_zscore"]   = np.nan
        feat["delta_ma_ratio"] = np.nan
    if not cvd.empty:
        for w in cfg.cvd_slope_windows:
            feat[f"cvd_slope_{w}"] = float(cvd.diff().tail(w).mean()) if len(cvd) > w else np.nan
    else:
        for w in cfg.cvd_slope_windows:
            feat[f"cvd_slope_{w}"] = np.nan
    lb = cfg.of_lookback
    for col, fname, use_any in [
        ("bull_div", "bull_div_flag", True), ("bear_div", "bear_div_flag", True),
        ("stk_bid", "stk_bid_5bar", False), ("stk_ask", "stk_ask_5bar", False),
        ("absorption", "absorption_5bar", False),
        ("delta_shift_up", "delta_shift_up_5bar", False),
        ("delta_shift_down", "delta_shift_down_5bar", False),
    ]:
        if col in df.columns:
            tail = df[col].tail(lb)
            feat[fname] = float(bool(tail.any())) if use_any else float(tail.sum())
        else:
            feat[fname] = np.nan
    feat["imb_ratio"]     = _to_float(cur["imb_ratio"]) if "imb_ratio" in df.columns else np.nan
    feat["imb_ratio_ma5"] = float(df["imb_ratio"].tail(5).mean()) if "imb_ratio" in df.columns else np.nan
    if "buy_vol" in df.columns and "sell_vol" in df.columns:
        bv = float(df["buy_vol"].tail(lb).sum())
        sv = float(df["sell_vol"].tail(lb).sum())
        feat["buy_pressure_ratio"] = bv / (bv + sv) if (bv + sv) > 0 else 0.5
    else:
        feat["buy_pressure_ratio"] = np.nan

    # ── 4. Technical ──────────────────────────────────────────────────────
    ma20    = _to_float(cur["ma20"])    if "ma20"    in df.columns else np.nan
    ma50    = _to_float(cur["ma50"])    if "ma50"    in df.columns else np.nan
    vwap    = _to_float(cur["vwap"])    if "vwap"    in df.columns else np.nan
    vwap_sd = _to_float(cur["vwap_sd"]) if "vwap_sd" in df.columns else 0.0
    feat["ma_ratio_20_50"] = (ma20 / ma50 - 1) * 100 if (not np.isnan(ma20) and not np.isnan(ma50) and ma50 > 0) else np.nan
    feat["vwap_dist_pct"]  = (close / vwap - 1) * 100 if (not np.isnan(vwap) and vwap > 0) else np.nan
    feat["vwap_sd_band"]   = (close - vwap) / vwap_sd if (not np.isnan(vwap) and vwap_sd and vwap_sd > 0) else np.nan
    feat["atr_pct"] = atr / close * 100 if atr_ok else np.nan
    if len(closes) > cfg.rsi_period:
        # v4.1: exactly rsi_period diffs (old code averaged 15 diffs, not 14)
        dc = closes.diff().tail(cfg.rsi_period)
        gains  = float(dc.clip(lower=0).mean())
        losses = float((-dc.clip(upper=0)).mean())
        feat["rsi_14"] = 100.0 - 100.0 / (1.0 + gains / losses) if losses > 0 else 100.0
    else:
        feat["rsi_14"] = np.nan
    if len(closes) >= cfg.bb_period:
        bb_mean = float(closes.tail(cfg.bb_period).mean())
        bb_std  = float(closes.tail(cfg.bb_period).std())
        bb_lower = bb_mean - cfg.bb_std * bb_std
        bb_upper = bb_mean + cfg.bb_std * bb_std
        band_width = bb_upper - bb_lower
        feat["bb_position"] = (close - bb_lower) / band_width if band_width > 0 else 0.5
    else:
        feat["bb_position"] = np.nan
    if "volume" in df.columns and len(df) >= 50:
        feat["vol_regime_pct"] = float((df["volume"].tail(50) < vol_).mean() * 100)
    else:
        feat["vol_regime_pct"] = np.nan
    if atr_ok and len(df) >= 15:
        # v4.1: rolling(14) needs 14 diffs = 15 bars (old code used 13 diffs)
        dm_plus  = float(df["high"].diff().clip(lower=0).tail(14).mean())
        dm_minus = float((-df["low"].diff()).clip(lower=0).tail(14).mean())
        feat["trend_strength"] = abs(dm_plus - dm_minus) / atr
    else:
        feat["trend_strength"] = np.nan

    # ── 5. LOB Proxies ────────────────────────────────────────────────────
    hl_range  = hi_ - lo_
    d_cur_lob = _to_float(delta.iloc[-1]) if not delta.empty else 0.0
    log_ret_1 = feat.get("log_ret_1", np.nan)
    feat["effective_spread_proxy"] = hl_range / (2 * close) * 100 if close > 0 else np.nan
    if "buy_vol" in df.columns and "sell_vol" in df.columns:
        bv_c = _to_float(cur["buy_vol"]); sv_c = _to_float(cur["sell_vol"])
        feat["depth_imbalance"] = bv_c / (bv_c + sv_c) - 0.5 if (bv_c + sv_c) > 0 else 0.0
    else:
        feat["depth_imbalance"] = np.nan
    feat["order_flow_toxicity"] = abs(d_cur_lob) / vol_ if (not delta.empty and vol_ > 0) else np.nan
    feat["amihud_illiquidity"]  = abs(log_ret_1) / vol_ * 1e6 if (vol_ > 0 and not np.isnan(log_ret_1)) else np.nan
    feat["kyle_lambda_proxy"]   = log_ret_1 / d_cur_lob * 1e4 if (d_cur_lob != 0 and not np.isnan(log_ret_1)) else np.nan
    upper_wick = hi_ - max(close, op_); lower_wick = min(close, op_) - lo_
    feat["cancel_rate_proxy"] = (upper_wick + lower_wick) / hl_range if hl_range > 0 else 0.0
    if "volume" in df.columns and len(df) >= 7:
        # v4.1: mean of the 6 previous bars (tail(7).iloc[:-1]), matching training
        vol_ma5 = float(df["volume"].tail(7).iloc[:-1].mean())
        feat["add_rate_proxy"] = vol_ / vol_ma5 if vol_ma5 > 0 else 1.0
    else:
        feat["add_rate_proxy"] = np.nan
    feat["partial_exec_proxy"] = abs(close - op_) / hl_range if hl_range > 0 else 1.0

    # ── 5b. Real LOB (v4.0) ──────────────────────────────────────────────
    if lob_feed is not None:
        lob_feats = lob_feed.get_features()
        for fname in FEATURE_GROUPS["lob_real"]:
            feat[fname] = lob_feats.get(fname, np.nan)
    else:
        for fname in FEATURE_GROUPS["lob_real"]:
            feat[fname] = np.nan

    # ── 6. VPOFA Gates ────────────────────────────────────────────────────
    if signal is not None:
        gs = signal.get("gate_status")
        tier_map = {"A+": 5, "A": 4, "B": 3, "C": 2, "BT": 2, "D": 1}
        feat["gate1_in_range"]   = 1.0 if (gs and getattr(gs, "gate1_level", None)) else 0.0
        feat["gate2_tests"]      = float(gs.gate2_tests) if gs else 0.0
        feat["gate3_wick_ratio"] = _to_float(gs.gate3_details.get("wick_ratio")) if gs else np.nan
        feat["gate3_vol_ratio"]  = _to_float(gs.gate3_details.get("vol_ratio"))  if gs else np.nan
        feat["gate4_score"]      = float(gs.gate4_score) if gs else 0.0
        feat["tier_numeric"]     = float(tier_map.get(str(signal.get("tier", "D")), 1))
        feat["is_dynamic_level"] = float(str(signal.get("level_name", "")) not in ("HVN", "HVZ", "VAL", "VAH"))
        all_levels = hvns + hvzs + [vah, val]
        lvn_dist   = min(abs(close - h) for h in all_levels) if all_levels else 0.0
        feat["lvn_dist_atr"] = lvn_dist / atr if atr_ok else np.nan
    else:
        for fname in FEATURE_GROUPS["vpofa_gates"]:
            feat[fname] = np.nan

    # ── 7. Regime ─────────────────────────────────────────────────────────
    # v4.1: Match build_feature_matrix exactly. The old live path used
    # detect_regime() (a 50-bar regression) while training used VP thresholds,
    # so live feature values did not match what the model was trained on.
    if close > vah * 1.005:
        state = "TRENDING_UP"
    elif close < val * 0.995:
        state = "TRENDING_DOWN"
    else:
        state = "RANGING"
    feat["is_ranging"]       = float(state == "RANGING")
    feat["is_trending_up"]   = float(state == "TRENDING_UP")
    feat["is_trending_down"] = float(state == "TRENDING_DOWN")
    feat["regime_persistence"] = float((df["close"].tail(5) > poc).sum()) if len(df) >= 5 else np.nan
    # v4.1: Same windows as build_feature_matrix:
    # early = std of returns 30..10 bars ago, late = std of last 10 bars
    if len(log_rets) >= 30:
        vol_early = float(log_rets.iloc[-30:-10].std())
        vol_late  = float(log_rets.iloc[-10:].std())
        feat["vol_trend"] = (vol_late / vol_early - 1) if vol_early > 0 else 0.0
    else:
        feat["vol_trend"] = np.nan

    # ── 8. Multi-timeframe (v4.0) ────────────────────────────────────────
    if multi_tf_data:
        for tf_name, tf_df in multi_tf_data.items():
            if tf_df is not None and len(tf_df) > 20:
                tf_closes = tf_df["close"]
                tf_rets = tf_closes.pct_change()
                dc = tf_closes.diff()
                tf_key = tf_name.replace("m", "").replace("h", "h")
                feat[f"mtf_ret_{tf_key}"]  = _to_float(tf_rets.iloc[-1])
                feat[f"mtf_vol_{tf_key}"]  = _to_float(tf_rets.tail(20).std())
                # Simple trend: close vs 20-SMA
                sma20 = tf_closes.rolling(20).mean()
                feat[f"mtf_trend_{tf_key}"] = _to_float(tf_closes.iloc[-1] / sma20.iloc[-1] - 1) if len(sma20.dropna()) > 0 else np.nan
                # RSI
                if len(tf_closes) > 15:
                    gains = dc.clip(lower=0).rolling(14).mean()
                    losses = (-dc.clip(upper=0)).rolling(14).mean()
                    rsi = 100 - 100 / (1 + gains / losses.replace(0, np.nan))
                    feat[f"mtf_rsi_{tf_key}"] = _to_float(rsi.iloc[-1])
                else:
                    feat[f"mtf_rsi_{tf_key}"] = np.nan

    for fname in FEATURE_GROUPS["multi_tf"]:
        if fname not in feat:
            feat[fname] = np.nan

    # ── v4.3: Kronos forecast features (current bar forecast, past data only)
    for fname in KRONOS_FEATURES:
        val = kronos_features.get(fname, np.nan) if kronos_features else np.nan
        feat[fname] = _to_float(val)

    # ── Latent features placeholder (populated by autoencoder) ────────────
    for fname in FEATURE_GROUPS.get("latent", []):
        feat[fname] = np.nan

    return {f: _to_float(feat.get(f, np.nan)) for f in ALL_FEATURES}


# ─────────────────────────────────────────────────────────────────────────────
# VECTORIZED FEATURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(
    df: pd.DataFrame,
    vp: Optional[dict] = None,
    cfg: MLConfig = ML_CFG,
    step: int = 1,
    kronos_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute feature vectors for every bar.

    v4.1: Volume-profile features are computed per bar from past bars only
    (cfg.vp_window_bars). The `vp` argument is kept for compatibility and is
    no longer used for features, so no full-window profile can leak future data.
    """
    n = len(df)
    if n < 55:
        return pd.DataFrame(columns=ALL_FEATURES)

    close  = df["close"]; high = df["high"]; low = df["low"]
    opn    = df["open"]; volume = df["volume"]
    log_rets = np.log(close / close.shift(1))

    if cfg.use_smoothed_atr and "atr_smoothed" in df.columns:
        atr = df["atr_smoothed"]
    elif "atr" in df.columns:
        atr = df["atr"]
    else:
        atr = close.rolling(14).std()

    res: dict[str, pd.Series] = {}

    for w in cfg.return_windows:
        res[f"log_ret_{w}"] = log_rets if w == 1 else np.log(close / close.shift(w))
    for w in cfg.vol_windows:
        res[f"realized_vol_{w}"] = log_rets.rolling(w).std()
    res["hl_range_atr"] = (high - low) / atr.replace(0, np.nan)
    res["momentum_10"] = np.log(close / close.shift(10))
    res["close_vs_open_pct"] = (close - opn) / opn.replace(0, np.nan) * 100

    # v4.1: Per-bar volume profile from past bars only (no look-ahead).
    # Bar i uses bars [max(0, i-window+1) .. i]. The last row therefore equals
    # the Live tab, which calls compute_vp(df, max_bars=cfg.vp_window_bars).
    window = int(getattr(cfg, "vp_window_bars", 200) or 200)
    highs_np = high.to_numpy(dtype=float)
    lows_np  = low.to_numpy(dtype=float)
    vol_np   = volume.to_numpy(dtype=float)
    close_np = close.to_numpy(dtype=float)
    poc_a = np.full(n, np.nan)
    vah_a = np.full(n, np.nan)
    val_a = np.full(n, np.nan)
    hvn_dist_a = np.full(n, np.nan)
    hvz_dist_a = np.full(n, np.nan)
    shape_a    = np.full(n, np.nan)
    shape_map  = {"P-shape": 1.0, "b-shape": -1.0, "D-shape": 0.0, "B-shape": 0.5, "Unknown": np.nan}
    for i in range(19, n):
        st_i = _vp_arrays_at(highs_np, lows_np, vol_np, i, bins=80, max_bars=window)
        if not st_i:
            continue
        poc_a[i] = st_i["poc"]
        vah_a[i] = st_i["vah"]
        val_a[i] = st_i["val"]
        shape_a[i] = shape_map.get(str(st_i.get("shape", "Unknown")), np.nan)
        c_i = close_np[i]
        hvn_i = np.asarray(st_i.get("hvn", []), dtype=float)
        hvz_i = np.asarray(st_i.get("hvz", []), dtype=float)
        if hvn_i.size and c_i > 0:
            hvn_dist_a[i] = float(np.min(np.abs(c_i - hvn_i))) / c_i * 100
        if hvz_i.size and c_i > 0:
            hvz_dist_a[i] = float(np.min(np.abs(c_i - hvz_i))) / c_i * 100

    poc_s = pd.Series(poc_a, index=df.index)
    vah_s = pd.Series(vah_a, index=df.index)
    val_s = pd.Series(val_a, index=df.index)
    va_width_s = vah_s - val_s
    res["dist_poc_pct"] = (close - poc_s) / poc_s.replace(0, np.nan) * 100
    res["dist_vah_pct"] = (close - vah_s) / vah_s.replace(0, np.nan) * 100
    res["dist_val_pct"] = (close - val_s) / val_s.replace(0, np.nan) * 100
    va_lo = pd.concat([val_s, vah_s], axis=1).min(axis=1)
    va_hi = pd.concat([val_s, vah_s], axis=1).max(axis=1)
    res["in_value_area"] = (
        ((close >= va_lo) & (close <= va_hi)).astype(float).where(poc_s.notna())
    )
    res["va_width_atr"] = va_width_s / atr.replace(0, np.nan)
    res["nearest_hvn_dist_pct"] = pd.Series(hvn_dist_a, index=df.index)
    res["nearest_hvz_dist_pct"] = pd.Series(hvz_dist_a, index=df.index)
    res["profile_shape_enc"] = pd.Series(shape_a, index=df.index)
    res["va_position"] = (
        ((close - val_s) / va_width_s.where(va_width_s > 0))
        .where(va_width_s > 0, 0.5)
        .where(poc_s.notna())
    )

    delta = df["delta"] if "delta" in df.columns else pd.Series(0.0, index=df.index)
    cvd   = df["cvd"]   if "cvd"   in df.columns else pd.Series(0.0, index=df.index)
    d_mean20 = delta.rolling(20).mean()
    d_std20  = delta.rolling(20).std().replace(0, np.nan)
    res["delta_zscore"]   = (delta - d_mean20) / d_std20
    res["delta_ma_ratio"] = delta / d_mean20.replace(0, np.nan)
    for w in cfg.cvd_slope_windows:
        res[f"cvd_slope_{w}"] = cvd.diff().rolling(w).mean()

    lb = cfg.of_lookback
    for col, fname, use_any in [
        ("bull_div", "bull_div_flag", True), ("bear_div", "bear_div_flag", True),
        ("stk_bid", "stk_bid_5bar", False), ("stk_ask", "stk_ask_5bar", False),
        ("absorption", "absorption_5bar", False),
        ("delta_shift_up", "delta_shift_up_5bar", False),
        ("delta_shift_down", "delta_shift_down_5bar", False),
    ]:
        if col in df.columns:
            res[fname] = df[col].rolling(lb).max().astype(float) if use_any else df[col].rolling(lb).sum().astype(float)
        else:
            res[fname] = np.nan

    imb = df["imb_ratio"] if "imb_ratio" in df.columns else pd.Series(np.nan, index=df.index)
    res["imb_ratio"]     = imb
    res["imb_ratio_ma5"] = imb.rolling(5).mean()
    if "buy_vol" in df.columns and "sell_vol" in df.columns:
        bv_sum = df["buy_vol"].rolling(lb).sum()
        sv_sum = df["sell_vol"].rolling(lb).sum()
        res["buy_pressure_ratio"] = bv_sum / (bv_sum + sv_sum).replace(0, np.nan)
    else:
        res["buy_pressure_ratio"] = np.nan

    ma20 = df["ma20"] if "ma20" in df.columns else close.rolling(20).mean()
    ma50 = df["ma50"] if "ma50" in df.columns else close.rolling(50).mean()
    vwap = df["vwap"] if "vwap" in df.columns else pd.Series(np.nan, index=df.index)
    vwap_sd = df["vwap_sd"] if "vwap_sd" in df.columns else pd.Series(0.0, index=df.index)
    res["ma_ratio_20_50"] = (ma20 / ma50.replace(0, np.nan) - 1) * 100
    res["vwap_dist_pct"]  = (close / vwap.replace(0, np.nan) - 1) * 100
    res["vwap_sd_band"]   = (close - vwap) / vwap_sd.replace(0, np.nan)
    res["atr_pct"] = atr / close.replace(0, np.nan) * 100

    dc = close.diff()
    gains  = dc.clip(lower=0).rolling(cfg.rsi_period).mean()
    losses = (-dc.clip(upper=0)).rolling(cfg.rsi_period).mean()
    res["rsi_14"] = 100.0 - 100.0 / (1.0 + gains / losses.replace(0, np.nan))

    bb_mean  = close.rolling(cfg.bb_period).mean()
    bb_std   = close.rolling(cfg.bb_period).std()
    bb_lower = bb_mean - cfg.bb_std * bb_std
    bb_upper = bb_mean + cfg.bb_std * bb_std
    res["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
    res["vol_regime_pct"] = (volume.rolling(50).rank(pct=True) * 100) if len(df) >= 50 else np.nan

    dm_plus  = high.diff().clip(lower=0)
    dm_minus = (-low.diff()).clip(lower=0)
    res["trend_strength"] = (dm_plus.rolling(14).mean() - dm_minus.rolling(14).mean()).abs() / atr.replace(0, np.nan)

    hl_range = high - low
    res["effective_spread_proxy"] = hl_range / (2 * close.replace(0, np.nan)) * 100
    if "buy_vol" in df.columns and "sell_vol" in df.columns:
        bv = df["buy_vol"]; sv = df["sell_vol"]
        res["depth_imbalance"] = bv / (bv + sv).replace(0, np.nan) - 0.5
    else:
        res["depth_imbalance"] = np.nan
    res["order_flow_toxicity"] = delta.abs() / volume.replace(0, np.nan)
    res["amihud_illiquidity"]  = log_rets.abs() / volume.replace(0, np.nan) * 1e6
    res["kyle_lambda_proxy"]   = log_rets / delta.replace(0, np.nan) * 1e4
    upper_wick = high - pd.concat([close, opn], axis=1).max(axis=1)
    lower_wick = pd.concat([close, opn], axis=1).min(axis=1) - low
    res["cancel_rate_proxy"] = (upper_wick + lower_wick) / hl_range.replace(0, np.nan)
    res["add_rate_proxy"] = volume / volume.rolling(6).mean().shift(1).replace(0, np.nan)
    res["partial_exec_proxy"] = (close - opn).abs() / hl_range.replace(0, np.nan)

    # Real LOB, gates, multi-tf, latent — NaN during training
    for group in ("lob_real", "vpofa_gates", "multi_tf", "latent"):
        for fname in FEATURE_GROUPS.get(group, []):
            res[fname] = np.nan

    # v4.3: Kronos forecast features come from a precomputed, causal matrix
    # (kronos_engine.build_kronos_feature_matrix). Without it they stay NaN.
    if kronos_df is not None and len(kronos_df) > 0:
        k_aligned = kronos_df.reindex(df.index)
        for fname in KRONOS_FEATURES:
            res[fname] = (
                pd.to_numeric(k_aligned[fname], errors="coerce")
                if fname in k_aligned.columns else np.nan
            )
    else:
        for fname in KRONOS_FEATURES:
            res[fname] = np.nan

    # FIX 3.2: Replace O(n) scalar iloc loop with vectorised comparisons.
    # FIX 1.2: Use exact equality for regime labels. The original loop used
    #   state_series.iloc[i] = "TRENDING_UP" inside a Python for-loop,
    #   which is slow, AND line 1307 used str.contains("TRENDING") which
    #   matched TRENDING_DOWN as well as TRENDING_UP.
    # v4.1: Regime flags use the per-bar VP levels (same rule as the Live tab).
    state_series = pd.Series("RANGING", index=df.index, dtype=str)
    state_series = state_series.where(close <= vah_s * 1.005, "TRENDING_UP")
    state_series = state_series.where(close >= val_s * 0.995, "TRENDING_DOWN")
    res["is_ranging"]       = (state_series == "RANGING").astype(float)
    res["is_trending_up"]   = (state_series == "TRENDING_UP").astype(float)
    res["is_trending_down"] = (state_series == "TRENDING_DOWN").astype(float)
    res["regime_persistence"] = (close > poc_s).astype(float).rolling(5).sum()
    vol_early = log_rets.rolling(20).std().shift(10)
    vol_late  = log_rets.rolling(10).std()
    res["vol_trend"] = (vol_late / vol_early.replace(0, np.nan) - 1).fillna(0)

    feat_df = pd.DataFrame(res, index=df.index).reindex(columns=ALL_FEATURES)
    if step > 1: feat_df = feat_df.iloc[::step]
    feat_df = feat_df.iloc[55 // step:]

    return feat_df


# ─────────────────────────────────────────────────────────────────────────────
# LABEL GENERATION  — v4.0: with slippage + smoothed ATR
# ─────────────────────────────────────────────────────────────────────────────

def generate_vp_signals(price: float, vp: dict, atr: float) -> list[dict]:
    """The single VP-level signal rule (v4.1).

    Used by the Live tab, generate_labels and run_backtest, so labels,
    backtest trades and live signals share one direction, stop and target.
    """
    signals: list[dict] = []
    if not vp or atr is None or not np.isfinite(atr) or atr <= 0:
        return signals
    price = float(price)
    poc = float(vp.get("poc", price))
    vah = float(vp.get("vah", price))
    val = float(vp.get("val", price))
    tol = 1.0 * atr
    candidates = []

    if val > 0 and abs(price - val) <= tol:
        candidates.append(("VAL", val, "LONG"))
    if vah > 0 and abs(price - vah) <= tol:
        candidates.append(("VAH", vah, "SHORT"))
    if poc > 0 and abs(price - poc) <= tol:
        candidates.append(("POC", poc, "LONG" if price > poc else "SHORT"))
    for h in list(vp.get("hvn", []))[:3]:
        hvn_p = float(h)
        if hvn_p <= 0 or abs(price - hvn_p) > tol:
            continue
        candidates.append(("HVN", hvn_p, "LONG" if price > hvn_p else "SHORT"))

    for level_name, level_price, direction in candidates:
        if direction == "LONG":
            stop = level_price - 1.0 * atr
            if stop >= price - 0.5 * atr:
                stop = price - 1.5 * atr
            tp_options = []
            if poc > price + 0.3 * atr:
                tp_options.append(("POC", poc))
            if vah > price + 0.3 * atr:
                tp_options.append(("VAH", vah))
            tp_options.append(("ATR+2.5σ", price + 2.5 * atr))
            tp1_name, tp1_price = min(tp_options, key=lambda x: x[1])
        else:
            stop = level_price + 1.0 * atr
            if stop <= price + 0.5 * atr:
                stop = price + 1.5 * atr
            tp_options = []
            if poc < price - 0.3 * atr:
                tp_options.append(("POC", poc))
            if val < price - 0.3 * atr:
                tp_options.append(("VAL", val))
            tp_options.append(("ATR-2.5σ", price - 2.5 * atr))
            tp1_name, tp1_price = max(tp_options, key=lambda x: x[1])

        risk   = abs(price - stop)
        reward = abs(tp1_price - price)
        if risk < 1e-9 or reward < 1e-9:
            continue
        rr = round(reward / risk, 2)
        if risk / atr < 0.5 or rr < 1.5 or rr > 8.0 or reward / atr < 1.0:
            continue

        signals.append({
            "strat": "B", "dir": direction, "entry": price,
            "stop":  round(stop, 6), "tp1": round(tp1_price, 6), "rr": rr,
            "level": f"{level_name} {level_price:.6g}",
            "level_name": level_name, "zone_price": level_price,
            "tier": "B", "size_mult": 0.7, "gate_status": None,
        })
    return signals


def generate_labels(
    df: pd.DataFrame,
    cfg: MLConfig = ML_CFG,
    atr_col: str  = "atr",
) -> pd.DataFrame:
    """
    v4.1: Labels follow the live VP-level signal rule.

    For each bar i:
      - The volume profile uses bars [i-vp_window_bars+1 .. i] only.
      - generate_vp_signals() finds the signals the Live tab would show.
      - If a signal exists, the label uses the signal with the best R:R:
        its direction, stop and target, exactly as shown on the Live tab.
      - If no signal exists, direction is LONG when close > POC and SHORT
        otherwise (the POC/HVN rule), with the sl_atr_mult / tp_atr_mult
        distances (the 2.5-ATR fallback target used by the live rule).
      - y_tp_hit = 1 when the target is hit before the stop inside
        label_horizon bars. Slippage is adverse on both checks.
    """
    n       = len(df)
    horizon = int(cfg.label_horizon)
    closes  = df["close"].to_numpy(dtype=float)
    highs   = df["high"].to_numpy(dtype=float)
    lows    = df["low"].to_numpy(dtype=float)
    vols    = df["volume"].to_numpy(dtype=float)

    # v4.0: Use smoothed ATR if configured
    if cfg.use_smoothed_atr and "atr_smoothed" in df.columns:
        atrs = df["atr_smoothed"].to_numpy(dtype=float)
    elif atr_col in df.columns:
        atrs = df[atr_col].to_numpy(dtype=float)
    else:
        atrs = np.full(n, np.nan)

    y_tp_hit    = np.full(n, np.nan)
    y_soft      = np.full(n, np.nan)
    y_three     = np.full(n, np.nan)
    y_direction = np.full(n, np.nan)
    y_return    = np.full(n, np.nan)
    y_valid     = np.zeros(n, dtype=bool)

    # v4.3: shared cost settings (same numbers as backtest, Kronos evaluation, gate)
    _costs = cost_settings(cfg)
    tc = _costs["round_trip_cost"]
    slip_per_side = _costs["slippage_per_side"]
    window = int(getattr(cfg, "vp_window_bars", 200) or 200)

    for i in range(n - horizon):
        entry = closes[i]
        atr_i = atrs[i]
        if np.isnan(atr_i) or atr_i <= 0:
            continue

        vp_i = _vp_arrays_at(highs, lows, vols, i, bins=80, max_bars=window)
        if not vp_i:
            continue

        # v4.1: Direction, stop and target come from the live signal rule.
        sigs = generate_vp_signals(entry, vp_i, atr_i)
        if sigs:
            best = max(sigs, key=lambda s: float(s.get("rr", 0.0)))
            direction = best["dir"]
            sl_level  = float(best["stop"])
            tp_level  = float(best["tp1"])
            sl_dist   = abs(entry - sl_level)
            tp_dist   = abs(tp_level - entry)
        else:
            direction = "LONG" if entry > float(vp_i["poc"]) else "SHORT"
            sl_dist = cfg.sl_atr_mult * atr_i
            tp_dist = cfg.tp_atr_mult * atr_i
            if direction == "LONG":
                sl_level = entry - sl_dist
                tp_level = entry + tp_dist
            else:
                sl_level = entry + sl_dist
                tp_level = entry - tp_dist
        if sl_dist <= 0 or tp_dist <= 0:
            continue

        # Adverse slippage: stop closer to entry, target farther away.
        # v4.3: slippage is a fraction of price (backtest_slippage_bps).
        slippage_atr = entry * slip_per_side
        if direction == "LONG":
            sl_check = sl_level + slippage_atr
            tp_check = tp_level + slippage_atr
        else:
            sl_check = sl_level - slippage_atr
            tp_check = tp_level - slippage_atr

        tp_hit  = 0
        outcome = "neutral"
        max_fav = 0.0; max_adv = 0.0

        for j in range(i + 1, min(i + 1 + horizon, n)):
            h, l = highs[j], lows[j]
            if direction == "LONG":
                max_fav = max(max_fav, h - entry)
                max_adv = max(max_adv, entry - l)
                if l <= sl_check:  outcome = "sl"; break   # stop checked first (conservative)
                if h >= tp_check:  tp_hit = 1; outcome = "tp"; break
            else:
                max_fav = max(max_fav, entry - l)
                max_adv = max(max_adv, h - entry)
                if h >= sl_check:  outcome = "sl"; break
                if l <= tp_check:  tp_hit = 1; outcome = "tp"; break

        fwd_ret = np.log(closes[i + horizon] / entry) - tc
        y_return[i]  = fwd_ret
        y_tp_hit[i]  = tp_hit
        if tp_dist > 0 and sl_dist > 0:
            fav_ratio = max_fav / tp_dist
            adv_ratio = max_adv / sl_dist
            y_soft[i] = float(np.clip(fav_ratio - 0.5 * adv_ratio, 0.0, 1.0))
        else:
            y_soft[i] = 0.5

        neutral_zone = cfg.neutral_threshold * atr_i
        if outcome == "tp":
            y_three[i] = 2.0
        elif outcome == "sl":
            y_three[i] = 0.0
        else:
            abs_fwd = abs(fwd_ret * entry)
            y_three[i] = 1.0 if abs_fwd < neutral_zone else (2.0 if fwd_ret > 0 else 0.0)

        y_direction[i] = 1.0 if fwd_ret > cfg.direction_threshold else (-1.0 if fwd_ret < -cfg.direction_threshold else 0.0)
        y_valid[i] = True

    return pd.DataFrame({
        "y_tp_hit": y_tp_hit, "y_soft": y_soft, "y_three": y_three,
        "y_direction": y_direction, "y_return": y_return, "y_valid": y_valid,
    }, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# WALK-FORWARD SPLITS + FOLD RESULT
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold_idx:        int
    train_start:     int; train_end: int
    test_start:      int; test_end:  int
    n_train:         int; n_test:    int
    accuracy:        float; precision: float; recall: float; f1: float
    log_loss:        float; ic_spearman: float
    best_iteration:  int = 0
    feature_importances: dict[str, float] = field(default_factory=dict)
    regime:          str = ""   # v4.0: regime label for this fold


def effective_embargo(cfg: MLConfig) -> int:
    """Gap before each test fold: never shorter than the label horizon (v4.3.2).

    A label looks ``label_horizon`` bars ahead, so a shorter gap would let
    training labels use prices from the test fold.
    """
    return max(int(cfg.embargo_bars), int(cfg.label_horizon))


def purged_walk_forward_splits(
    n: int, n_folds: int, embargo_bars: int,
    min_train: int, min_test: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding walk-forward splits with a full embargo gap before each test block.

    v4.1: The old formula placed the first test block right after min_train plus
    embargo, then made later blocks overlap the embargo budget, and it divided the
    remaining bars by n_folds without reserving embargo bars. Now every test block
    is separated from its training window (and from the previous test block) by
    exactly `embargo_bars`.
    """
    if n_folds < 1:
        return []
    usable = n - min_train
    gaps = n_folds * embargo_bars
    if usable < min_test or usable - gaps < min_test * n_folds:
        return []
    fold_size = (usable - gaps) // n_folds
    if fold_size < min_test:
        return []
    splits = []
    for k in range(n_folds):
        test_start = min_train + k * (fold_size + embargo_bars) + embargo_bars
        test_end   = min(test_start + fold_size, n)
        train_end  = test_start - embargo_bars
        if test_end > n:
            break
        train_idx = np.arange(0, train_end)
        test_idx  = np.arange(test_start, test_end)
        if len(train_idx) < min_train or len(test_idx) < min_test:
            continue
        splits.append((train_idx, test_idx))
    return splits


# ─────────────────────────────────────────────────────────────────────────────
# TRAINED MODEL WRAPPER  — v4.0: ensemble + regime models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainedModel:
    model:            Any
    feature_names:    list[str]
    fold_results:     list[FoldResult]
    train_date:       str
    symbol:           str
    timeframe:        str
    cfg_hash:         str
    label_type:       str
    avg_accuracy:     float = 0.0
    avg_ic:           float = 0.0
    n_training_bars:  int   = 0
    is_valid:         bool  = False
    pruned_features:  list[str] = field(default_factory=list)
    model_version:    str   = MODEL_VERSION
    version_info:     dict  = field(default_factory=dict)
    meta_model:       Any   = None
    # v4.0: Ensemble models
    ensemble_models:  dict  = field(default_factory=dict)   # {name: model_object}
    ensemble_weights: dict  = field(default_factory=dict)   # {name: weight}
    # v4.0: Regime sub-models
    regime_models:    dict  = field(default_factory=dict)   # {regime: model_object}
    # v4.0: Autoencoder
    autoencoder:      Any   = None
    # v4.0: Online learning state
    last_refit_bars:  int   = 0
    refit_count:      int   = 0
    # v4.1: Walk-forward out-of-fold scores (aligned to training rows)
    oof_scores:       Any   = None
    # v4.1: Reason when training failed (empty when valid)
    error:            str   = ""

    def predict_proba(self, features: "dict | pd.Series") -> float:
        if not self.is_valid or self.model is None:
            return 0.5
        if isinstance(features, dict):
            features = pd.Series(features)

        # v4.0: Use autoencoder if available
        if self.autoencoder is not None and self.autoencoder.is_trained:
            feat_df = pd.DataFrame([features])
            latent_df = self.autoencoder.encode(feat_df)
            X = latent_df.values.reshape(1, -1)
        else:
            X = features.reindex(self.feature_names).values.reshape(1, -1)

        # v4.0: Ensemble prediction
        if self.ensemble_models:
            return self._ensemble_predict(X)

        try:
            if self.label_type == "return":
                raw = float(self.model.predict(X)[0])
                return float(np.clip(0.5 + raw * 10.0, 0.0, 1.0))
            else:
                return float(np.clip(self.model.predict(X)[0], 0.0, 1.0))
        except Exception as exc:
            log.warning("predict_proba failed: %s", exc)
            return 0.5

    def _ensemble_predict(self, X: np.ndarray) -> float:
        """v4.0: Weighted average prediction from ensemble models."""
        predictions = {}
        # Primary model
        try:
            predictions["lightgbm"] = float(self.model.predict(X)[0])
        except Exception as exc:
            log.debug("LightGBM ensemble predict failed: %s", exc)

        for name, mdl in self.ensemble_models.items():
            try:
                predictions[name] = float(mdl.predict(X)[0])
            except Exception as exc:
                # FIX 4.2: Log at debug; a silent pass here hides broken ensemble members.
                log.debug("Ensemble model '%s' predict failed: %s", name, exc)

        if not predictions:
            return 0.5

        weights = self.ensemble_weights or {k: 1.0 / len(predictions) for k in predictions}
        total_w = sum(weights.get(k, 0) for k in predictions) or 1.0
        weighted_pred = sum(predictions[k] * weights.get(k, 0) for k in predictions) / total_w
        return float(np.clip(weighted_pred, 0.0, 1.0))

    def predict_regime(self, features: "dict | pd.Series", regime: str) -> float:
        """v4.0: Predict using regime-specific sub-model if available."""
        if regime in self.regime_models:
            if isinstance(features, dict):
                features = pd.Series(features)
            X = features.reindex(self.feature_names).values.reshape(1, -1)
            try:
                return float(np.clip(self.regime_models[regime].predict(X)[0], 0.0, 1.0))
            except Exception as exc:
                log.warning("Regime model '%s' predict failed: %s", regime, exc)
        return self.predict_proba(features)

    def predict_meta(self, features: "dict | pd.Series") -> float:
        """v4.1: Meta-label probability that the primary verdict is correct.

        The meta model was trained on [features..., primary_probability].
        Falls back to the primary probability when no meta model exists.
        """
        primary = self.predict_proba(features)
        if self.meta_model is None:
            return primary
        try:
            if isinstance(features, dict):
                features = pd.Series(features)
            X = features.reindex(self.feature_names).values.reshape(1, -1)
            Xm = np.column_stack([X, np.array([[primary]], dtype=float)])
            return float(np.clip(self.meta_model.predict(Xm)[0], 0.0, 1.0))
        except Exception as exc:
            log.warning("Meta model predict failed: %s", exc)
            return primary

    def incremental_refit(self, X_new: pd.DataFrame, y_new: np.ndarray,
                          cfg: MLConfig = ML_CFG) -> None:
        """
        v4.0: Incremental refit using LightGBM's ability to continue training.
        Updates the existing model instead of full retraining.
        """
        lgb_mod, ok = _try_import("lightgbm")
        if not ok or self.model is None: return

        try:
            y_b = (y_new > 0).astype(int) if self.label_type != "return" else y_new
            ds = lgb_mod.Dataset(X_new.reindex(columns=self.feature_names), label=y_b, free_raw_data=False)
            self.model = lgb_mod.train(
                {"objective": "regression" if self.label_type == "return" else "binary",
                 "verbose": -1, "seed": 42},
                ds,
                num_boost_round=50,  # incremental rounds
                init_model=self.model,
            )
            self.refit_count += 1
            self.last_refit_bars = len(X_new)
            log.info("Incremental refit #%d complete (%d new bars)", self.refit_count, len(X_new))
        except Exception as exc:
            log.warning("Incremental refit failed: %s", exc)

    def save(self, model_dir: str) -> Path:
        path = Path(model_dir); path.mkdir(exist_ok=True)
        fname = path / f"model_{self.symbol.replace('/', '_')}_{self.timeframe}.joblib"
        self.version_info = _get_version_info()
        self.model_version = MODEL_VERSION
        joblib_mod, joblib_ok = _try_import("joblib")
        if joblib_ok:
            joblib_mod.dump(self, fname, compress=3)
        else:
            import pickle
            pkl = path / f"model_{self.symbol.replace('/', '_')}_{self.timeframe}.pkl"
            with open(pkl, "wb") as fh: pickle.dump(self, fh)
            fname = pkl
        # v4.3.1 (M2): SHA-256 sidecar. Load refuses a changed or unknown file.
        file_hash = hashlib.sha256(fname.read_bytes()).hexdigest()
        try:
            Path(str(fname) + ".sha256").write_text(f"{file_hash}  {fname.name}\n")
        except OSError as exc:
            log.warning("Could not write model checksum file: %s", exc)
        # JSON metadata
        meta = path / f"model_{self.symbol.replace('/', '_')}_{self.timeframe}_meta.json"
        try:
            with open(meta, "w") as fh:
                json.dump({
                    "model_version": MODEL_VERSION, "train_date": self.train_date,
                    "symbol": self.symbol, "timeframe": self.timeframe,
                    "avg_accuracy": self.avg_accuracy, "avg_ic": self.avg_ic,
                    "n_features": len(self.feature_names), "refit_count": self.refit_count,
                    "ensemble": list(self.ensemble_models.keys()),
                    "regime_models": list(self.regime_models.keys()),
                    "kronos_features": any(f in self.feature_names for f in KRONOS_FEATURES),
                    "sha256": file_hash,
                }, fh, indent=2)
        except OSError as exc:
            # FIX 4.2: Log specifically — permissions or disk-full errors matter.
            log.warning("Could not write model metadata JSON: %s", exc)
        return fname

    @staticmethod
    def load(path: str, trusted_dir: Optional[str] = None) -> "TrainedModel":
        """Load a saved model. Check the SHA-256 file and the trusted path.

        Only files under ``vpofa_models/`` (or ``trusted_dir``) are loaded.
        A missing checksum file or a changed file raises ValueError.
        """
        joblib_mod, joblib_ok = _try_import("joblib")
        trusted = (Path(trusted_dir) if trusted_dir else (Path(__file__).resolve().parent / ML_CFG.model_dir)).resolve()
        p0 = Path(path)
        if p0.exists():
            candidates = [p0]
        elif p0.suffix:
            candidates = [p0]
        else:
            candidates = [p0.with_suffix(".joblib"), p0.with_suffix(".pkl")]
        for p in candidates:
            if not p.exists():
                continue
            rp = p.resolve()
            try:
                rp.relative_to(trusted)
            except ValueError:
                raise ValueError(f"Refusing to load a model from outside {trusted}: {p}")
            sidecar = Path(str(p) + ".sha256")
            if not sidecar.exists():
                raise ValueError(f"Model checksum file is missing: {sidecar}")
            try:
                expected = sidecar.read_text().split()[0].lower()
            except (OSError, IndexError):
                raise ValueError(f"Model checksum file is unreadable: {sidecar}")
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Model checksum mismatch for {p.name}: the file changed.")
            try:
                if p.suffix == ".joblib" and joblib_ok:
                    model = joblib_mod.load(str(p))
                else:
                    import pickle
                    with open(p, "rb") as fh: model = pickle.load(fh)
            except Exception as exc:
                log.warning("Load failed: %s", exc); continue
            if hasattr(model, "model_version") and model.model_version != MODEL_VERSION:
                log.warning("Model version mismatch: %s vs %s", model.model_version, MODEL_VERSION)
            return model
        raise FileNotFoundError(f"No model found at {path}")


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def _compute_metrics(y_true, y_pred_proba, y_return, label_type="tp_hit") -> dict:
    skl, ok = _try_import("sklearn.metrics")
    if not ok: return {k: np.nan for k in ("accuracy","precision","recall","f1","log_loss","ic")}
    if label_type == "return":
        valid = ~np.isnan(y_return)
        if valid.sum() < 10: return {k: np.nan for k in ("accuracy","precision","recall","f1","log_loss","ic")}
        ic, _ = spearmanr(y_pred_proba[valid], y_return[valid])
        return {"accuracy":np.nan,"precision":np.nan,"recall":np.nan,"f1":np.nan,"log_loss":np.nan,"ic":0.0 if np.isnan(ic) else float(ic)}
    y_pred = (y_pred_proba > 0.5).astype(int)
    if len(np.unique(y_true)) < 2: return {k: np.nan for k in ("accuracy","precision","recall","f1","log_loss","ic")}
    acc=skl.accuracy_score(y_true,y_pred); prec=skl.precision_score(y_true,y_pred,zero_division=0)
    rec=skl.recall_score(y_true,y_pred,zero_division=0); f1=skl.f1_score(y_true,y_pred,zero_division=0)
    ll=skl.log_loss(y_true,np.clip(y_pred_proba,1e-7,1-1e-7),labels=[0,1])
    valid=~np.isnan(y_return); ic=(float(spearmanr(y_pred_proba[valid],y_return[valid])[0]) if valid.sum()>10 else 0.0)
    return {"accuracy":float(acc),"precision":float(prec),"recall":float(rec),"f1":float(f1),"log_loss":float(ll),"ic":0.0 if np.isnan(ic) else ic}


# ─────────────────────────────────────────────────────────────────────────────
# OPTUNA HPO (multi-fold)
# ─────────────────────────────────────────────────────────────────────────────

def _optuna_search(X_train, y_train, X_val, y_val, n_trials=30) -> dict:
    optuna, ok1 = _try_import("optuna"); lgb_mod, ok2 = _try_import("lightgbm")
    if not ok1 or not ok2: return {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def objective(trial):
        params = {
            "objective":"binary","verbose":-1,"seed":42,
            "num_leaves":trial.suggest_int("num_leaves",16,128),
            "max_depth":trial.suggest_int("max_depth",3,10),
            "learning_rate":trial.suggest_float("learning_rate",0.01,0.2,log=True),
            "min_child_samples":trial.suggest_int("min_child_samples",10,100),
            "subsample":trial.suggest_float("subsample",0.5,1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree",0.5,1.0),
            "reg_alpha":trial.suggest_float("reg_alpha",1e-3,10.0,log=True),
            "reg_lambda":trial.suggest_float("reg_lambda",1e-3,10.0,log=True),
            "n_estimators":trial.suggest_int("n_estimators",100,600,step=50),
        }
        ds_tr=lgb_mod.Dataset(X_train,label=y_train,free_raw_data=False)
        ds_va=lgb_mod.Dataset(X_val,label=y_val,reference=ds_tr)
        cb=[lgb_mod.early_stopping(30,verbose=False),lgb_mod.log_evaluation(period=-1)]
        mdl=lgb_mod.train({**params,"metric":"auc"},ds_tr,valid_sets=[ds_va],callbacks=cb)
        preds=mdl.predict(X_val.values); ic,_=spearmanr(preds,y_val)
        return float(ic) if not np.isnan(ic) else 0.0
    study=optuna.create_study(direction="maximize")
    study.optimize(objective,n_trials=n_trials,show_progress_bar=False)
    return study.best_params

def inner_validation_split(n_train: int, cfg: MLConfig, val_frac: float = 0.15):
    """Inner validation slice cut from the END of one training fold.

    Returns (inner_train_positions, inner_valid_positions) or None.
    The slice is purged by ``label_horizon + embargo_bars`` before the
    validation rows, so early stopping and Optuna never see the test fold.
    """
    if n_train < 100:
        return None
    n_val = max(20, int(round(n_train * val_frac)))
    gap = int(cfg.label_horizon) + int(cfg.embargo_bars)
    train_end = n_train - n_val - gap
    if train_end < 50:
        return None
    return np.arange(0, train_end), np.arange(n_train - n_val, n_train)


def _optuna_search_multifold(X_c, y_c, y_ret_c, splits, cfg) -> dict:
    n_hpo=min(cfg.optuna_folds,len(splits))
    if n_hpo<1: return {}
    all_params=[]
    for fi in range(n_hpo):
        tr_idx,te_idx=splits[fi]
        inner = inner_validation_split(len(tr_idx), cfg)
        if inner is None:
            continue
        itr, iva = inner
        log.info("Optuna HPO fold %d/%d…",fi+1,n_hpo)
        X_tr_fold = X_c.iloc[tr_idx]
        y_tr_fold = (y_c[tr_idx] > 0).astype(int)
        # v4.3.1: score trials on the inner validation slice, never the test fold.
        bp=_optuna_search(X_tr_fold.iloc[itr], y_tr_fold[itr],
                          X_tr_fold.iloc[iva], y_tr_fold[iva], cfg.optuna_trials)
        if bp: all_params.append(bp)
    if not all_params: return {}
    merged={k:float(np.mean([p.get(k,0) for p in all_params if k in p])) for k in all_params[0].keys()}
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# SHAP PRUNING
# ─────────────────────────────────────────────────────────────────────────────

def shap_prune_features(trained_model, X_sample, threshold=0.001, max_samples=200) -> list[str]:
    # Guard: None or empty
    if X_sample is None or (isinstance(X_sample, pd.DataFrame) and X_sample.empty):
        return trained_model.feature_names
    shap_mod, ok = _try_import("shap")
    if not ok or not trained_model.is_valid: return trained_model.feature_names
    X = X_sample.tail(max_samples).reindex(columns=trained_model.feature_names)
    try:
        explainer = shap_mod.TreeExplainer(trained_model.model)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list): shap_vals = shap_vals[1]
        mean_shap = np.abs(shap_vals).mean(axis=0)
        keep = [fn for fn, sv in zip(trained_model.feature_names, mean_shap) if sv >= threshold]
        log.info("SHAP pruning: keeping %d / %d", len(keep), len(trained_model.feature_names))
        return keep if keep else trained_model.feature_names
    except Exception as exc:
        log.warning("SHAP pruning failed: %s", exc)
        return trained_model.feature_names


# ─────────────────────────────────────────────────────────────────────────────
# META-LABELING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _prepare_meta_labels(primary_predictions, y_actual, threshold=0.5):
    primary_class = (primary_predictions > threshold).astype(int)
    actual_class  = (y_actual > 0).astype(int)
    meta_labels   = (primary_class == actual_class).astype(float)
    meta_labels[primary_predictions < threshold] = np.nan
    return meta_labels


# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE TRAINING  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

def _train_catboost(X_train, y_train, X_val, y_val, cfg, seed: int = 42) -> Any:
    """v4.0: Train a CatBoost model. FIX 4.4: accept per-caller seed for ensemble diversity."""
    cb_mod, ok = _try_import("catboost")
    if not ok: return None
    try:
        model = cb_mod.CatBoostClassifier(
            iterations=cfg.n_estimators, learning_rate=cfg.learning_rate,
            depth=cfg.max_depth, verbose=0, random_seed=seed,   # FIX 4.4: was hard-coded 42
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=0)
        return model
    except Exception as exc:
        log.warning("CatBoost training failed: %s", exc)
        return None


def _train_xgboost(X_train, y_train, X_val, y_val, cfg, seed: int = 42) -> Any:
    """v4.0: Train an XGBoost model. FIX 4.4: accept per-caller seed for ensemble diversity."""
    xgb_mod, ok = _try_import("xgboost")
    if not ok: return None
    try:
        model = xgb_mod.XGBClassifier(
            n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
            max_depth=cfg.max_depth, verbosity=0, random_state=seed,   # FIX 4.4: was hard-coded 42
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return model
    except Exception as exc:
        log.warning("XGBoost training failed: %s", exc)
        return None


def _compute_ensemble_weights(fold_results: dict[str, list[float]], method: str = "ic") -> dict[str, float]:
    """v4.0: Compute ensemble weights based on IC or accuracy."""
    if not fold_results: return {}
    if method == "equal":
        n = len(fold_results)
        return {k: 1.0/n for k in fold_results}
    scores = {}
    for name, vals in fold_results.items():
        clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
        scores[name] = float(np.mean(clean)) if clean else 0.0
    pos = {k: max(0.0, v) for k, v in scores.items()}
    total = sum(pos.values())
    if total <= 0:
        # v4.1: All models had non-positive IC -> fall back to equal weights.
        # The old code returned all-zero weights, which made every score 0.0.
        return {k: 1.0 / len(pos) for k in pos}
    return {k: v / total for k, v in pos.items()}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING  — v4.0: ensemble + regime models + autoencoder
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    X, y_labels, symbol, timeframe, cfg=ML_CFG, feature_subset=None,
    close_prices=None,
) -> TrainedModel:
    def _empty(reason, n=0):
        log.warning("train_model: %s", reason)
        return TrainedModel(model=None,feature_names=list(X.columns),fold_results=[],
                           train_date=_now_str(),symbol=symbol,timeframe=timeframe,
                           cfg_hash=_cfg_hash(cfg),label_type=cfg.label_type,
                           n_training_bars=n,is_valid=False,error=reason)

    lgb_mod, lgb_ok = _try_import("lightgbm")
    if not lgb_ok: return _empty("LightGBM unavailable")
    skl_cw, skl_ok = _try_import("sklearn.utils.class_weight")
    if not skl_ok: return _empty("scikit-learn unavailable")
    compute_sample_weight = skl_cw.compute_sample_weight

    common = X.index.intersection(y_labels.index)
    X_a = X.loc[common]; y_a = y_labels.loc[common]
    valid = y_a["y_valid"].values.astype(bool); X_v = X_a[valid]
    is_regression = cfg.label_type == "return"
    label_col_map = {"tp_hit":"y_tp_hit","soft":"y_soft","three_class":"y_three","return":"y_return"}
    y_col = label_col_map.get(cfg.label_type, "y_tp_hit")
    y_v = y_a.loc[valid, y_col].values.astype(float)
    y_ret_v = y_a.loc[valid, "y_return"].values
    mask = ~np.isnan(y_v); X_c = X_v[mask]; y_c = y_v[mask]; y_ret_c = y_ret_v[mask]
    use_kronos_features = bool(cfg.use_kronos and getattr(cfg, "kronos_use_features", True))
    if cfg.use_kronos and not use_kronos_features:
        # v4.3.1: gate-only arm (B). Kronos columns are not model inputs.
        drop_cols = [c for c in KRONOS_FEATURES if c in X_c.columns]
        if drop_cols:
            X_c = X_c.drop(columns=drop_cols)
    if feature_subset:
        valid_cols = [f for f in feature_subset if f in X_c.columns]
        X_c = X_c[valid_cols] if valid_cols else X_c
    if use_kronos_features:
        # v4.3.1 (H7): fail closed. No silent training without Kronos values.
        missing_k = [f for f in KRONOS_FEATURES if f not in X_c.columns]
        if missing_k:
            return _empty(f"Kronos feature matrix is missing columns: {missing_k}", len(X_c))
        if X_c[KRONOS_FEATURES].isna().all().all():
            return _empty("Kronos feature matrix is empty (all Kronos values are NaN)", len(X_c))
    if len(X_c) < cfg.min_train_bars: return _empty(f"Insufficient data: {len(X_c)} bars", len(X_c))

    embargo = effective_embargo(cfg)
    splits = purged_walk_forward_splits(len(X_c), cfg.n_folds, embargo, cfg.min_train_bars, cfg.min_test_bars)
    if not splits:
        # v4.1: Tell the user how much data is needed instead of a bare failure.
        need_candles = (55 + int(cfg.label_horizon) + int(cfg.min_train_bars)
                        + int(cfg.n_folds) * (int(cfg.min_test_bars) + embargo))
        return _empty(
            f"Not enough data for walk-forward splits: {len(X_c)} usable bars after warm-up "
            f"and label horizon. With {cfg.n_folds} folds and {cfg.min_test_bars} test bars "
            f"per fold you need about {need_candles} candles. Increase Candle History "
            f"or lower CV Folds / Label Horizon.", len(X_c))

    feature_names = list(X_c.columns)
    fold_results: list[FoldResult] = []
    objective = "regression" if is_regression else "binary"
    base_params = {
        "objective":objective,"verbose":-1,"seed":42,
        "num_leaves":cfg.num_leaves,"max_depth":cfg.max_depth,
        "learning_rate":cfg.learning_rate,"min_child_samples":cfg.min_child_samples,
        "subsample":cfg.subsample,"colsample_bytree":cfg.colsample_bytree,
        "reg_alpha":cfg.reg_alpha,"reg_lambda":cfg.reg_lambda,
    }

    # v4.0: Autoencoder
    autoencoder = None
    if cfg.use_autoencoder:
        ae_mod, ae_ok = _try_import("torch")
        if ae_ok:
            log.info("Training autoencoder (latent_dim=%d, epochs=%d)…", cfg.ae_latent_dim, cfg.ae_epochs)
            autoencoder = FeatureAutoencoder(len(feature_names), cfg.ae_latent_dim)
            # v4.3.2 (C6): fit on the first training fold only, so no test
            # fold influences the encoding.
            autoencoder.train(X_c.iloc[splits[0][0]].tail(1000), epochs=cfg.ae_epochs)
            if autoencoder.is_trained:
                X_ae = autoencoder.encode(X_c)
                # Update feature names to latent
                if not X_ae.empty:
                    X_c = X_ae
                    feature_names = list(X_c.columns)
                    log.info("Autoencoder: %d → %d features", len(feature_names) + (len(ALL_FEATURES) - len(feature_names)), len(feature_names))
        else:
            log.warning("PyTorch not available — autoencoder disabled")

    # Optuna
    hpo_params = {}
    if cfg.use_optuna and len(splits) > 0:
        log.info("Multi-fold Optuna HPO (%d trials, %d folds)…", cfg.optuna_trials, cfg.optuna_folds)
        hpo_params = _optuna_search_multifold(X_c, y_c, y_ret_c, splits, cfg)
        base_params.update(hpo_params)

    # FIX 2.3: Track ensemble IC across ALL folds, not just fold 0.
    # Original code trained CatBoost/XGBoost on splits[0] only, then used
    # that single fold's IC to weight all future ensemble predictions.
    ensemble_ics: dict[str, list[float]] = {"lightgbm": []}
    # FIX 1.3 (meta-labeling): Collect out-of-fold (OOF) predictions during
    # the fold loop so that meta-labeling never trains on in-sample outputs.
    oof_preds = np.full(len(X_c), np.nan)
    # FIX 2.1 (regime sub-models): Track training indices, not test indices.
    regime_train_groups: dict[str, list[int]] = {}

    for k, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te = X_c.iloc[tr_idx], X_c.iloc[te_idx]
        y_tr, y_te = y_c[tr_idx], y_c[te_idx]
        y_ret_te = y_ret_c[te_idx]
        if is_regression:
            y_tr_b = y_tr; y_te_b = y_te
        else:
            y_tr_b = (y_tr > 0).astype(int); y_te_b = (y_te > 0).astype(int)
        metric_list = ["mae", "rmse"] if is_regression else ["binary_logloss", "auc"]
        params_k = {**base_params, "metric": metric_list, "seed": 42 + k}
        # v4.3.1 (H8): early stopping uses an inner validation slice cut from
        # the end of the training fold. The test fold never enters valid_sets.
        inner = inner_validation_split(len(tr_idx), cfg)
        best_iter = int(cfg.n_estimators)
        if inner is not None:
            itr, iva = inner
            X_fit, X_val = X_tr.iloc[itr], X_tr.iloc[iva]
            y_fit_b, y_val_b = y_tr_b[itr], y_tr_b[iva]
            sw_fit = None if is_regression else compute_sample_weight("balanced", y_fit_b)
            ds_fit = lgb_mod.Dataset(X_fit, label=y_fit_b, weight=sw_fit,
                                     feature_name=feature_names, free_raw_data=False)
            ds_val = lgb_mod.Dataset(X_val, label=y_val_b, reference=ds_fit)
            callbacks = [lgb_mod.early_stopping(cfg.early_stopping_rounds, verbose=False),
                         lgb_mod.log_evaluation(period=-1)]
            probe = lgb_mod.train(params_k, ds_fit, num_boost_round=int(cfg.n_estimators),
                                  valid_sets=[ds_val], callbacks=callbacks)
            bi = getattr(probe, "best_iteration", None)
            if bi is not None and int(bi) > 0:
                best_iter = int(bi)
        sw_full = None if is_regression else compute_sample_weight("balanced", y_tr_b)
        ds_tr = lgb_mod.Dataset(X_tr, label=y_tr_b, weight=sw_full,
                                feature_name=feature_names, free_raw_data=False)
        # Final fold model: trained on the full training fold with fixed rounds.
        mdl_k = lgb_mod.train(params_k, ds_tr, num_boost_round=max(1, best_iter))
        y_prob = mdl_k.predict(X_te.values)

        # FIX 1.3: Store OOF predictions keyed by absolute row index
        oof_preds[te_idx] = y_prob

        m = _compute_metrics(y_te_b, y_prob, y_ret_te, cfg.label_type)
        fi_raw = dict(zip(feature_names, mdl_k.feature_importance(importance_type="gain")))
        fi_tot = sum(fi_raw.values()) + 1e-9
        fi_n = {kk: vv / fi_tot for kk, vv in fi_raw.items()}

        # v4.1: Use the real close prices of the test fold. The old code looked
        # for a "close" column in the feature matrix (it does not exist), so
        # every fold regime was UNKNOWN.
        regime = "UNKNOWN"
        if close_prices is not None:
            try:
                px = pd.Series(close_prices).reindex(X_c.index[te_idx]).dropna()
                if len(px) >= 50:
                    regime = detect_regime(px.to_frame(name="close"))
            except Exception as exc:
                log.debug("Regime detection failed for fold %d: %s", k, exc)

        fold_results.append(FoldResult(
            fold_idx=k, train_start=int(tr_idx[0]), train_end=int(tr_idx[-1]),
            test_start=int(te_idx[0]), test_end=int(te_idx[-1]),
            n_train=len(tr_idx), n_test=len(te_idx),
            accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"], f1=m["f1"],
            log_loss=m["log_loss"], ic_spearman=m["ic"], best_iteration=best_iter,
            feature_importances=fi_n, regime=regime,
        ))
        ensemble_ics["lightgbm"].append(m["ic"])
        log.info("Fold %d: acc=%.3f f1=%.3f IC=%.4f regime=%s", k, m["accuracy"], m["f1"], m["ic"], regime)

        # FIX 2.3: Evaluate ensemble base-learners on every fold's test set
        # v4.3.2 (C6): early stopping uses the inner validation slice.
        if cfg.use_ensemble and inner is not None:
            y_te_b_ens = y_te_b
            for model_name in cfg.ensemble_models:
                if model_name == "lightgbm":
                    continue
                if model_name == "catboost":
                    # FIX 4.4: Use per-fold seed for ensemble diversity
                    mdl_ens = _train_catboost(X_fit, y_fit_b, X_val, y_val_b, cfg, seed=42 + k)
                elif model_name == "xgboost":
                    mdl_ens = _train_xgboost(X_fit, y_fit_b, X_val, y_val_b, cfg, seed=42 + k)
                else:
                    mdl_ens = None
                if mdl_ens is not None:
                    preds_ens = mdl_ens.predict(X_te.values)
                    if hasattr(preds_ens, "flatten"):
                        preds_ens = preds_ens.flatten()
                    ic_ens, _ = spearmanr(preds_ens.astype(float), y_te_b_ens)
                    ensemble_ics.setdefault(model_name, []).append(
                        0.0 if np.isnan(ic_ens) else float(ic_ens)
                    )

        # FIX 2.1: Map training indices to their regime for sub-model grouping.
        # Original used fr.test_start — test data — for sub-model training,
        # which is a clear train/test boundary violation.
        regime_train_groups.setdefault(regime, []).extend(tr_idx.tolist())

    # ── Final model on full dataset ──────────────────────────────────────────
    if is_regression:
        y_all = y_c; sw_all = None
    else:
        y_all = (y_c > 0).astype(int)
        sw_all = compute_sample_weight("balanced", y_all)
    ds_all = lgb_mod.Dataset(X_c, label=y_all, weight=sw_all, feature_name=feature_names, free_raw_data=False)
    best_iters = [fr.best_iteration for fr in fold_results if fr.best_iteration > 0]
    final_n = max(50, int(np.mean(best_iters))) if best_iters else cfg.n_estimators
    final = lgb_mod.train({**base_params, "n_estimators": final_n}, ds_all)

    avg_acc = float(np.nanmean([fr.accuracy for fr in fold_results]))
    avg_ic  = float(np.nanmean([fr.ic_spearman for fr in fold_results]))

    trained = TrainedModel(
        model=final, feature_names=feature_names, fold_results=fold_results,
        train_date=_now_str(), symbol=symbol, timeframe=timeframe,
        cfg_hash=_cfg_hash(cfg), label_type=cfg.label_type,
        avg_accuracy=avg_acc, avg_ic=avg_ic, n_training_bars=len(X_c), is_valid=True,
        pruned_features=feature_subset or [], autoencoder=autoencoder,
        oof_scores=pd.Series(oof_preds, index=X_c.index, name="oof_score"),
    )

    # ── v4.0: Ensemble — train final base-learners on full data ─────────────
    if cfg.use_ensemble:
        log.info("Training final ensemble base-learners on full dataset…")
        # FIX 2.3: Weights are now computed from multi-fold IC accumulated above
        for model_name in cfg.ensemble_models:
            if model_name == "lightgbm":
                continue
            # All bars except a purged validation slice for early stopping.
            fit_idx, val_idx = inner_validation_split(len(X_c), cfg)
            X_tr_full, X_te_full = X_c.iloc[fit_idx], X_c.iloc[val_idx]
            y_tr_full, y_te_full = y_all[fit_idx], y_all[val_idx]
            if model_name == "catboost":
                mdl = _train_catboost(X_tr_full, y_tr_full, X_te_full, y_te_full, cfg, seed=99)
            elif model_name == "xgboost":
                mdl = _train_xgboost(X_tr_full, y_tr_full, X_te_full, y_te_full, cfg, seed=99)
            else:
                mdl = None
            if mdl is not None:
                trained.ensemble_models[model_name] = mdl
                log.info("Ensemble model '%s' ready", model_name)
        trained.ensemble_weights = _compute_ensemble_weights(ensemble_ics, cfg.ensemble_weight_method)
        log.info("Ensemble weights (multi-fold IC): %s", trained.ensemble_weights)

    # ── v4.0: Regime sub-models ───────────────────────────────────────────────
    if cfg.use_regime_models:
        log.info("Training regime-specific sub-models…")
        # FIX 2.1: Use training-set indices (regime_train_groups), never test indices.
        for regime_name, train_indices in regime_train_groups.items():
            regime_idx = np.array(sorted(set(train_indices)))
            regime_idx = regime_idx[regime_idx < len(X_c)]
            if len(regime_idx) < 50:
                log.info("Regime '%s': only %d train bars — skipping", regime_name, len(regime_idx))
                continue
            try:
                X_regime = X_c.iloc[regime_idx]
                y_regime = (y_c[regime_idx] > 0).astype(int) if not is_regression else y_c[regime_idx]
                sw_r = compute_sample_weight("balanced", y_regime) if not is_regression else None
                ds_r = lgb_mod.Dataset(X_regime, label=y_regime, weight=sw_r,
                                       feature_name=feature_names, free_raw_data=False)
                regime_mdl = lgb_mod.train({**base_params, "n_estimators": min(final_n, 200)}, ds_r)
                trained.regime_models[regime_name] = regime_mdl
                log.info("Regime model '%s' trained on %d train bars", regime_name, len(regime_idx))
            except Exception as exc:
                log.warning("Regime model '%s' failed: %s", regime_name, exc)

    # ── Meta-labeling ────────────────────────────────────────────────────────
    if cfg.use_meta_labeling and not is_regression:
        # FIX 1.3: Use OOF predictions instead of in-sample `final.predict(X_c)`.
        # The final model has seen all of X_c during training; using its
        # predictions on the same data would create severe look-ahead leakage
        # because those predictions are far more accurate than any live signal.
        # OOF predictions are unbiased — each bar's prediction came from a model
        # that had never seen that bar during its training.
        oof_valid = ~np.isnan(oof_preds)
        if oof_valid.sum() < cfg.min_train_bars:
            log.warning("Meta-labeling: insufficient OOF predictions (%d < %d) — skipping",
                        oof_valid.sum(), cfg.min_train_bars)
        else:
            try:
                meta_y = _prepare_meta_labels(oof_preds, y_c, cfg.meta_label_threshold)
                meta_valid = ~np.isnan(meta_y) & oof_valid
                if meta_valid.sum() > cfg.min_train_bars:
                    X_meta = np.column_stack([X_c.values[meta_valid], oof_preds[meta_valid]])
                    y_meta_b = meta_y[meta_valid].astype(int)
                    sw_meta = compute_sample_weight("balanced", y_meta_b)
                    ds_meta = lgb_mod.Dataset(X_meta, label=y_meta_b, weight=sw_meta, free_raw_data=False)
                    trained.meta_model = lgb_mod.train(
                        {**base_params, "n_estimators": min(final_n, 300)}, ds_meta
                    )
                    log.info("Meta-label model trained on %d OOF samples", meta_valid.sum())
            except Exception as exc:
                log.warning("Meta-labeling failed: %s", exc)

    return trained


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY INTEGRATION
# ─────────────────────────────────────────────────────────────────────────────

def cost_settings(cfg: MLConfig = ML_CFG) -> dict[str, float]:
    """Single source of truth for trading costs (v4.3).

    Used by label generation, the backtest, Kronos evaluation and the
    decision gate. Defaults: 0.1% commission per side + 5 bps slippage
    per side, so the round-trip cost is 0.30%.
    """
    fee = float(cfg.backtest_commission)
    slip = float(cfg.backtest_slippage_bps) / 10000.0
    round_trip = 2.0 * fee + 2.0 * slip
    return {
        "commission_per_side": fee,
        "slippage_per_side": slip,
        "round_trip_cost": round_trip,
        "round_trip_cost_pct": round_trip * 100.0,
    }


def round_trip_cost_pct(cfg: MLConfig = ML_CFG) -> float:
    """Round-trip cost in % of price: fees on both legs + slippage both ways."""
    return float(cost_settings(cfg)["round_trip_cost_pct"])


def ml_score_to_size_mult(score, cfg=ML_CFG) -> float:
    # FIX 4.5: Clip score to [0, 1] before lookup. In regression mode, raw
    # model outputs can exceed 1.0 (before the 0.5+raw*10 scaling in
    # predict_proba), and a score > 1.0 would trivially satisfy all thresholds.
    score = float(np.clip(score, 0.0, 1.0))
    for threshold in sorted(cfg.score_to_size.keys(), reverse=True):
        if score >= threshold:
            return cfg.score_to_size[threshold]
    return 0.0


def apply_ml_filter(
    signals, df, vp, trained_model, cfg=ML_CFG,
    lob_feed=None, multi_tf_data=None, price_data=None,
    kronos_features=None,
) -> tuple[list[dict], Optional[PortfolioRisk]]:
    """v4.0: Returns (enriched_signals, portfolio_risk)."""
    if not signals: return signals, None

    for sig in signals:
        if trained_model is None or not trained_model.is_valid:
            sig["ml_score"]=0.5; sig["ml_size_mult"]=sig.get("size_mult",1.0)
            sig["ml_filtered"]=False; sig["ml_tier_upgrade"]=False
            sig["correlation_warning"]=None; sig["correlation_reduction"]=1.0
            continue

        feat_dict = engineer_features(df, vp, signal=sig, cfg=cfg,
                                      lob_feed=lob_feed, multi_tf_data=multi_tf_data,
                                      kronos_features=kronos_features)

        # v4.0: Regime-aware prediction
        regime = detect_regime(df)
        if trained_model.regime_models and regime in trained_model.regime_models:
            score = trained_model.predict_regime(feat_dict, regime)
        elif trained_model.meta_model:
            score = trained_model.predict_meta(feat_dict)
        else:
            score = trained_model.predict_proba(feat_dict)

        sig["ml_score"] = round(float(score), 4)
        sig["regime"] = regime

        # v4.0: Adaptive threshold
        if cfg.use_adaptive_threshold:
            # This is set externally from paper trades in the dashboard
            pass

        ml_mult = ml_score_to_size_mult(score, cfg)
        gate_mult = float(sig.get("size_mult", 1.0))
        sig["ml_size_mult"] = round(min(ml_mult, gate_mult), 2)
        sig["ml_filtered"] = score < cfg.min_ml_score

        tier = str(sig.get("tier", "B"))
        if score >= 0.80 and tier in ("B", "C"):
            sig["ml_tier_upgrade"] = True; sig["tier"] = "A" if tier == "B" else "B"
        else:
            sig["ml_tier_upgrade"] = False

    # v4.0: Correlation check with 1/sqrt(n) reduction
    signals = check_signal_correlation(signals)

    # v4.1: Attach symbol so VaR / correlation sizing work with single-asset data
    if price_data and len(price_data) == 1:
        _only_symbol = next(iter(price_data))
        for sig in signals:
            if not sig.get("symbol"):
                sig["symbol"] = _only_symbol

    # v4.0: Portfolio risk check
    pr = None
    if price_data:
        signals, pr = portfolio_risk_check(signals, price_data, cfg)

    signals.sort(key=lambda s: float(s.get("ml_score", 0.5)), reverse=True)
    return signals, pr


# ─────────────────────────────────────────────────────────────────────────────
# ROLLING IC + ADAPTIVE ADWIN + PSI
# ─────────────────────────────────────────────────────────────────────────────

def compute_rolling_ic(trained_model, X, y_return, window=50) -> pd.Series:
    if not trained_model.is_valid or X.empty: return pd.Series(dtype=float)
    X_aligned = X.reindex(columns=trained_model.feature_names)
    try:
        scores = pd.Series(trained_model.model.predict(X_aligned.values), index=X_aligned.index)
    except: return pd.Series(dtype=float)
    common = scores.index.intersection(y_return.index)
    scores = scores.loc[common]; y_ret = y_return.loc[common]
    ric = []; idx = []
    for end in range(window, len(scores)+1):
        s = scores.iloc[end-window:end].values; r = y_ret.iloc[end-window:end].values
        mask = ~np.isnan(r)
        if mask.sum() > 10:
            ic,_ = spearmanr(s[mask],r[mask]); ric.append(float(ic) if not np.isnan(ic) else 0.0)
        else: ric.append(np.nan)
        idx.append(scores.index[end-1])
    return pd.Series(ric, index=idx, name="rolling_ic")


def adwin_detect(series, delta=0.002) -> list[int]:
    values = series.dropna().values; n = len(values); change_pts = []
    if n < 30: return change_pts
    for w in [max(10,n//20), max(15,n//10), max(20,n//5)]:
        for i in range(w, n-w):
            w0=values[i-w:i]; w1=values[i:i+w]; m=min(len(w0),len(w1))
            bound=np.sqrt((1/(2*m))*np.log(4*n/delta))
            if abs(w0.mean()-w1.mean())>=bound: change_pts.append(i)
    if not change_pts: return []
    merged=[]
    for cp in sorted(change_pts):
        if not merged or cp-merged[-1]>10: merged.append(cp)
    return merged


def _psi(expected, actual, bins=10, method="quantile") -> float:
    eps=1e-6; exp_v=expected[~np.isnan(expected)]; act_v=actual[~np.isnan(actual)]
    # v4.3.1: small windows cannot fill 10 bins; cut the bin count so PSI is
    # not dominated by sampling noise (about 10 recent rows per bin).
    bins=int(max(2, min(bins, max(2, len(act_v)//10))))
    if len(exp_v)<bins*2 or len(act_v)<5: return 0.0
    try:
        if method=="quantile":
            edges=np.unique(np.percentile(exp_v,np.linspace(0,100,bins+1)))
            if len(edges)<3: return 0.0
            exp_c,_=np.histogram(exp_v,bins=edges); act_c,_=np.histogram(act_v,bins=edges)
        else:
            exp_c,edges=np.histogram(exp_v,bins=bins); act_c,_=np.histogram(act_v,bins=edges)
        exp_p=exp_c/(exp_c.sum()+eps); act_p=act_c/(act_c.sum()+eps)
        return float(np.sum((exp_p-act_p)*np.log((exp_p+eps)/(act_p+eps))))
    except: return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# DRIFT MONITORING
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DriftReport:
    timestamp:str; n_recent_bars:int; feature_drift_scores:dict; label_drift:float
    model_accuracy_recent:float; model_accuracy_train:float
    rolling_ic_mean:float; rolling_ic_trend:float; adwin_change_points:list
    retrain_recommended:bool; reason:str
    psi_threshold_used:float=0.20; bonferroni_adjusted:bool=False
    high_drift_features:list=field(default_factory=list)
    action:str="MONITOR"
    # v4.0
    recommended_refit:bool=False  # True → use incremental refit instead of full retrain
    # v4.3.1 (H9): PSI per feature group (correlated features are not separate tests)
    feature_group_drift_scores:dict=field(default_factory=dict)


def monitor_drift(trained_model, X_recent, y_recent, X_train_sample, cfg=ML_CFG, n_recent=50,
                  y_recent_label=None, label_type="tp_hit") -> DriftReport:
    if X_recent.empty or not trained_model.is_valid:
        return DriftReport(timestamp=_now_str(),n_recent_bars=0,feature_drift_scores={},
                          label_drift=0.0,model_accuracy_recent=0.0,model_accuracy_train=trained_model.avg_accuracy,
                          rolling_ic_mean=0.0,rolling_ic_trend=0.0,adwin_change_points=[],
                          retrain_recommended=False,reason="Insufficient data")

    # v4.3.1 (H9): PSI is computed per feature, then averaged per feature group.
    # Correlated features in one group count as ONE test, so the threshold is
    # the fixed drift_psi_threshold (0.20). No per-feature Bonferroni cut.
    psi_threshold = float(getattr(cfg, "drift_psi_threshold", 0.20) or 0.20)
    drift_scores={}
    for fname in list(trained_model.feature_names)[:80]:
        if fname in X_recent.columns and fname in X_train_sample.columns:
            tr_v=X_train_sample[fname].dropna().values; re_v=X_recent[fname].dropna().values
            if len(tr_v)>10 and len(re_v)>5:
                psi=_psi(tr_v,re_v,method="quantile"); drift_scores[fname]=round(psi,4)
    group_of={f:g for g,fl in FEATURE_GROUPS.items() for f in fl}
    buckets:dict[str,list[float]]={}
    for fname,psi in drift_scores.items():
        buckets.setdefault(group_of.get(fname,"other"),[]).append(float(psi))
    group_drift={g:round(float(np.mean(v)),4) for g,v in buckets.items() if v}
    high_drift=[g for g,v in group_drift.items() if v>psi_threshold]

    rolling_ic=compute_rolling_ic(trained_model,X_recent,y_recent,cfg.rolling_ic_window)
    ic_mean=float(rolling_ic.mean()) if not rolling_ic.empty else 0.0; ic_trend=0.0
    if len(rolling_ic.dropna())>=5:
        ic_vals=rolling_ic.dropna().values; ic_trend=float(np.polyfit(np.arange(len(ic_vals)),ic_vals,1)[0])

    X_rec_aligned=X_recent.reindex(columns=trained_model.feature_names); adwin_pts=[]
    try:
        scores_arr=trained_model.model.predict(X_rec_aligned.values)
        adwin_pts=adwin_detect(pd.Series(scores_arr,index=X_recent.index),cfg.adwin_delta)
    except: pass

    # v4.1: Evaluate recent accuracy against the SAME label column the model
    # was trained on (y_recent is forward return and is used only for IC).
    # Before, a tp_hit model was scored against sign(y_return), so the reported
    # accuracy and the accuracy drop were not comparable to training accuracy.
    X_rec=X_recent.tail(n_recent).reindex(columns=trained_model.feature_names)
    y_rec=(y_recent_label if y_recent_label is not None else y_recent).reindex(X_rec.index)
    recent_acc=0.0
    if label_type != "return" and len(X_rec)>10 and trained_model.model is not None:
        try:
            preds=(trained_model.model.predict(X_rec.values)>0.5).astype(int)
            y_bin=(y_rec.fillna(0).values>0).astype(int); recent_acc=float((preds==y_bin).mean())
        except: pass

    acc_drop=(trained_model.avg_accuracy-recent_acc) if label_type != "return" else 0.0
    label_drift=(abs(float(y_rec.dropna().mean())-0.5)
                 if (label_type != "return" and len(y_rec.dropna())>0) else 0.0)

    retrain=False; action="MONITOR"; reason=""; recommended_refit=False
    critical_psi=[g for g,psi in group_drift.items() if psi>0.50]
    # RETIRE needs a second check (accuracy drop), not PSI alone.
    if critical_psi and acc_drop>0.10:
        action="RETIRE"; reason=(f"🚫 Critical PSI in: {', '.join(critical_psi[:3])} "
                                 f"and accuracy drop {acc_drop:.1%}")
    elif acc_drop>0.15:
        action="PAUSE"; reason=f"⏸️ Severe accuracy drop: {acc_drop:.1%}"
    elif len(high_drift)>=2 or acc_drop>0.10:
        retrain=True
        # v4.0: If online learning enabled, recommend refit instead of full retrain
        if cfg.use_online_learning and acc_drop < 0.15:
            recommended_refit=True; action="REFIT"
            reason=f"🔄 Incremental refit recommended (accuracy drop {acc_drop:.1%})"
        else:
            action="RETRAIN"
        parts=[]
        if len(high_drift)>=3: parts.append(f"PSI drift: {', '.join(high_drift[:3])}")
        if acc_drop>0.10: parts.append(f"Accuracy drop {acc_drop:.1%}")
        if not recommended_refit: reason="🔄 " + " | ".join(parts)
    elif (ic_trend<-0.002 and ic_mean<0.02) or len(adwin_pts)>=2:
        retrain=True
        if cfg.use_online_learning:
            recommended_refit=True; action="REFIT"
            reason="🔄 Incremental refit (IC declining or ADWIN change-points)"
        else:
            action="RETRAIN"
        parts=[]
        if ic_trend<-0.002 and ic_mean<0.02: parts.append(f"IC declining ({ic_trend:.4f})")
        if len(adwin_pts)>=2: parts.append(f"ADWIN: {len(adwin_pts)} change-points")
        if not recommended_refit: reason="🔄 " + " | ".join(parts)
    else:
        reason="✅ All metrics within normal range"

    return DriftReport(
        timestamp=_now_str(),n_recent_bars=len(X_recent),feature_drift_scores=drift_scores,
        label_drift=label_drift,model_accuracy_recent=recent_acc,
        model_accuracy_train=trained_model.avg_accuracy,rolling_ic_mean=ic_mean,
        rolling_ic_trend=ic_trend,adwin_change_points=adwin_pts,
        retrain_recommended=retrain,reason=reason,psi_threshold_used=psi_threshold,
        bonferroni_adjusted=False,high_drift_features=high_drift,
        action=action,recommended_refit=recommended_refit,
        feature_group_drift_scores=group_drift,
    )


def feature_group_report(X: pd.DataFrame) -> list[dict[str, Any]]:
    """v4.3.1 (H10): per feature group, show available / missing / constant.

    A missing group stays NaN in the matrix; it is not filled with zeros.
    """
    rows: list[dict[str, Any]] = []
    if X is None or not hasattr(X, "columns") or len(X) == 0:
        return rows
    for group, feats in FEATURE_GROUPS.items():
        present = [f for f in feats if f in X.columns]
        if not present:
            rows.append({"group": group, "features": len(feats), "available": 0,
                         "missing": len(feats), "constant": 0, "status": "missing"})
            continue
        block = X[present].apply(pd.to_numeric, errors="coerce")
        avail = block.notna().any(axis=0)
        const = avail & (block.nunique(dropna=True) <= 1)
        n_avail = int(avail.sum())
        n_const = int(const.sum())
        if n_avail == 0:
            status = "missing"
        elif n_avail == n_const:
            status = "constant"
        else:
            status = "ok"
        rows.append({
            "group": group,
            "features": len(present),
            "available": n_avail,
            "missing": len(present) - n_avail,
            "constant": n_const,
            "status": status,
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# FULL BACKTESTER  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# BACKTESTER RESULT DATACLASS  — v4.0
# FIX 1.1: The original file defined BacktestResult TWICE (lines 2217 and 2238).
# The second definition silently shadowed the first. Only one definition is kept.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    total_trades: int     = 0
    win_rate: float       = 0.0
    total_pnl_pct: float  = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float   = 0.0
    avg_trade_pnl: float  = 0.0
    avg_win: float        = 0.0
    avg_loss: float       = 0.0
    expectancy: float     = 0.0
    commission_total: float = 0.0
    slippage_total: float = 0.0
    funding_total: float  = 0.0
    equity_curve: list    = field(default_factory=list)
    trade_log: list       = field(default_factory=list)
    # v4.3.1: bootstrap 95% CI (2000 resamples) and report notes
    expectancy_ci_low: Optional[float] = None
    expectancy_ci_high: Optional[float] = None
    win_rate_ci_low: Optional[float] = None
    win_rate_ci_high: Optional[float] = None
    warning: str = ""
    reconciliation_error: float = 0.0
    simplified_margin: bool = True     # no maintenance margin / liquidation model
    flat_funding: bool = True          # flat funding rate, not real funding history
    # v4.3.2: bars scanned while flat, signals, approvals and reject reasons
    scan_counts: dict     = field(default_factory=dict)


def _bootstrap_ci(values, stat_fn, n_resamples: int = 2000, seed: int = 42):
    """Bootstrap 95% CI for a statistic of a 1-D sample (2000 resamples)."""
    if values is None or len(values) < 2:
        return (None, None)
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(n_resamples), len(arr)))
    boots = np.array([stat_fn(arr[row]) for row in idx], dtype=float)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _kronos_signal(price: float, atr: float, row: Optional[dict], cfg: MLConfig) -> list[dict]:
    """Kronos-only candidate (arm B): sign of the expected move, ATR stop and target."""
    exp = float((row or {}).get("kronos_exp_ret_pct", np.nan))
    if not np.isfinite(exp) or exp == 0:
        return []
    side = 1.0 if exp > 0 else -1.0
    return [{
        "dir": "LONG" if exp > 0 else "SHORT", "entry": price,
        "stop": price - side * cfg.sl_atr_mult * atr, "tp1": price + side * cfg.tp_atr_mult * atr,
        "rr": cfg.tp_atr_mult / cfg.sl_atr_mult, "level": "KRONOS", "size_mult": 0.7,
    }]


def run_backtest(
    df: pd.DataFrame,
    trained_model: TrainedModel,
    vp: Optional[dict] = None,
    cfg: MLConfig = ML_CFG,
    initial_capital: float = 10000.0,
    kronos_df: Optional[pd.DataFrame] = None,
    signal_source: str = "vp",
) -> BacktestResult:
    """
    v4.3.1: The backtest calls the same ``decide_bar`` function as the Live tab.

      - Signals come from generate_vp_signals() on a past-only VP per bar.
      - Each signal goes through decide_bar() with the ML score, ATR% and the
        Kronos features for that bar. No private backtest rule.
      - Entry is at the OPEN of the next bar (live you act after the close).
      - PnL is NET: entry fee + exit fee are in every trade. The entry fee is
        taken from capital at entry and again in the trade record, so
        ``capital - initial_capital == sum(pnl) - funding_total``.
      - Commission, slippage both legs and flat funding are charged; one
        position at a time. Margin is simplified (no maintenance margin).
      - Walk-forward out-of-fold scores are used when the model has them,
        otherwise in-sample scores (optimistic, shown as a warning in the UI).
      - ``signal_source="kronos"`` (comparison arm B) ignores the VP signal and
        the ML score: direction is the sign of the expected move, with the
        sl_atr_mult / tp_atr_mult distances. The Kronos gate still applies.
    """
    from decision_engine import (
        decide_bar, kronos_features_enabled, kronos_gate_enabled, reason_category,
    )
    from kronos_engine import load_calibration

    if signal_source not in ("vp", "kronos"):
        raise ValueError("signal_source must be 'vp' or 'kronos'.")
    if trained_model is None or not trained_model.is_valid:
        return BacktestResult()

    scan: dict[str, Any] = {"bars": 0, "signals": 0, "approved": 0, "rejects": {}}
    capital = initial_capital
    equity_curve: list[float] = [capital]
    trade_log: list[dict] = []
    commission_total = 0.0
    slippage_total = 0.0
    funding_total = 0.0

    X = build_feature_matrix(
        df, None, cfg,
        kronos_df=kronos_df if kronos_features_enabled(cfg) else None,
    )
    if X.empty:
        return BacktestResult()

    # Prefer walk-forward out-of-fold scores (no train/test leakage).
    scores = pd.Series(np.nan, index=X.index, dtype=float)
    oof = getattr(trained_model, "oof_scores", None)
    if isinstance(oof, pd.Series) and len(oof) > 0:
        oof_aligned = oof.reindex(X.index)
        if getattr(trained_model, "label_type", "tp_hit") == "return":
            oof_aligned = np.clip(0.5 + oof_aligned * 10.0, 0.0, 1.0)
        scores = pd.Series(oof_aligned, index=X.index, dtype=float)
    if int(scores.notna().sum()) < 10:
        try:
            fallback = trained_model.model.predict(
                X.reindex(columns=trained_model.feature_names).values
            )
            scores = pd.Series(np.asarray(fallback, dtype=float), index=X.index)
        except Exception:
            return BacktestResult()

    opens   = df["open"].to_numpy(dtype=float)
    highs   = df["high"].to_numpy(dtype=float)
    lows    = df["low"].to_numpy(dtype=float)
    closes  = df["close"].to_numpy(dtype=float)
    vols    = df["volume"].to_numpy(dtype=float)
    atr_col = "atr_smoothed" if (cfg.use_smoothed_atr and "atr_smoothed" in df.columns) else "atr"
    atrs    = df[atr_col].to_numpy(dtype=float) if atr_col in df.columns else np.full(len(df), np.nan)
    n       = len(df)

    window = int(getattr(cfg, "vp_window_bars", 200) or 200)
    tf_name = getattr(trained_model, "timeframe", "1h")
    funding_every = {"5m": 96, "15m": 32, "1h": 8, "4h": 2, "1d": 1}.get(tf_name, 8)
    bars_per_year = {"5m": 105120, "15m": 35040, "1h": 8760, "4h": 2190, "1d": 365}.get(tf_name, 8760)

    rng = np.random.default_rng(42)
    position = None
    pending = None
    score_map = scores.to_dict()
    gate_on = kronos_gate_enabled(cfg)
    calibration = load_calibration() if gate_on else None
    k_index: dict[Any, dict[str, float]] = {}
    if gate_on and kronos_df is not None and len(kronos_df) > 0:
        k_al = kronos_df.reindex(df.index)
        k_index = k_al.to_dict(orient="index")

    def _kronos_row(ts):
        row = k_index.get(ts)
        if not row:
            return None
        vals = {str(k): float(v) for k, v in row.items()}
        if all(not np.isfinite(v) for v in vals.values()):
            return None
        return vals

    def _close_position(exit_kind: str, fill: float, slip_abs: float, bar_time, bar_idx: int) -> None:
        nonlocal capital, commission_total, slippage_total, position
        pos = position
        notional = pos["notional"]
        if pos["direction"] == "LONG":
            gross = (fill - pos["entry"]) / pos["entry"] * notional
        else:
            gross = (pos["entry"] - fill) / pos["entry"] * notional
        exit_fee = abs(notional * (fill / pos["entry"])) * cfg.backtest_commission
        net_pnl = gross - pos["entry_fee"] - exit_fee
        capital += gross - exit_fee
        commission_total += exit_fee
        exit_slip_usd = notional * (slip_abs / fill) if fill > 0 else 0.0
        slippage_total += exit_slip_usd
        trade_log.append({
            "signal_time": pos["signal_time"], "entry_time": pos["entry_time"],
            "exit_time": bar_time, "direction": pos["direction"],
            "entry": pos["entry"], "exit": fill, "type": exit_kind,
            "pnl": net_pnl, "gross_pnl": gross,
            "commission": pos["entry_fee"] + exit_fee,
            "entry_fee": pos["entry_fee"], "exit_fee": exit_fee,
            "funding": pos["funding"],
            "slippage": pos["entry_slip_usd"] + exit_slip_usd,
            "bars": bar_idx - pos["entry_idx"], "ml_score": pos["ml_score"],
            "level": pos["level"], "rr": pos["rr"], "size": pos["size"],
            "stop": pos["stop"], "notional": notional,
        })
        position = None

    for i in range(n):
        bar_time = df.index[i]

        # 1) Enter a pending signal at this bar's open (bar after the signal)
        if pending is not None and position is None:
            sig = pending
            pending = None
            o = opens[i]
            if np.isfinite(o) and o > 0:
                slip = abs(rng.normal(0, cfg.backtest_slippage_bps / 10000 * o))
                fill = o + slip if sig["dir"] == "LONG" else o - slip
                stop, tp = sig["stop"], sig["tp"]
                gap_ok = (stop < fill < tp) if sig["dir"] == "LONG" else (tp < fill < stop)
                if gap_ok:
                    size = float(sig.get("size", 0.0))
                    if size > 0 and capital > 0:
                        notional = capital * size
                        entry_fee = notional * cfg.backtest_commission
                        capital -= entry_fee
                        commission_total += entry_fee
                        entry_slip_usd = notional * (slip / fill) if fill > 0 else 0.0
                        slippage_total += entry_slip_usd
                        position = {
                            "direction": sig["dir"], "entry": fill, "stop": stop, "tp": tp,
                            "notional": notional, "size": size, "entry_idx": i,
                            "entry_time": bar_time, "signal_time": sig["signal_time"],
                            "entry_fee": entry_fee, "entry_slip_usd": entry_slip_usd,
                            "funding": 0.0, "ml_score": sig["ml_score"],
                            "level": sig["level"], "rr": sig["rr"],
                        }

        # 2) Manage an open position with this bar's high/low
        if position is not None:
            bars_held = i - position["entry_idx"]
            if bars_held > 0 and funding_every > 0 and bars_held % funding_every == 0:
                funding = position["notional"] * cfg.backtest_funding_rate
                capital -= funding
                funding_total += funding
                position["funding"] += funding
            slip_exit = abs(rng.normal(0, cfg.backtest_slippage_bps / 10000 * closes[i]))
            if position["direction"] == "LONG":
                if lows[i] <= position["stop"]:
                    _close_position("SL", position["stop"] - slip_exit, slip_exit, bar_time, i)
                elif highs[i] >= position["tp"]:
                    _close_position("TP", position["tp"] - slip_exit, slip_exit, bar_time, i)
            else:
                if highs[i] >= position["stop"]:
                    _close_position("SL", position["stop"] + slip_exit, slip_exit, bar_time, i)
                elif lows[i] <= position["tp"]:
                    _close_position("TP", position["tp"] + slip_exit, slip_exit, bar_time, i)
            if position is not None and capital < initial_capital * 0.1:
                _close_position("LIQUIDATION", closes[i], 0.0, bar_time, i)
                break

        # 3) Look for a new signal at this bar close (scored bars only)
        if position is None and pending is None and i + 1 < n and bar_time in score_map:
            sc = float(score_map[bar_time])
            atr_i = atrs[i]
            if np.isfinite(sc) and np.isfinite(atr_i) and atr_i > 0 and closes[i] > 0:
                scan["bars"] += 1
                k_row = _kronos_row(bar_time) if gate_on else None
                if signal_source == "kronos":
                    sigs = _kronos_signal(closes[i], atr_i, k_row, cfg)
                else:
                    vp_i = _vp_arrays_at(highs, lows, vols, i, bins=80, max_bars=window)
                    sigs = generate_vp_signals(closes[i], vp_i, atr_i)
                if sigs:
                    scan["signals"] += 1
                    best = max(sigs, key=lambda s: float(s.get("rr", 0.0)))
                    # Shared decision rule: identical to the Live tab.
                    dec = decide_bar(
                        best, sc, atr_i / closes[i] * 100.0,
                        k_row, cfg, model_valid=signal_source == "vp", calibration=calibration,
                    )
                    if dec.action not in ("LONG", "SHORT"):
                        for cat in {reason_category(r) for r in dec.reasons}:
                            scan["rejects"][cat] = scan["rejects"].get(cat, 0) + 1
                    if dec.action in ("LONG", "SHORT") and dec.size_factor > 0:
                        scan["approved"] += 1
                        pending = {
                            "dir": dec.action, "stop": float(dec.stop), "tp": float(dec.tp),
                            "ml_score": sc, "level": dec.level,
                            "rr": float(dec.rr), "size": float(dec.size_factor),
                            "signal_time": bar_time,
                        }

        equity_curve.append(capital)

    # Close an open position at the last close
    if position is not None:
        _close_position("CLOSE", closes[-1], 0.0, df.index[-1], n - 1)
        equity_curve[-1] = capital

    # Compute stats (all net values, same equity curve)
    pnls = [float(t["pnl"]) for t in trade_log]
    wins = [t for t in trade_log if t["pnl"] > 0]
    losses = [t for t in trade_log if t["pnl"] < 0]
    wr = len(wins) / len(trade_log) if trade_log else 0
    total_pnl = capital - initial_capital
    equity_arr = np.array(equity_curve)
    peak = np.maximum.accumulate(equity_arr)
    drawdown = (peak - equity_arr) / peak
    max_dd = float(drawdown.max()) * 100 if len(drawdown) > 0 else 0

    returns = np.diff(equity_arr) / equity_arr[:-1] if len(equity_arr) > 1 else np.array([0])
    sharpe = float(returns.mean() / returns.std() * np.sqrt(bars_per_year)) if returns.std() > 0 else 0

    avg_win = float(np.mean([t["pnl"] for t in wins])) if wins else 0
    avg_loss = float(np.mean([t["pnl"] for t in losses])) if losses else 0
    expectancy = (wr * avg_win) - ((1 - wr) * abs(avg_loss)) if trade_log else 0

    # v4.3.1: bootstrap 95% CI on net expectancy and win rate (2000 resamples)
    exp_lo, exp_hi = _bootstrap_ci(pnls, lambda a: float(np.mean(a)))
    wr_lo, wr_hi = _bootstrap_ci(pnls, lambda a: float(np.mean(a > 0)))
    recon_err = (capital - initial_capital) - (float(sum(pnls)) - funding_total)
    notes: list[str] = []
    if trade_log and len(trade_log) < 30:
        notes.append(
            f"Only {len(trade_log)} trades (< 30): small sample, wide confidence interval."
        )
    if abs(recon_err) > 1e-6:
        notes.append(f"Equity does not reconcile with trade PnL (difference {recon_err:.6f}).")

    return BacktestResult(
        total_trades=len(trade_log),
        win_rate=wr,
        total_pnl_pct=total_pnl / initial_capital * 100,
        max_drawdown_pct=max_dd,
        sharpe_ratio=sharpe,
        avg_trade_pnl=float(np.mean(pnls)) if trade_log else 0,
        avg_win=avg_win,
        avg_loss=avg_loss,
        expectancy=expectancy,
        commission_total=commission_total,
        slippage_total=slippage_total,
        funding_total=funding_total,
        equity_curve=equity_curve,
        trade_log=trade_log,
        expectancy_ci_low=exp_lo,
        expectancy_ci_high=exp_hi,
        win_rate_ci_low=wr_lo,
        win_rate_ci_high=wr_hi,
        warning=" ".join(notes),
        reconciliation_error=float(recon_err),
        simplified_margin=True,
        flat_funding=True,
        scan_counts=scan,
    )

# ─────────────────────────────────────────────────────────────────────────────
# PROMETHEUS METRICS  — v4.0
# ─────────────────────────────────────────────────────────────────────────────

def start_prometheus_server(cfg: MLConfig = ML_CFG) -> Optional[Any]:
    """v4.0: Start Prometheus metrics HTTP server."""
    prom_mod, ok = _try_import("prometheus_client")
    if not ok or not cfg.use_prometheus:
        return None
    try:
        from prometheus_client import start_http_server
        start_http_server(cfg.prometheus_port)
        log.info("Prometheus server started on port %d", cfg.prometheus_port)
        return True
    except Exception as exc:
        log.warning("Prometheus start failed: %s", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_feature_importance(fold_results: list) -> pd.Series:
    """Average feature importance across folds."""
    if not fold_results:
        return pd.Series(dtype=float)
    all_fi = pd.DataFrame([fr.feature_importances for fr in fold_results])
    return all_fi.mean().sort_values(ascending=False)


def summarize_fold_results(fold_results: list) -> dict:
    """Compute summary statistics across folds."""
    if not fold_results:
        return {}
    metrics = ["accuracy", "precision", "recall", "f1", "ic_spearman", "log_loss"]
    summary = {}
    for m in metrics:
        vals = [getattr(fr, m, np.nan) for fr in fold_results]
        summary[f"mean_{m}"] = float(np.nanmean(vals))
        summary[f"std_{m}"] = float(np.nanstd(vals))

    best_iters = [fr.best_iteration for fr in fold_results if fr.best_iteration > 0]
    if best_iters:
        summary["mean_best_iteration"] = float(np.mean(best_iters))

    regimes = [fr.regime for fr in fold_results if hasattr(fr, 'regime') and fr.regime]
    if regimes:
        summary["regimes"] = list(set(regimes))

    return summary


def shap_explanation(
    trained_model: TrainedModel,
    X_sample: pd.DataFrame,
    max_samples: int = 100,
) -> Optional[np.ndarray]:
    """Compute SHAP values for a sample of data."""
    # Guard against None or empty DataFrames
    if X_sample is None or (isinstance(X_sample, pd.DataFrame) and X_sample.empty):
        return None

    shap_mod, ok = _try_import("shap")
    if not ok or not trained_model.is_valid:
        return None

    X = X_sample.tail(max_samples).reindex(columns=trained_model.feature_names)
    try:
        explainer = shap_mod.TreeExplainer(trained_model.model)
        shap_vals = explainer.shap_values(X)
        # For binary classification, shap returns list — use class 1
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        return shap_vals
    except Exception as exc:
        log.warning("SHAP explanation failed: %s", exc)
        return None
