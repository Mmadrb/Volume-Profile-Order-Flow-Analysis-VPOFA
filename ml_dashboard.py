"""
VPOFA ML Dashboard — v4.0
==========================
Run:
  streamlit run ml_dashboard.py
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from ml_pipeline import (
    ALL_FEATURES, FEATURE_GROUPS, ML_CFG, MLConfig, TrainedModel, DriftReport,
    apply_ml_filter, build_feature_matrix, check_dependencies, compute_rolling_ic,
    engineer_features, generate_labels, monitor_drift,
    compute_vp, compute_vp_at, generate_vp_signals,
    aggregate_feature_importance, shap_prune_features, summarize_fold_results,
    shap_explanation, train_model, run_backtest, BacktestResult,
    kelly_fraction, kelly_half, check_signal_correlation,
    compute_adaptive_threshold, detect_regime, compute_smoothed_atr,
    BinanceLOBFeed, IncrementalVP, FeatureAutoencoder,
    PortfolioRisk, portfolio_risk_check, round_trip_cost_pct,
    feature_group_report, _now_str, _try_import, MODEL_VERSION,
)

# v4.2: Persistent users, paper trades, training runs and audit log (SQLite)
from storage import (
    init_db, create_user, list_users, login as verify_login, log_event,
    add_paper_trade, update_paper_trade, list_paper_trades,
    add_training_run, list_training_runs,
    add_kronos_forecast, list_kronos_forecasts,
)

# v4.3: Kronos foundation-model forecast + LONG/SHORT/NO-TRADE decision layer
from kronos_engine import (
    KronosConfig, KronosForecaster, KRONOS_FEATURES, KRONOS_MODELS,
    build_kronos_feature_matrix, evaluate_kronos_forecasts,
    refresh_forecast_evaluations, forecast_to_record,
    kronos_availability, kronos_model_spec, drop_open_candle, wilson_interval,
    fit_probability_calibration, save_calibration, load_calibration,
    MIN_SAMPLES_FOR_PROB, CALIBRATION_MIN_N,
)
from decision_engine import (
    build_decisions, send_decision_to_execution, auto_execute_enabled,
    decision_key, decision_metrics,
)

import dataclasses as _dc

log = logging.getLogger("vpofa.ml_dashboard")

st.set_page_config(
    page_title="VPOFA ML v4",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="#fafafa",
    font=dict(family="Inter, sans-serif", size=11, color="#334155"),
    margin=dict(l=4, r=4, t=36, b=4),
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.ml-header{font-size:1.75rem;font-weight:700;color:#0f172a;line-height:1.2;}
.ml-sub{font-size:.85rem;color:#64748b;margin-top:2px;margin-bottom:1rem;}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-size:.75rem;font-weight:600;letter-spacing:.03em;}
.badge-green{background:#dcfce7;color:#166534;}
.badge-darkgreen{background:#14532d;color:#f0fdf4;}
.badge-red{background:#fee2e2;color:#991b1b;}
.badge-blue{background:#dbeafe;color:#1e40af;}
.badge-orange{background:#ffedd5;color:#9a3412;}
.badge-gray{background:#f1f5f9;color:#475569;}
.badge-yellow{background:#fef9c3;color:#854d0e;}
.badge-purple{background:#f3e8ff;color:#6b21a8;}
.score-bar-outer{background:#e2e8f0;border-radius:6px;height:10px;margin:4px 0;}
.score-bar-inner{height:10px;border-radius:6px;transition:width .4s;}
.signal-ml{border-radius:8px;padding:10px 14px;margin:6px 0;border-left:5px solid;}
.sig-high{background:#f0fdf4;border-color:#16a34a;}
.sig-med{background:#fffbeb;border-color:#f59e0b;}
.sig-low{background:#fef2f2;border-color:#dc2626;}
.sig-neutral{background:#f8fafc;border-color:#94a3b8;}
.drift-warn{background:#fef9c3;border:1px solid #f59e0b;border-radius:8px;padding:12px 16px;margin:8px 0;}
.drift-ok{background:#f0fdf4;border:1px solid #16a34a;border-radius:8px;padding:12px 16px;margin:8px 0;}
.drift-critical{background:#fee2e2;border:1px solid #dc2626;border-radius:8px;padding:12px 16px;margin:8px 0;}
.drift-pause{background:#ffedd5;border:1px solid #f59e0b;border-radius:8px;padding:12px 16px;margin:8px 0;}
.evidence-line{background:#dbeafe;border:1px solid #3b82f6;border-radius:8px;padding:10px 16px;margin:8px 0;font-size:.88rem;}
div[data-testid="stMetricValue"]{font-size:1.15rem!important;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ── ASSET UNIVERSE ────────────────────────────────────────────────────────────
# "yf_ticker"  : Yahoo Finance ticker string used for Forex and Commodities.
# "exchanges"  : ccxt exchange map used for Crypto only.
# "data_source": "ccxt" | "yfinance"
# ─────────────────────────────────────────────────────────────────────────────

ASSET_UNIVERSE: dict[str, dict] = {

    # ── Crypto: Large-cap ─────────────────────────────────────────────────
    "BTC/USDT": {
        "exchanges": {
            "kucoin": "BTC/USDT", "okx": "BTC/USDT",
            "bybit": "BTC/USDT",  "binance": "BTC/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "ETH/USDT": {
        "exchanges": {
            "kucoin": "ETH/USDT", "okx": "ETH/USDT",
            "bybit": "ETH/USDT",  "binance": "ETH/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "SOL/USDT": {
        "exchanges": {
            "kucoin": "SOL/USDT", "okx": "SOL/USDT",
            "bybit": "SOL/USDT",  "binance": "SOL/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "BNB/USDT": {
        "exchanges": {
            "kucoin": "BNB/USDT", "okx": "BNB/USDT",
            "bybit": "BNB/USDT",  "binance": "BNB/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "XRP/USDT": {
        "exchanges": {
            "kucoin": "XRP/USDT", "okx": "XRP/USDT",
            "bybit": "XRP/USDT",  "binance": "XRP/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },

    # ── Crypto: Mid-cap ───────────────────────────────────────────────────
    "ADA/USDT": {
        "exchanges": {
            "kucoin": "ADA/USDT", "okx": "ADA/USDT",
            "bybit": "ADA/USDT",  "binance": "ADA/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "AVAX/USDT": {
        "exchanges": {
            "kucoin": "AVAX/USDT", "okx": "AVAX/USDT",
            "bybit": "AVAX/USDT",  "binance": "AVAX/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "DOT/USDT": {
        "exchanges": {
            "kucoin": "DOT/USDT", "okx": "DOT/USDT",
            "bybit": "DOT/USDT",  "binance": "DOT/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "LINK/USDT": {
        "exchanges": {
            "kucoin": "LINK/USDT", "okx": "LINK/USDT",
            "bybit": "LINK/USDT",  "binance": "LINK/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "DOGE/USDT": {
        "exchanges": {
            "kucoin": "DOGE/USDT", "okx": "DOGE/USDT",
            "bybit": "DOGE/USDT",  "binance": "DOGE/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "MATIC/USDT": {
        "exchanges": {
            "kucoin": "MATIC/USDT", "okx": "MATIC/USDT",
            "bybit": "MATIC/USDT",  "binance": "MATIC/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "LTC/USDT": {
        "exchanges": {
            "kucoin": "LTC/USDT", "okx": "LTC/USDT",
            "bybit": "LTC/USDT",  "binance": "LTC/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "UNI/USDT": {
        "exchanges": {
            "kucoin": "UNI/USDT", "okx": "UNI/USDT",
            "bybit": "UNI/USDT",  "binance": "UNI/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },
    "ATOM/USDT": {
        "exchanges": {
            "kucoin": "ATOM/USDT", "okx": "ATOM/USDT",
            "bybit": "ATOM/USDT",  "binance": "ATOM/USDT",
        },
        "class": "Crypto", "quote": "USDT",
        "is_crypto": True, "data_source": "ccxt",
    },

    # ── Crypto: BTC pairs ─────────────────────────────────────────────────
    "ETH/BTC": {
        "exchanges": {
            "kucoin": "ETH/BTC", "okx": "ETH/BTC",
            "bybit": "ETH/BTC",  "binance": "ETH/BTC",
        },
        "class": "Crypto", "quote": "BTC",
        "is_crypto": True, "data_source": "ccxt",
    },

    # ── Forex: Majors — sourced from Yahoo Finance (no API key needed) ────
    # Yahoo Finance forex tickers follow the pattern XXXYYY=X
    "EUR/USD": {
        "yf_ticker": "EURUSD=X",
        "class": "Forex", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "GBP/USD": {
        "yf_ticker": "GBPUSD=X",
        "class": "Forex", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "USD/JPY": {
        "yf_ticker": "USDJPY=X",
        "class": "Forex", "quote": "JPY",
        "is_crypto": False, "data_source": "yfinance",
    },
    "USD/CHF": {
        "yf_ticker": "USDCHF=X",
        "class": "Forex", "quote": "CHF",
        "is_crypto": False, "data_source": "yfinance",
    },
    "AUD/USD": {
        "yf_ticker": "AUDUSD=X",
        "class": "Forex", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "USD/CAD": {
        "yf_ticker": "USDCAD=X",
        "class": "Forex", "quote": "CAD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "NZD/USD": {
        "yf_ticker": "NZDUSD=X",
        "class": "Forex", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },

    # ── Forex: Crosses ────────────────────────────────────────────────────
    "EUR/GBP": {
        "yf_ticker": "EURGBP=X",
        "class": "Forex", "quote": "GBP",
        "is_crypto": False, "data_source": "yfinance",
    },
    "EUR/JPY": {
        "yf_ticker": "EURJPY=X",
        "class": "Forex", "quote": "JPY",
        "is_crypto": False, "data_source": "yfinance",
    },
    "GBP/JPY": {
        "yf_ticker": "GBPJPY=X",
        "class": "Forex", "quote": "JPY",
        "is_crypto": False, "data_source": "yfinance",
    },

    # ── Commodities — sourced from Yahoo Finance ───────────────────────────
    # GC=F  : Gold futures (front month, continuous)
    # SI=F  : Silver futures
    # CL=F  : WTI Crude Oil futures
    # NG=F  : Natural Gas futures
    # HG=F  : Copper futures
    "XAU/USD": {
        "yf_ticker": "GC=F",
        "class": "Commodity", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "XAG/USD": {
        "yf_ticker": "SI=F",
        "class": "Commodity", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "OIL/USD": {
        "yf_ticker": "CL=F",
        "class": "Commodity", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "GAS/USD": {
        "yf_ticker": "NG=F",
        "class": "Commodity", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
    "COPPER/USD": {
        "yf_ticker": "HG=F",
        "class": "Commodity", "quote": "USD",
        "is_crypto": False, "data_source": "yfinance",
    },
}

ALL_SYMBOLS: list[str]   = list(ASSET_UNIVERSE.keys())
ASSET_CLASSES: list[str] = ["Crypto", "Forex", "Commodity"]

TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
TF_LABELS  = {
    "5m": "5 Min", "15m": "15 Min",
    "1h": "1 Hour", "4h": "4 Hour", "1d": "Daily",
}

# yfinance interval/period map
# yfinance only provides intraday data for the past 60 days (1m/2m/5m/15m/30m/60m/90m)
# and up to 730 days for daily. We map dashboard timeframes accordingly.
_YF_INTERVAL: dict[str, str] = {
    "5m": "5m", "15m": "15m", "1h": "60m", "4h": "60m", "1d": "1d",
}
# For 4h we fetch 1h bars and resample to 4h ourselves (yfinance has no 4h interval)
_YF_PERIOD: dict[str, str] = {
    "5m": "5d", "15m": "20d", "1h": "60d", "4h": "60d", "1d": "2y",
}

# v4.1: Anchor model storage to the project folder (not the shell's cwd)
MODEL_DIR = Path(__file__).resolve().parent / ML_CFG.model_dir
MODEL_DIR.mkdir(exist_ok=True)

# ── PRICE FORMATTING ──────────────────────────────────────────────────────────

def _fmt_price(price: float, symbol: str) -> str:
    meta        = ASSET_UNIVERSE.get(symbol, {})
    asset_class = meta.get("class", "Crypto")
    quote       = meta.get("quote", "USDT")
    if asset_class == "Forex":
        return f"{price:,.3f}" if quote == "JPY" else f"{price:,.5f}"
    if asset_class == "Commodity":
        return f"${price:,.2f}"
    if quote == "BTC":
        return f"₿{price:,.8f}"
    if price >= 1_000:
        return f"${price:,.2f}"
    if price >= 1:
        return f"${price:,.4f}"
    return f"${price:,.6f}"

# ── PROXY CONFIG ──────────────────────────────────────────────────────────────

def _proxy_config() -> dict:
    import os
    proxy_url = None
    try:
        proxy_url = st.secrets["proxy"]["https"]
    except (KeyError, AttributeError, FileNotFoundError):
        pass
    if not proxy_url:
        proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy_url:
        return {"https": proxy_url, "http": proxy_url}
    return {}

# ── CCXT EXCHANGE FACTORY (crypto only) ───────────────────────────────────────

def _build_exchange(name: str):
    import ccxt
    proxies = _proxy_config()
    params: dict = {"enableRateLimit": True}
    if proxies:
        params["proxies"] = proxies
    cls = getattr(ccxt, name)
    return cls(params)


@st.cache_resource
def _get_exchange_for(symbol: str) -> tuple[object, str]:
    """Return (exchange_instance, exchange_name) for a crypto symbol."""
    import ccxt
    meta = ASSET_UNIVERSE.get(symbol)
    if meta is None:
        raise ValueError(f"Unknown symbol: {symbol}")
    preferred: dict[str, str] = meta.get("exchanges", {})
    errors: list[str] = []
    for exc_name, native_sym in preferred.items():
        try:
            exc = _build_exchange(exc_name)
            exc.load_markets()
            log.info("Symbol %s → exchange %s (%s)", symbol, exc_name, native_sym)
            return exc, exc_name
        except ccxt.AuthenticationError:
            return _build_exchange(exc_name), exc_name
        except Exception as exc_err:
            errors.append(f"{exc_name}: {exc_err}")
            log.warning(
                "Exchange %s unavailable for %s: %s", exc_name, symbol, exc_err,
            )
    raise RuntimeError(
        f"No ccxt exchange could serve '{symbol}'.\n" + "\n".join(errors)
    )


def _native_symbol(symbol: str, exc_name: str) -> str:
    return ASSET_UNIVERSE[symbol]["exchanges"].get(exc_name, symbol)

# ── YFINANCE FETCH (forex + commodities) ─────────────────────────────────────

def _fetch_yfinance(symbol: str, tf: str, limit: int) -> pd.DataFrame:
    """
    Download OHLCV from Yahoo Finance for Forex and Commodity symbols.

    Handles:
      • 4h timeframe by fetching 1h bars and resampling.
      • limit enforcement by tail-slicing the result.
      • Timezone stripping so the index is a plain DatetimeIndex (tz-naive),
        consistent with the ccxt path.
      • Zero-volume assets (forex has no meaningful volume in YF) — volume
        is set to a synthetic proxy (high - low) so downstream VP logic
        which divides by volume does not produce NaN/inf.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise RuntimeError(
            "yfinance is not installed. Run:  pip install yfinance"
        )

    meta      = ASSET_UNIVERSE[symbol]
    yf_ticker = meta["yf_ticker"]

    # For 4h we download 1h and resample
    fetch_interval = "60m" if tf == "4h" else _YF_INTERVAL.get(tf, "1h")
    fetch_period   = _YF_PERIOD.get(tf, "60d")

    ticker = yf.Ticker(yf_ticker)
    raw    = ticker.history(interval=fetch_interval, period=fetch_period)

    if raw.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for '{yf_ticker}' "
            f"(interval={fetch_interval}, period={fetch_period})."
        )

    # Normalise columns
    raw = raw.rename(columns={
        "Open": "open", "High": "high",
        "Low": "low",   "Close": "close", "Volume": "volume",
    })
    raw = raw[["open", "high", "low", "close", "volume"]].copy()

    # Strip timezone so the index matches the ccxt (UTC-naive) convention
    if raw.index.tz is not None:
        raw.index = raw.index.tz_convert("UTC").tz_localize(None)

    raw = raw.astype(float)

    # Resample 1h → 4h
    if tf == "4h":
        raw = (
            raw.resample("4h", closed="left", label="left").agg({
                "open":   "first",
                "high":   "max",
                "low":    "min",
                "close":  "last",
                "volume": "sum",
            })
            .dropna(subset=["open", "close"])
        )

    # Forex volume from YF is always 0; replace with a HL-spread proxy
    # so that volume-profile and order-flow calculations remain meaningful.
    zero_vol_mask = raw["volume"] == 0
    if zero_vol_mask.any():
        raw.loc[zero_vol_mask, "volume"] = (
            raw.loc[zero_vol_mask, "high"] - raw.loc[zero_vol_mask, "low"]
        ).clip(lower=1e-9)

    # Enforce the requested candle limit
    return raw.tail(limit).copy()

# ── UNIFIED FETCH ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=60, show_spinner=False)
def _fetch(symbol: str, tf: str, limit: int) -> pd.DataFrame:
    """
    Route to the correct data source based on ASSET_UNIVERSE metadata:
      • Crypto  → ccxt (KuCoin / OKX / Bybit / Binance fallback chain)
      • Forex   → yfinance
      • Commodity → yfinance
    """
    import ccxt

    meta        = ASSET_UNIVERSE.get(symbol, {})
    data_source = meta.get("data_source", "ccxt")

    # ── yfinance path ─────────────────────────────────────────────────────
    if data_source == "yfinance":
        return _fetch_yfinance(symbol, tf, limit)

    # ── ccxt path ─────────────────────────────────────────────────────────
    preferred: dict[str, str] = meta.get("exchanges", {})
    try:
        exc, exc_name = _get_exchange_for(symbol)
        native_sym    = _native_symbol(symbol, exc_name)
        raw           = exc.fetch_ohlcv(native_sym, tf, limit=limit)
        return _raw_to_df(raw)
    except ccxt.ExchangeNotAvailable as e:
        # v4.1: Always try the remaining exchanges instead of raising here
        log.warning("Primary exchange unavailable for %s: %s", symbol, e)

    # Fallback: try remaining ccxt exchanges directly
    errors: list[str] = []
    for exc_name, native_sym in preferred.items():
        try:
            exc = _build_exchange(exc_name)
            raw = exc.fetch_ohlcv(native_sym, tf, limit=limit)
            log.info("Fallback fetch for %s succeeded via %s", symbol, exc_name)
            return _raw_to_df(raw)
        except Exception as e:
            errors.append(f"{exc_name}: {e}")

    raise RuntimeError(
        f"Could not fetch {symbol}/{tf} from any exchange.\n"
        + "\n".join(errors)
    )


def _raw_to_df(raw: list) -> pd.DataFrame:
    df = pd.DataFrame(
        raw, columns=["ts", "open", "high", "low", "close", "volume"],
    )
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    df.set_index("ts", inplace=True)
    return df.astype(float)

# ── VALIDATION HELPERS ────────────────────────────────────────────────────────

def _is_valid(val) -> bool:
    if val is None:
        return False
    if isinstance(val, np.ndarray):
        val = val.item() if val.ndim == 0 else None
        if val is None:
            return False
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        try:
            return not (np.isnan(val) or np.isinf(val))
        except (TypeError, ValueError):
            return False
    return False


def _display_val(val):
    if not _is_valid(val):
        return "NaN"
    if isinstance(val, np.ndarray):
        val = val.item()
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, bool):
        return int(val)
    return round(float(val), 5)


def _count_valid(features):
    if not isinstance(features, dict):
        return 0
    return sum(1 for v in features.values() if _is_valid(v))

# ── SESSION STATE ─────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "trained_model":  None,
        "X_train_sample": None,
        "drift_report":   None,
        "last_features":  None,
        "training_log":   [],
        "paper_trades":   [],
        "pruned_features": None,
        "lob_feed":        None,
        "lob_feed_symbol": None,
        "incremental_vp":  None,
        "auto_executed":   {},
        "kronos_X_cache":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── ORDER FLOW ────────────────────────────────────────────────────────────────

def _compute_of(df, timeframe: str = "5m"):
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

# ── VOLUME PROFILE ────────────────────────────────────────────────────────────

def _compute_vp(df, bins=80, max_bars=None):
    # v4.1: One shared VP engine. Only the last `max_bars` bars are used,
    # the same window as build_feature_matrix / generate_labels / run_backtest.
    if max_bars is None:
        max_bars = ML_CFG.vp_window_bars
    return compute_vp(df, bins=bins, max_bars=max_bars)

# ── UI HELPERS ────────────────────────────────────────────────────────────────

def _score_color(s):
    if s >= 0.75:
        return "#16a34a"
    if s >= 0.60:
        return "#f59e0b"
    return "#dc2626"


def _score_badge(s):
    if s >= 0.75:
        label, cls = "HIGH", "badge-green"
    elif s >= 0.60:
        label, cls = "MED",  "badge-yellow"
    else:
        label, cls = "LOW",  "badge-red"
    return f"<span class='badge {cls}'>ML {label} {s:.0%}</span>"


def _score_bar(s):
    color = _score_color(s)
    pct   = int(s * 100)
    return (
        f"<div class='score-bar-outer'>"
        f"<div class='score-bar-inner' style='width:{pct}%;background:{color}'>"
        f"</div></div>"
        f"<span style='font-size:.72rem;color:#64748b'>{pct}/100</span>"
    )


def _tier_cls(t):
    return {
        "A+": "badge-darkgreen", "A": "badge-green",
        "B":  "badge-orange",    "C": "badge-gray",
        "BT": "badge-yellow",    "D": "badge-gray",
    }.get(t, "badge-gray")


def _action_css(a):
    return {
        "MONITOR": "drift-ok",    "RETRAIN": "drift-warn",
        "REFIT":   "drift-warn",  "PAUSE":   "drift-pause",
        "RETIRE":  "drift-critical",
    }.get(a, "drift-ok")


def _action_icon(a):
    return {
        "MONITOR": "✅", "RETRAIN": "🔄",
        "REFIT":   "🔨", "PAUSE":   "⏸️",
        "RETIRE":  "🚫",
    }.get(a, "❓")


def _load_saved_model(symbol, tf):
    for ext in (".joblib", ".pkl"):
        fname = MODEL_DIR / f"model_{symbol.replace('/', '_')}_{tf}{ext}"
        if fname.exists():
            try:
                return TrainedModel.load(str(fname))
            except Exception:
                pass
    return None

# ── SIGNAL GENERATOR ──────────────────────────────────────────────────────────

def _generate_signals(df, vp, price, atr):
    # v4.1: Same rule as training labels and backtest (ml_pipeline.generate_vp_signals).
    return generate_vp_signals(price, vp, atr)

# ── CHART RENDERERS ───────────────────────────────────────────────────────────

def _render_prob_landscape(df, vp, model, cfg, price, symbol, kronos_features=None):
    st.markdown("#### ML Probability at Key VP Levels")
    if model is None or not model.is_valid:
        st.info("No model.")
        return

    levels = [
        ("VAH", float(vp.get("vah", 0))),
        ("VAL", float(vp.get("val", 0))),
        ("POC", float(vp.get("poc", 0))),
    ]
    for h in list(vp.get("hvn", []))[:4]:
        levels.append(("HVN", float(h)))

    base_feat = engineer_features(df, vp, signal=None, cfg=cfg, kronos_features=kronos_features)
    poc       = float(vp.get("poc", price))
    vah       = float(vp.get("vah", price))
    val       = float(vp.get("val", price))
    va_width  = vah - val

    rows = []
    for ln, lp in levels:
        if lp <= 0:
            continue
        feat = dict(base_feat)
        feat["dist_poc_pct"]  = (lp - poc) / poc * 100 if poc else 0.0
        feat["dist_vah_pct"]  = (lp - vah) / vah * 100 if vah else 0.0
        feat["dist_val_pct"]  = (lp - val) / val * 100 if val else 0.0
        feat["in_value_area"] = float(min(val, vah) <= lp <= max(val, vah))
        feat["va_position"]   = (lp - val) / va_width if va_width > 0 else 0.5
        score = model.predict_proba(feat)
        rows.append({
            "Level":    f"{ln} {_fmt_price(lp, symbol)}",
            "Price":    lp,
            "ML Score": round(float(score), 3),
        })

    if not rows:
        return

    sc_df  = pd.DataFrame(rows).sort_values("Price")
    colors = [
        "#16a34a" if r["ML Score"] >= 0.65 else
        "#f59e0b" if r["ML Score"] >= 0.50 else
        "#dc2626"
        for _, r in sc_df.iterrows()
    ]
    fig = go.Figure(go.Bar(
        x=sc_df["Level"], y=sc_df["ML Score"],
        marker_color=colors,
        text=sc_df["ML Score"].apply(lambda v: f"{v:.0%}"),
        textposition="outside",
    ))
    fig.add_hline(
        y=float(cfg.min_ml_score), line_dash="dash", line_color="#dc2626",
        annotation_text=f"Min ({cfg.min_ml_score:.0%})",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT, height=280,
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        title="Signal Probability by VP Level",
    )
    st.plotly_chart(fig, use_container_width=True, key="prob_landscape")


def _render_wf_diagram(n_bars, cfg):
    # v4.1: Mirror purged_walk_forward_splits (embargo gap before every test block)
    _usable    = max(1, n_bars - cfg.min_train_bars - cfg.n_folds * cfg.embargo_bars)
    fold_size  = max(1, _usable // cfg.n_folds)
    seg_colors = {"Train": "#3b82f6", "Embargo": "#f59e0b", "Test": "#16a34a"}
    fig        = go.Figure()

    for k in range(cfg.n_folds):
        test_start = (cfg.min_train_bars + k * (fold_size + cfg.embargo_bars)
                      + cfg.embargo_bars)
        train_end  = test_start - cfg.embargo_bars
        test_end   = min(test_start + fold_size, n_bars)
        y          = k + 1
        show       = k == 0
        for (x0, x1), seg in [
            ((0, train_end),          "Train"),
            ((train_end, test_start), "Embargo"),
            ((test_start, test_end),  "Test"),
        ]:
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y, y], mode="lines",
                line=dict(color=seg_colors[seg], width=12),
                name=seg, showlegend=show,
            ))

    fig.add_vline(
        x=cfg.min_train_bars, line_dash="dash", line_color="#94a3b8",
        annotation_text="Evidence Boundary",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT, height=250,
        title=f"Walk-Forward ({cfg.n_folds} folds)",
        xaxis_title="Bar", yaxis_title="Fold",
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(1, cfg.n_folds + 1)),
            ticktext=[f"Fold {i}" for i in range(1, cfg.n_folds + 1)],
        ),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True, key="wf_diagram")

def _exec_service_config() -> tuple[str, str]:
    url = (os.environ.get("VPOFA_EXEC_URL") or "").strip().rstrip("/")
    token = (os.environ.get("VPOFA_EXEC_TOKEN") or "").strip()
    return url, token


def _send_to_exec_service(trade: dict) -> tuple[bool, str]:
    """Send a paper trade to the separate execution service (paper/testnet only)."""
    url, token = _exec_service_config()
    if not url or not token:
        return False, "VPOFA_EXEC_URL and VPOFA_EXEC_TOKEN are not set."
    payload = {
        "symbol": trade.get("symbol", ""),
        "side": "BUY" if trade.get("direction") == "LONG" else "SELL",
        "price": float(trade["entry"]),
        "stop": float(trade["stop"]),
        "take_profit": float(trade["tp1"]),
        "reference_price": float(trade["entry"]),
        "source": f"vpofa:{trade.get('level', '')} [{trade.get('tf', '')}]",
    }
    try:
        req = urllib.request.Request(
            url + "/orders", data=json.dumps(payload).encode("utf-8"), method="POST",
        )
        req.add_header("Content-Type", "application/json")
        req.add_header("X-Auth-Token", token)
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ok = bool(body.get("ok"))
        return ok, ("Order accepted by execution service." if ok
                    else str(body.get("reason", "rejected")))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            reason = body.get("reason", str(exc))
        except Exception:
            reason = str(exc)
        return False, f"Rejected: {reason}"
    except Exception as exc:
        return False, f"Execution service error: {exc}"


# ── KRONOS HELPERS (v4.3) ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _get_forecaster_cached(model_id, lookback, pred_len, sample_count, temperature, top_p):
    cfg = KronosConfig(
        model_id=model_id, lookback=int(lookback), pred_len=int(pred_len),
        sample_count=int(sample_count), temperature=float(temperature), top_p=float(top_p),
    )
    return KronosForecaster(cfg)


def _get_forecaster(cfg: MLConfig) -> KronosForecaster:
    return _get_forecaster_cached(
        cfg.kronos_model, cfg.kronos_lookback, cfg.kronos_pred_len,
        cfg.kronos_sample_count, cfg.kronos_temperature, cfg.kronos_top_p,
    )


def _kronos_cache_key(symbol, timeframe, df, cfg: MLConfig):
    # v4.3.1 (H5): content hash of the lookback OHLCV rows, not only length/time.
    if df is not None and len(df) > 0:
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        tail = df.tail(int(cfg.kronos_lookback))[cols].to_numpy(dtype=float).round(8)
        data_hash = hashlib.sha256(tail.tobytes()).hexdigest()
    else:
        data_hash = ""
    return [
        symbol, timeframe, len(df), str(df.index[-1]) if len(df) else "", data_hash,
        int(cfg.kronos_pred_len), int(cfg.kronos_lookback),
        cfg.kronos_model, int(cfg.kronos_sample_count),
        float(cfg.kronos_temperature), float(cfg.kronos_top_p),
        bool(cfg.kronos_use_features), bool(cfg.kronos_use_gate),
    ]


def _cached_kronos_matrix(symbol, timeframe, df, cfg: MLConfig):
    cache = st.session_state.get("kronos_X_cache") or {}
    if cache.get("key") == _kronos_cache_key(symbol, timeframe, df, cfg):
        return cache.get("X")
    return None


def _ensure_kronos_matrix(df, symbol, timeframe, cfg: MLConfig, forecaster: KronosForecaster):
    """Return causal Kronos feature rows for df, building and caching them once."""
    key = _kronos_cache_key(symbol, timeframe, df, cfg)
    cache = st.session_state.get("kronos_X_cache") or {}
    if cache.get("key") == key and cache.get("X") is not None:
        return cache["X"]
    prog = st.progress(0.0, text="Kronos historical forecasts: starting…")

    def _cb(done, total):
        try:
            prog.progress(
                min(1.0, done / max(1, total)),
                text=f"Kronos historical forecasts: {done}/{total} bars (cached after first run)",
            )
        except Exception:
            pass

    Xk = build_kronos_feature_matrix(
        df, forecaster, symbol=symbol, timeframe=timeframe,
        pred_len=cfg.kronos_pred_len, progress_cb=_cb,
    )
    try:
        prog.empty()
    except Exception:
        pass
    st.session_state["kronos_X_cache"] = {"key": key, "X": Xk}
    return Xk


# ── AUTH (v4.2) ───────────────────────────────────────────────────────────────

def _login_gate() -> Optional[str]:
    """Return the signed-in username, or show the setup / sign-in form."""
    init_db()
    if st.session_state.get("auth_user"):
        return st.session_state["auth_user"]

    if not list_users():
        st.markdown("## 🧠 VPOFA ML — First-run setup")
        st.caption(
            "No account exists yet. Create the owner account. "
            "The password is stored as a salted hash in data/vpofa.db."
        )
        with st.form("first_run_form"):
            u  = st.text_input("Owner username")
            p1 = st.text_input("Password (min 8 characters)", type="password")
            p2 = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create owner account", type="primary")
        if submitted:
            if p1 != p2:
                st.error("Passwords do not match.")
            else:
                try:
                    create_user(u, p1, role="owner")
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    name = u.strip().lower()
                    log_event(name, "user_created", "role=owner")
                    st.session_state["auth_user"] = name
                    st.rerun()
        return None

    st.markdown("## 🧠 VPOFA ML — Sign in")
    with st.form("login_form"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        ok, msg = verify_login(u, p)
        if ok:
            st.session_state["auth_user"] = u.strip().lower()
            st.rerun()
        else:
            st.error(msg)
    return None


def _load_user_state(user: str) -> None:
    """Load this user's saved paper trades and training runs once per login."""
    if st.session_state.get("state_user") == user:
        return
    st.session_state["paper_trades"] = list_paper_trades(user)
    st.session_state["training_log"] = list_training_runs(user)
    st.session_state["auto_executed"] = {}
    st.session_state["kronos_X_cache"] = None
    st.session_state["state_user"]   = user


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    user = _login_gate()
    if not user:
        return
    _load_user_state(user)

    # ── SIDEBAR ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"## 🧠 VPOFA ML v{MODEL_VERSION}")
        st.caption(f"Signed in as **{user}**")
        if st.button("🚪 Sign out", use_container_width=True, key="signout_btn"):
            for k in ("auth_user", "state_user", "trained_model", "X_train_sample",
                      "drift_report", "lob_feed", "lob_feed_symbol"):
                st.session_state[k] = None
            st.session_state["paper_trades"] = []
            st.session_state["training_log"] = []
            st.rerun()
        st.divider()

        st.markdown("**Asset Universe**")
        selected_class = st.selectbox(
            "Asset Class", ["All"] + ASSET_CLASSES, index=0,
        )
        if selected_class == "All":
            visible_symbols = ALL_SYMBOLS
        else:
            visible_symbols = [
                s for s, m in ASSET_UNIVERSE.items()
                if m["class"] == selected_class
            ]

        def _sym_label(s: str) -> str:
            m = ASSET_UNIVERSE[s]
            return f"{s}  [{m['class']}]"

        symbol = st.selectbox(
            "Symbol", visible_symbols, format_func=_sym_label,
        )

        _cls       = ASSET_UNIVERSE[symbol]["class"]
        _src       = ASSET_UNIVERSE[symbol]["data_source"]
        _cls_badge = {
            "Crypto":    "badge-blue",
            "Forex":     "badge-green",
            "Commodity": "badge-orange",
        }.get(_cls, "badge-gray")
        _src_badge = "badge-purple" if _src == "yfinance" else "badge-gray"
        st.markdown(
            f"<span class='badge {_cls_badge}'>{_cls}</span> "
            f"<span class='badge {_src_badge}'>{_src}</span> "
            f"<span style='font-size:.8rem;color:#64748b'>"
            f"Quote: {ASSET_UNIVERSE[symbol]['quote']}</span>",
            unsafe_allow_html=True,
        )

        timeframe = st.selectbox(
            "Timeframe", TIMEFRAMES, index=2,
            format_func=lambda x: TF_LABELS[x] + f" ({x})",
        )
        limit = st.slider("Candle History", 200, 800, 600, 50)
        st.divider()

        st.markdown("**ML Settings**")
        min_ml_score  = st.slider(
            "Min ML Score", 0.40, 0.85, ML_CFG.min_ml_score, 0.05,
        )
        label_horizon = st.slider(
            "Label Horizon", 3, 30, ML_CFG.label_horizon, 1,
        )
        n_folds_val  = st.slider("CV Folds", 3, 8, ML_CFG.n_folds, 1)
        commission_bps = st.slider(
            "Commission per side (bps)", 0, 50,
            int(round(ML_CFG.backtest_commission * 10000)), 1,
            help="v4.3: Shared by labels, backtest, Kronos evaluation and the decision gate.",
        )
        cost_slip_bps = st.slider(
            "Slippage per side (bps)", 0, 50,
            int(ML_CFG.backtest_slippage_bps), 1,
            help="v4.3: Shared by labels, backtest, Kronos evaluation and the decision gate.",
        )
        use_smoothed_atr = st.checkbox(
            "Smoothed ATR (10-period)", value=True,
            help="v4.0: Use SMA smoothed ATR for stops/targets",
        )
        use_kelly              = st.checkbox("🎲 Kelly Sizing", value=False)
        use_adaptive_threshold = st.checkbox(
            "🎛️ Adaptive Threshold", value=False,
            help="v4.0: Adjust min_ml_score based on recent win rate",
        )
        use_ensemble = st.checkbox(
            "🤖 Ensemble (CB+XGB)", value=False,
            help="v4.0: Train CatBoost+XGBoost ensemble",
        )
        use_autoencoder = st.checkbox(
            "🧬 Autoencoder", value=False,
            help="v4.0: Compress features with PyTorch AE",
        )
        use_regime_models = st.checkbox(
            "🌦️ Regime Sub-Models", value=False,
            help="v4.0: Train separate models per regime",
        )
        use_online_learning = st.checkbox(
            "⚡ Online Learning", value=False,
            help="v4.0: Incremental refit on drift",
        )

        # v4.3: Kronos foundation-model forecast
        st.markdown("**Kronos Forecast (v4.3)**")
        _k_avail, _k_reason = kronos_availability()
        if not _k_avail:
            st.caption(f"Kronos unavailable: {_k_reason[:160]}")
        use_kronos = st.checkbox(
            "🔮 Enable Kronos forecast", value=False, disabled=not _k_avail,
            help=("Run Kronos on past bars only. Its forecast becomes ML features "
                  "and a decision gate (LONG / SHORT / NO-TRADE). Kronos is probabilistic; "
                  "no profit is claimed."),
        )
        kronos_model_id = ML_CFG.kronos_model
        kronos_lookback = ML_CFG.kronos_lookback
        kronos_samples = ML_CFG.kronos_sample_count
        kronos_require = ML_CFG.kronos_required
        kronos_use_features = ML_CFG.kronos_use_features
        kronos_use_gate = ML_CFG.kronos_use_gate
        if use_kronos:
            kronos_model_id = st.selectbox(
                "Kronos model", list(KRONOS_MODELS.keys()), index=0,
                format_func=lambda m: (
                    f"{m.split('/')[-1]} ({KRONOS_MODELS[m]['params']}, ctx {KRONOS_MODELS[m]['max_context']})"
                ),
            )
            _k_spec = kronos_model_spec(kronos_model_id)
            _k_max_ctx = int(_k_spec["max_context"])
            kronos_lookback = st.slider(
                "Kronos lookback (bars)", 64, _k_max_ctx,
                min(400, _k_max_ctx), 32,
                help="Bars given to Kronos. Only past bars are used.",
            )
            kronos_samples = st.selectbox(
                "Kronos sampled paths", [8, 16, 32], index=0,
                format_func=lambda n: f"{n} paths (~{0.7 * n:.1f} s per bar on 2 CPU cores)",
                help=("v4.3.1: fewer than 8 paths give no usable direction share. "
                      "8+ paths are slower but the path share means something."),
            )
            kronos_use_features = st.checkbox(
                "Use Kronos forecast as ML features", value=True,
                help="Arm C/D: add the 12 Kronos columns to the LightGBM matrix.",
            )
            kronos_use_gate = st.checkbox(
                "Use Kronos gate in decisions", value=True,
                help="Arm B/D: apply the Kronos gate in the shared decision rule.",
            )
            kronos_require = st.checkbox(
                "Require Kronos agreement", value=True,
                help="When on, a missing forecast blocks trading (NO_TRADE).",
            )
        _auto_ok = auto_execute_enabled()
        st.error(
            "Auto-execute is TESTNET/PAPER ONLY. It has no live-money mode. "
            "Protective orders exist only on the testnet path and are not yet "
            "tested on a real exchange. Test on testnet first. Never use live keys."
        )
        auto_execute = st.checkbox(
            "🚀 Auto-execute approved decisions", value=False, disabled=not _auto_ok,
            help=("Send approved LONG/SHORT decisions to the execution service "
                  "(paper/testnet only). Needs VPOFA_AUTO_EXECUTE=YES, "
                  "VPOFA_EXEC_URL and VPOFA_EXEC_TOKEN."),
        )
        if not _auto_ok:
            st.caption("Auto-execute off: set VPOFA_AUTO_EXECUTE=YES, VPOFA_EXEC_URL and VPOFA_EXEC_TOKEN.")

        _is_crypto_asset = ASSET_UNIVERSE[symbol].get("is_crypto", False)
        use_real_lob     = st.checkbox(
            "📡 Real LOB WebSocket", value=False,
            disabled=not _is_crypto_asset,
            help=(
                "v4.0: Binance L2 depth feed (crypto only)"
                if _is_crypto_asset
                else "LOB feed not available for Forex / Commodity"
            ),
        )
        st.divider()

        # Data source status
        st.markdown("**Data Source**")
        if _src == "yfinance":
            yf_tick = ASSET_UNIVERSE[symbol].get("yf_ticker", "?")
            st.markdown(
                f"<span class='badge badge-purple'>✅ yfinance</span> "
                f"<span style='font-size:.8rem;color:#64748b'>{yf_tick}</span>",
                unsafe_allow_html=True,
            )
        else:
            try:
                _, exc_name = _get_exchange_for(symbol)
                st.markdown(
                    f"<span class='badge badge-green'>"
                    f"✅ {exc_name.upper()}</span>",
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.markdown(
                    "<span class='badge badge-red'>❌ No exchange</span>",
                    unsafe_allow_html=True,
                )
                st.caption(str(e)[:120])
        st.divider()

        ml_cfg = MLConfig(
            min_ml_score=min_ml_score,
            label_horizon=label_horizon,
            n_folds=n_folds_val,
            backtest_commission=commission_bps / 10000,
            backtest_slippage_bps=cost_slip_bps,
            use_smoothed_atr=use_smoothed_atr,
            use_kelly=use_kelly,
            kelly_min_trades=20,
            use_adaptive_threshold=use_adaptive_threshold,
            use_ensemble=use_ensemble,
            use_autoencoder=use_autoencoder,
            use_regime_models=use_regime_models,
            use_online_learning=use_online_learning,
            use_real_lob=use_real_lob,
            use_kronos=use_kronos,
            kronos_use_features=kronos_use_features,
            kronos_use_gate=kronos_use_gate,
            kronos_model=kronos_model_id,
            kronos_lookback=kronos_lookback,
            kronos_pred_len=max(1, int(label_horizon)),
            kronos_sample_count=kronos_samples,
            kronos_required=kronos_require,
        )

        # v4.1: Never reuse a model trained for another symbol/timeframe
        _tm = st.session_state["trained_model"]
        if _tm is not None and (
            getattr(_tm, "symbol", None) != symbol
            or getattr(_tm, "timeframe", None) != timeframe
        ):
            st.session_state["trained_model"] = None
            st.session_state["X_train_sample"] = None
            st.session_state["drift_report"] = None
            _tm = None

        if st.session_state["trained_model"] is None:
            saved = _load_saved_model(symbol, timeframe)
            if saved:
                st.session_state["trained_model"] = saved
                st.success(f"Loaded model ({saved.train_date})")

        sb_model = st.session_state["trained_model"]
        if sb_model and sb_model.is_valid:
            ens_badge = (
                " <span class='badge badge-purple'>ENSEMBLE</span>"
                if sb_model.ensemble_models else ""
            )
            st.markdown(
                f"<span class='badge badge-green'>Model loaded</span> "
                f"<span class='badge badge-gray'>"
                f"{sb_model.avg_accuracy:.2f}/{sb_model.avg_ic:.3f}IC"
                f"</span>{ens_badge}",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<span class='badge badge-orange'>No model</span>",
                unsafe_allow_html=True,
            )
        st.divider()

        st.markdown("**Dependencies**")
        deps = check_dependencies()
        for pkg, ok in deps.items():
            icon  = "✅" if ok else "❌"
            color = "green" if ok else "red"
            st.markdown(
                f"<span style='color:{color}'>{icon} {pkg}</span>",
                unsafe_allow_html=True,
            )
        st.divider()

        if st.button("🔄 Refresh Data", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption(datetime.now(timezone.utc).strftime("%H:%M:%S UTC"))
        st.caption("Simulation and decision support only. No live orders are sent.")

    # ── HEADER ────────────────────────────────────────────────────────────
    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown(
            f"<div class='ml-header'>VPOFA ML v{MODEL_VERSION} — "
            f"Adaptive Signal Intelligence</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='ml-sub'>Crypto · Forex · Commodities · "
            f"Smoothed ATR · Ensemble · Regime · Backtester · "
            f"{symbol} {TF_LABELS[timeframe]}</div>",
            unsafe_allow_html=True,
        )

    # ── DATA ──────────────────────────────────────────────────────────────
    with st.spinner("Fetching market data…"):
        try:
            df_raw = _fetch(symbol, timeframe, limit)
            df_all = _compute_of(df_raw, timeframe=timeframe)
            # v4.3.1 (H5): never trade or forecast on an open candle.
            df, _open_dropped = drop_open_candle(df_all, timeframe)
            if _open_dropped:
                st.warning(
                    "The last candle is still open. It is dropped: the dashboard "
                    "and Kronos use the last closed candle only."
                )
            vp     = _compute_vp(df, max_bars=ml_cfg.vp_window_bars)
        except Exception as exc:
            err_str = str(exc)
            if "451" in err_str or "restricted location" in err_str.lower():
                st.error(
                    "🌍 **Geo-restriction detected.**\n\n"
                    "Options:\n"
                    "1. Set a proxy in `.streamlit/secrets.toml`:\n"
                    "   ```toml\n"
                    "   [proxy]\n"
                    "   https = \"http://user:pass@host:port\"\n"
                    "   ```\n"
                    "2. Set the `HTTPS_PROXY` environment variable.\n"
                    "3. Run from an unrestricted network."
                )
            elif "yfinance is not installed" in err_str:
                st.error(
                    "📦 **yfinance not installed.**\n\n"
                    "Run:  `pip install yfinance`"
                )
            else:
                st.error(f"Data error: {exc}")
            return

    if df.empty or not vp:
        st.error("Insufficient data.")
        return

    # ── KRONOS FORECAST (v4.3) — past bars only, cached per bar ────────────
    kronos_fc         = None
    kronos_err        = ""
    kronos_forecaster = None
    if use_kronos:
        try:
            kronos_forecaster = _get_forecaster(ml_cfg)
            if kronos_forecaster.available:
                with st.spinner("Running Kronos forecast…"):
                    kronos_fc = kronos_forecaster.forecast(
                        df, symbol=symbol, timeframe=timeframe,
                        pred_len=ml_cfg.kronos_pred_len,
                    )
            else:
                kronos_err = kronos_forecaster.unavailable_reason()
        except Exception as exc:
            kronos_err = str(exc)
            log.warning("Kronos forecast failed: %s", exc)
    kronos_features = kronos_fc.features if kronos_fc is not None else None
    if kronos_fc is not None:
        try:
            add_kronos_forecast(forecast_to_record(kronos_fc, symbol, timeframe))
            refresh_forecast_evaluations(df, symbol, timeframe)
        except Exception as exc:
            log.debug("Kronos forecast record failed: %s", exc)
    elif use_kronos and kronos_err:
        st.warning(f"Kronos forecast unavailable: {kronos_err}")

    cur     = df.iloc[-1]
    price   = float(cur["close"])
    atr_col = "atr_smoothed" if use_smoothed_atr else "atr"
    atr_val = float(cur[atr_col]) if atr_col in cur.index else 0.0

    # ── LOB FEED (crypto only) ─────────────────────────────────────────────
    lob_feed = None
    if use_real_lob and _is_crypto_asset:
        existing_feed   = st.session_state.get("lob_feed")
        existing_symbol = st.session_state.get("lob_feed_symbol")
        if existing_feed is not None and existing_symbol != symbol:
            try:
                existing_feed.stop()
            except Exception as e:
                log.debug("LOB feed stop error: %s", e)
            st.session_state["lob_feed"] = None
            existing_feed = None
        if existing_feed is None:
            import atexit
            feed = BinanceLOBFeed(symbol, depth=ml_cfg.lob_depth_levels)
            feed.start()
            st.session_state["lob_feed"]        = feed
            st.session_state["lob_feed_symbol"] = symbol
            atexit.register(feed.stop)
            lob_feed = feed
        else:
            lob_feed = existing_feed
    else:
        existing_feed = st.session_state.get("lob_feed")
        if existing_feed is not None:
            try:
                existing_feed.stop()
            except Exception:
                pass
            st.session_state["lob_feed"]        = None
            st.session_state["lob_feed_symbol"] = None

    raw_feat         = engineer_features(
        df, vp, signal=None, cfg=ml_cfg, lob_feed=lob_feed,
        kronos_features=kronos_features,
    )
    current_features = raw_feat if isinstance(raw_feat, dict) else {}
    st.session_state["last_features"] = current_features

    # ── KPIs ──────────────────────────────────────────────────────────────
    active_model = st.session_state["trained_model"]
    regime       = detect_regime(df)

    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Price",   _fmt_price(price, symbol))
    k2.metric("POC",     _fmt_price(float(vp.get("poc", 0)), symbol))
    k3.metric(
        "VAH/VAL",
        f"{_fmt_price(float(vp.get('vah', 0)), symbol)} / "
        f"{_fmt_price(float(vp.get('val', 0)), symbol)}",
    )
    k4.metric(
        "ATR", _fmt_price(atr_val, symbol),
        "Smoothed" if use_smoothed_atr else "Raw",
    )
    k5.metric("Regime",   regime, "v4.0")
    k6.metric("Features", _count_valid(current_features))

    if active_model and active_model.is_valid:
        live_score = float(active_model.predict_proba(current_features))
        k7.metric(
            "ML Score", f"{live_score:.1%}",
            "↑ Bull"   if live_score > 0.55 else
            "↓ Bear"   if live_score < 0.45 else "→ Neutral",
        )
    else:
        k7.metric("ML Score", "N/A")

    st.divider()

    # ── TABS ──────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "🎯 Live", "🔬 Features", "🏋️ Training",
        "📊 Evaluation", "🌟 Importance", "🚦 Monitor",
        "📝 Paper", "📉 Backtest", "📚 Log", "🔮 Kronos",
    ])

    # ── TAB 1: LIVE SIGNALS ───────────────────────────────────────────────
    with tabs[0]:
        st.markdown("### Live Scanner + ML Filter")
        tab_model   = st.session_state["trained_model"]
        raw_signals = _generate_signals(df, vp, price, atr_val)

        current_min_score = ml_cfg.min_ml_score
        if use_adaptive_threshold and tab_model and tab_model.is_valid:
            closed_trades = [
                t for t in st.session_state.get("paper_trades", [])
                if t.get("outcome") in ("TP Hit", "SL Hit")
            ]
            current_min_score = compute_adaptive_threshold(closed_trades, ml_cfg)
            st.caption(
                f"Adaptive min_ml_score: {current_min_score:.2f} "
                f"(base: {ml_cfg.min_ml_score})"
            )
            ml_cfg = _dc.replace(ml_cfg, min_ml_score=current_min_score)

        price_data = {symbol: df["close"]}
        decisions = build_decisions(
            raw_signals, df, vp, tab_model, ml_cfg,
            kronos_forecast=kronos_fc, symbol=symbol, timeframe=timeframe,
            lob_feed=lob_feed, price_data=price_data,
        )

        if use_kronos and kronos_fc is not None:
            _kf = kronos_fc.features
            _rets = kronos_fc.sample_returns_pct or []
            _npaths = len(_rets)
            _nup = sum(1 for r in _rets if r > 0)
            _up = float(_kf.get("kronos_up_prob", float("nan")))
            if np.isfinite(_up) and _npaths >= MIN_SAMPLES_FOR_PROB:
                _lo, _hi = wilson_interval(_nup, _npaths)
                _share_txt = f"{_up:.0%}"
                _share_delta = f"95% CI {_lo:.0%}–{_hi:.0%} (n={_npaths})"
            else:
                _share_txt = "N/A"
                _share_delta = f"needs {MIN_SAMPLES_FOR_PROB}+ paths"
            _k1, _k2, _k3, _k4, _k5 = st.columns(5)
            _k1.metric("Kronos exp. return", f"{float(_kf.get('kronos_exp_ret_pct', float('nan'))):+.2f}%",
                       f"{ml_cfg.kronos_pred_len} bars")
            _k2.metric("Up path share", _share_txt, _share_delta,
                       help="Share of sampled paths with a positive horizon return. Not a calibrated probability.")
            _k3.metric("Forecast width", f"{float(_kf.get('kronos_uncertainty_pct', float('nan'))):.2f}%",
                       help="Path width (max of path volatility and path dispersion), not an error bar.")
            _k4.metric("Edge", f"{float(_kf.get('kronos_edge', float('nan'))):+.2f}")
            _k5.metric("Forecast range", f"{float(_kf.get('kronos_range_pct', float('nan'))):.2f}%")
            _cal = load_calibration()
            _cal_txt = (
                f"Calibration map v{_cal.get('version')} (n={_cal.get('n')}) is applied in the gate."
                if _cal else
                f"No calibration map yet: the path share is NOT a calibrated probability. "
                f"A map is fitted after {CALIBRATION_MIN_N}+ evaluated forecasts."
            )
            st.caption(
                f"Kronos {kronos_fc.model.split('/')[-1]} forecast ({'cached' if kronos_fc.from_cache else 'new'}, "
                f"as of {pd.Timestamp(kronos_fc.asof)}, {_npaths} sampled paths). {_cal_txt} "
                f"Probabilistic forecast — not a promise of future prices."
            )

        if decisions and decisions[0].get("portfolio_risk_breached"):
            st.warning(
                f"⚠️ Portfolio risk limit breached! "
                f"Total risk: {decisions[0].get('total_risk_pct', 0.0):.2f}%. Sizes reduced."
            )

        # v4.3: automatic execution of approved decisions (paper/testnet only)
        if auto_execute and auto_execute_enabled():
            _done = st.session_state.setdefault("auto_executed", {})
            for _d in decisions:
                if _d.get("approved") and _d.get("action") in ("LONG", "SHORT"):
                    _key = decision_key(_d)
                    if _key in _done:
                        continue
                    _ok, _msg = send_decision_to_execution(_d, reference_price=price)
                    _done[_key] = {"ok": _ok, "msg": _msg, "time": _now_str()}
                    log_event(user, "auto_execute", f"{_key} ok={_ok} {_msg[:200]}")
                    if _ok:
                        st.success(f"Auto-executed {_d['action']} {symbol}: {_msg}")
                    else:
                        st.error(f"Auto-execute rejected {_d['action']} {symbol}: {_msg}")
            if len(_done) > 500:
                for _k in list(_done.keys())[:-300]:
                    _done.pop(_k, None)

        if not decisions:
            st.markdown(
                "<div class='signal-ml sig-neutral'>"
                "<b>No signals at current price</b></div>",
                unsafe_allow_html=True,
            )
        else:
            _exec_url, _exec_tok = _exec_service_config()
            for idx, d in enumerate(decisions):
                action = d.get("action", "NO_TRADE")
                approved = bool(d.get("approved"))
                ml_s = float(d.get("ml_score") or 0.0)
                ml_sz = float(d.get("size_mult") or 0.0)
                if approved and action == "LONG":
                    card_css, badge_cls = "sig-high", "badge-green"
                elif approved and action == "SHORT":
                    card_css, badge_cls = "sig-low", "badge-red"
                else:
                    card_css, badge_cls = "sig-neutral", "badge-gray"
                reasons_html = "<br>".join(
                    f"• {r}" for r in (d.get("reasons") or [])
                )
                candidate = d.get("candidate_direction") or "—"
                lines = (
                    f"<b>Decision: {action}</b> "
                    f"<span class='badge {badge_cls}'>{'APPROVED' if approved else 'NO TRADE'}</span> "
                    f"<span class='badge badge-gray'>Candidate {candidate}</span> "
                )
                if d.get("entry"):
                    lines += (
                        f"<br>Entry {_fmt_price(float(d['entry']), symbol)} | "
                        f"Stop {_fmt_price(float(d['stop']), symbol)} | "
                        f"TP {_fmt_price(float(d['tp1']), symbol)} | "
                        f"R:R {float(d.get('rr') or 0):.1f}× | "
                        f"ML {ml_s:.0%} | Size {ml_sz:.0%}"
                    )
                kd = d.get("kronos") or {}
                if kd.get("available"):
                    _kd_up_raw = kd.get("up_prob")
                    _kd_up_txt = "N/A" if _kd_up_raw is None else format(float(_kd_up_raw), ".0%")
                    lines += (
                        f"<br><span style='font-size:.82rem'>Kronos: "
                        f"exp {float(kd.get('exp_ret_pct') or 0):+.2f}% | "
                        f"share {_kd_up_txt} | "
                        f"width {float(kd.get('uncertainty_pct') or 0):.2f}% | "
                        f"edge {float(kd.get('edge') or 0):+.2f}</span>"
                    )
                sr_html = (
                    f"<br><span style='font-size:.82rem;color:#475569'>{reasons_html}</span>"
                    if reasons_html else ""
                )
                st.markdown(
                    f"<div class='signal-ml {card_css}'>{lines}{sr_html}</div>",
                    unsafe_allow_html=True,
                )
                if approved and action in ("LONG", "SHORT"):
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button(
                            "📝 Log Paper Trade",
                            key=f"pt_{idx}_{d.get('level', '')}_{action}",
                        ):
                            trade = {
                                "timestamp": _now_str(),
                                "symbol":    symbol,
                                "tf":        timeframe,
                                "direction": action,
                                "entry":     d["entry"],
                                "stop":      d["stop"],
                                "tp1":       d["tp1"],
                                "rr":        d.get("rr", 0),
                                "ml_score":  ml_s,
                                "ml_size":   ml_sz,
                                "tier":      d.get("tier", "B"),
                                "level":     d.get("level", ""),
                                "outcome":   "OPEN",
                                "pnl_pct":   None,
                                "regime":    regime,
                            }
                            # v4.2: Save to SQLite so trades survive a page reload.
                            try:
                                trade["id"] = add_paper_trade(user, trade)
                            except Exception as exc:
                                log.warning("Could not save paper trade: %s", exc)
                            st.session_state["paper_trades"].append(trade)
                            log_event(user, "paper_trade_logged",
                                      f"{symbol} {timeframe} {trade['direction']} entry={trade['entry']}")
                            st.success("Paper trade logged!")
                    if _exec_url and _exec_tok:
                        with b2:
                            if st.button(
                                "🚀 Send to execution service",
                                key=f"exec_dec_{idx}_{d.get('level', '')}_{action}",
                            ):
                                ok, msg = send_decision_to_execution(
                                    d, url=_exec_url, token=_exec_tok, reference_price=price,
                                )
                                if ok:
                                    st.success(msg)
                                    log_event(user, "exec_order_sent",
                                              f"{symbol} {action} size={ml_sz}")
                                else:
                                    st.error(msg)

        _dm = decision_metrics(decisions)
        with st.expander("Decision metrics (this bar)"):
            st.json({"approved": _dm["approved"], "long": _dm["long"],
                     "short": _dm["short"], "no_trade": _dm["no_trade"]})
            if _dm["reject_reasons"]:
                st.dataframe(
                    pd.DataFrame([{"reason": k, "count": v}
                                  for k, v in _dm["reject_reasons"].items()]),
                    hide_index=True, use_container_width=True,
                )

        _render_prob_landscape(df, vp, tab_model, ml_cfg, price, symbol,
                               kronos_features=kronos_features)

    # ── TAB 2: FEATURES ───────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Feature Engineering — Current Bar")
        st.markdown("#### Feature group coverage (available / missing / constant)")
        _rep_km = _cached_kronos_matrix(symbol, timeframe, df, ml_cfg) if use_kronos else None
        try:
            _X_rep = build_feature_matrix(df, None, ml_cfg, kronos_df=_rep_km)
            _rep = feature_group_report(_X_rep)
            if _rep:
                st.dataframe(pd.DataFrame(_rep), hide_index=True, use_container_width=True)
                st.caption("Missing groups stay NaN in the matrix; they are not filled with zeros.")
        except Exception as _exc:
            st.caption(f"Group report unavailable: {_exc}")
        feat_dict = st.session_state.get("last_features")
        if feat_dict:
            for group_name, feat_list in FEATURE_GROUPS.items():
                if not feat_list:
                    continue
                with st.expander(
                    f"**{group_name.replace('_', ' ').title()}** ({len(feat_list)})",
                ):
                    rows = [
                        {
                            "Feature": f,
                            "Value":   _display_val(feat_dict.get(f, np.nan)),
                            "Status":  "✅" if _is_valid(feat_dict.get(f)) else "⚠️",
                        }
                        for f in feat_list
                    ]
                    st.dataframe(
                        pd.DataFrame(rows), hide_index=True,
                        use_container_width=True,
                        height=min(250, len(rows) * 36 + 40),
                    )

    # ── TAB 3: TRAINING ───────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Model Training — Walk-Forward CV")
        c1, c2 = st.columns([2, 1])
        with c1:
            use_optuna    = st.checkbox("🔬 Optuna HPO", value=False)
            optuna_trials = st.slider(
                "Optuna Trials", 10, 100, 30, 5, disabled=not use_optuna,
            )
            ltype = st.selectbox(
                "Label Type", ["tp_hit", "soft", "three_class", "return"],
            )
            use_shap_prune = st.checkbox("✂️ SHAP Pruning", value=False)
            use_meta       = st.checkbox("🏷️ Meta-Labeling", value=False)
        with c2:
            st.metric("Candle count", len(df))
            st.metric("Features",     len(ALL_FEATURES))
            st.metric(
                "Round-trip cost",
                f"{round_trip_cost_pct(ml_cfg):.2f}%",
                help="Commission + slippage on both legs; shared by labels, backtest and gate.",
            )
            st.metric("Smoothed ATR", "ON" if use_smoothed_atr else "OFF")

        if st.button(
            "▶ Run Walk-Forward Training",
            type="primary", use_container_width=True,
        ):
            deps_check = check_dependencies()
            missing    = [
                k for k, ok in deps_check.items()
                if not ok and k in ("lightgbm", "sklearn")
            ]
            if missing:
                st.error(f"Missing: {missing}")
                st.stop()

            kronos_X_train = None
            if use_kronos and kronos_use_features:
                if kronos_forecaster is None or not kronos_forecaster.available:
                    st.error("Kronos is enabled but not available. Disable it or fix the engine.")
                    st.stop()
                with st.spinner("Building Kronos forecast features (cached, may take minutes)…"):
                    kronos_X_train = _ensure_kronos_matrix(
                        df, symbol, timeframe, ml_cfg, kronos_forecaster,
                    )
                _missing_k = [c for c in KRONOS_FEATURES if c not in kronos_X_train.columns]
                if (kronos_X_train.empty or _missing_k
                        or kronos_X_train[KRONOS_FEATURES].isna().all().all()):
                    # v4.3.1 (H7): fail closed. No silent training without Kronos data.
                    st.error(
                        "Kronos feature matrix is empty or incomplete. "
                        "Training stopped (fail closed). Fix the Kronos engine or disable Kronos features."
                    )
                    st.stop()
            elif use_kronos:
                st.caption("Kronos gate-only mode (arm B): training does not use Kronos columns.")
            with st.spinner("Building feature matrix…"):
                X = build_feature_matrix(df, vp, ml_cfg, kronos_df=kronos_X_train)
            if X.empty:
                st.error("Empty matrix.")
                st.stop()

            feature_subset = None
            if use_shap_prune and st.session_state["trained_model"]:
                # v4.1: Never use `DataFrame or ...` (raises ValueError)
                X_samp = st.session_state.get("X_train_sample")
                if X_samp is None or (hasattr(X_samp, "empty") and X_samp.empty):
                    X_samp = X.tail(300)
                with st.spinner("SHAP pruning…"):
                    feature_subset = shap_prune_features(
                        st.session_state["trained_model"], X_samp,
                    )

            train_cfg = MLConfig(
                label_type=ltype,
                use_optuna=use_optuna,
                optuna_trials=optuna_trials,
                use_meta_labeling=use_meta,
                backtest_commission=ml_cfg.backtest_commission,
                backtest_slippage_bps=ml_cfg.backtest_slippage_bps,
                use_smoothed_atr=use_smoothed_atr,
                use_ensemble=use_ensemble,
                use_autoencoder=use_autoencoder,
                                use_regime_models=use_regime_models,
                use_online_learning=use_online_learning,
                use_kronos=use_kronos,
                kronos_use_features=kronos_use_features,
                kronos_use_gate=kronos_use_gate,
                kronos_model=ml_cfg.kronos_model,
                kronos_lookback=ml_cfg.kronos_lookback,
                kronos_pred_len=ml_cfg.kronos_pred_len,
                kronos_sample_count=ml_cfg.kronos_sample_count,
                kronos_required=ml_cfg.kronos_required,
            )

            with st.spinner("Generating labels…"):
                # v4.1: Labels use the full history for the rolling VP, then align.
                y_labels = generate_labels(df, train_cfg).reindex(X.index)

            with st.spinner("Training…"):
                trained = train_model(
                    X, y_labels, symbol, timeframe, train_cfg,
                    feature_subset=feature_subset,
                    close_prices=df["close"],   # v4.1: real prices for regime labels
                )

            if trained.is_valid:
                st.session_state["trained_model"]  = trained
                st.session_state["X_train_sample"] = X.tail(300).copy()
                st.session_state["drift_report"]   = None
                trained.save(str(MODEL_DIR))
                # v4.2: Record the run in the Research Log and save it.
                run_entry = {
                    "timestamp": _now_str(),
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "label_type": ltype,
                    "folds": len(trained.fold_results),
                    "features": len(trained.feature_names),
                    "accuracy": round(float(trained.avg_accuracy), 4),
                    "ic": round(float(trained.avg_ic), 4),
                }
                try:
                    run_entry["id"] = add_training_run(user, run_entry)
                except Exception as exc:
                    log.warning("Could not save training run: %s", exc)
                st.session_state["training_log"].append(run_entry)
                log_event(user, "training_run",
                          f"{symbol} {timeframe} acc={run_entry['accuracy']} ic={run_entry['ic']}")
                ens_info = (
                    f" + Ensemble({list(trained.ensemble_models.keys())})"
                    if trained.ensemble_models else ""
                )
                st.success(
                    f"✅ Done! acc={trained.avg_accuracy:.3f} | "
                    f"ic={trained.avg_ic:.4f}{ens_info}"
                )
            else:
                st.error(
                    f"Training failed: {getattr(trained, 'error', '') or 'unknown reason'}"
                )

        _render_wf_diagram(len(df), ml_cfg)

    # ── TAB 4: EVALUATION ─────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("### Model Evaluation")
        ev_model = st.session_state["trained_model"]
        if ev_model and ev_model.is_valid:
            summary = summarize_fold_results(ev_model.fold_results)
            if summary:
                e1, e2, e3, e4, e5 = st.columns(5)
                e1.metric("Mean Accuracy", f"{summary.get('mean_accuracy', 0):.3f}")
                e2.metric("Mean IC",       f"{summary.get('mean_ic_spearman', 0):.4f}")
                e3.metric("Mean F1",       f"{summary.get('mean_f1', 0):.3f}")
                e4.metric("Best Iter",     f"{summary.get('mean_best_iteration', 0):.0f}")
                e5.metric("Regimes",       ", ".join(summary.get("regimes", [])))

            fold_df = pd.DataFrame([
                {
                    "Fold":     fr.fold_idx + 1,
                    "Acc":      round(fr.accuracy, 3),
                    "IC":       round(fr.ic_spearman, 4),
                    "F1":       round(fr.f1, 3),
                    "Regime":   fr.regime,
                    "BestIter": fr.best_iteration,
                }
                for fr in ev_model.fold_results
            ])
            st.dataframe(fold_df, hide_index=True, use_container_width=True)

            if ev_model.ensemble_weights:
                st.markdown("#### Ensemble Weights")
                st.json(ev_model.ensemble_weights)
        else:
            st.info("Train a model first.")

    # ── TAB 5: IMPORTANCE ─────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("### Feature Importance")
        imp_model = st.session_state["trained_model"]
        if imp_model and imp_model.is_valid:
            fi     = aggregate_feature_importance(imp_model.fold_results).head(25)
            fi_fig = go.Figure(go.Bar(
                x=fi.values, y=fi.index, orientation="h",
                marker_color="#3b82f6",
            ))
            fi_fig.update_layout(
                **PLOTLY_LAYOUT, height=600,
                title="Top 25 Features",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fi_fig, use_container_width=True, key="fi_chart")
        else:
            st.info("Train a model first.")

    # ── TAB 6: MONITOR ────────────────────────────────────────────────────
    with tabs[5]:
        st.markdown("### Deployment Monitor")
        mon_model = st.session_state["trained_model"]
        X_samp    = st.session_state.get("X_train_sample")
        mon_kronos = _cached_kronos_matrix(symbol, timeframe, df, ml_cfg) if use_kronos else None
        if mon_model and mon_model.is_valid and X_samp is not None:
            if st.button("🔍 Run Full Drift Check"):
                with st.spinner("Computing…"):
                    # v4.1: Build on full history (rolling VP), then keep recent bars.
                    X_full    = build_feature_matrix(df, None, ml_cfg, kronos_df=mon_kronos)
                    y_full    = generate_labels(df, ml_cfg)
                    X_rec     = X_full.tail(200)
                    y_rec_all = y_full.reindex(X_rec.index)
                    label_col_map = {
                        "tp_hit": "y_tp_hit", "soft": "y_soft",
                        "three_class": "y_three", "return": "y_return",
                    }
                    m_label_type = getattr(mon_model, "label_type", "tp_hit")
                    lcol = label_col_map.get(m_label_type, "y_tp_hit")
                    common = X_rec.index.intersection(y_rec_all.index)
                    if len(common) > 20:
                        # v4.1: IC uses y_return; accuracy uses the model's own label
                        report = monitor_drift(
                            mon_model,
                            X_rec.loc[common],
                            y_rec_all.loc[common, "y_return"],
                            X_samp, cfg=ml_cfg,
                            y_recent_label=y_rec_all.loc[common, lcol],
                            label_type=m_label_type,
                        )
                        st.session_state["drift_report"] = report

            dr = st.session_state.get("drift_report")
            if dr:
                st.markdown(
                    f"<div class='{_action_css(dr.action)}'>"
                    f"<b>{_action_icon(dr.action)} {dr.action}</b> — "
                    f"{dr.timestamp}<br>"
                    f"Recent acc: <b>{dr.model_accuracy_recent:.3f}</b> "
                    f"(train: {dr.model_accuracy_train:.3f}) | "
                    f"IC mean={dr.rolling_ic_mean:.4f} "
                    f"trend={dr.rolling_ic_trend:+.5f}<br>"
                    f"<span style='font-size:.9rem'>{dr.reason}</span></div>",
                    unsafe_allow_html=True,
                )
                if getattr(dr, "feature_group_drift_scores", None):
                    st.markdown(
                        f"#### Drift PSI by feature group (threshold {dr.psi_threshold_used:.2f})"
                    )
                    st.dataframe(
                        pd.DataFrame([
                            {"group": g, "PSI": v}
                            for g, v in sorted(dr.feature_group_drift_scores.items(),
                                               key=lambda kv: -kv[1])
                        ]),
                        hide_index=True, use_container_width=True,
                    )

                if dr.recommended_refit and mon_model.is_valid:
                    if st.button("⚡ Run Incremental Refit Now"):
                        with st.spinner("Incremental refit…"):
                            X_all_b = build_feature_matrix(df, None, ml_cfg, kronos_df=mon_kronos)
                            y_all_b = generate_labels(df, ml_cfg)
                            X_new = X_all_b.tail(100)
                            y_new = (
                                y_all_b.reindex(X_new.index)["y_tp_hit"]
                                .fillna(0).values
                            )
                            mon_model.incremental_refit(X_new, y_new, ml_cfg)
                            st.success("Incremental refit complete!")

                with st.spinner("Computing Rolling IC…"):
                    X_ic       = build_feature_matrix(df, None, ml_cfg, kronos_df=mon_kronos).tail(300)
                    y_ic       = generate_labels(df, ml_cfg)["y_return"].dropna()
                    rolling_ic = compute_rolling_ic(mon_model, X_ic, y_ic)

                if not rolling_ic.empty:
                    ic_fig = go.Figure(go.Scatter(
                        x=rolling_ic.index, y=rolling_ic.values,
                        mode="lines", line=dict(color="#3b82f6"),
                    ))
                    ic_fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
                    ic_fig.update_layout(
                        **PLOTLY_LAYOUT, height=250, title="Rolling IC",
                    )
                    st.plotly_chart(
                        ic_fig, use_container_width=True, key="rolling_ic",
                    )
        else:
            st.info("Train a model first.")

    # ── TAB 7: PAPER TRADES ───────────────────────────────────────────────
    with tabs[6]:
        st.markdown("### Paper Trading Simulation")
        trades        = st.session_state.get("paper_trades", [])
        open_trades   = [t for t in trades if t["outcome"] == "OPEN"]
        closed_trades = [t for t in trades if t["outcome"] != "OPEN"]

        if open_trades:
            st.markdown(f"#### Open ({len(open_trades)})")
            _exec_url, _ = _exec_service_config()
            for i, t in enumerate(open_trades):
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button(f"✅ TP {i}", key=f"tp_btn_{i}"):
                        if t["direction"] == "LONG":
                            pnl = abs(t["tp1"] - t["entry"]) / t["entry"] * 100
                        else:
                            pnl = abs(t["entry"] - t["tp1"]) / t["entry"] * 100
                        t.update({"outcome": "TP Hit", "pnl_pct": round(pnl, 2)})
                        if t.get("id"):
                            update_paper_trade(user, t["id"], "TP Hit", round(pnl, 2))
                        log_event(user, "paper_trade_closed", f"id={t.get('id')} TP Hit")
                        st.rerun()
                with c2:
                    if st.button(f"❌ SL {i}", key=f"sl_btn_{i}"):
                        pnl = -abs(t["stop"] - t["entry"]) / t["entry"] * 100
                        t.update({"outcome": "SL Hit", "pnl_pct": round(pnl, 2)})
                        if t.get("id"):
                            update_paper_trade(user, t["id"], "SL Hit", round(pnl, 2))
                        log_event(user, "paper_trade_closed", f"id={t.get('id')} SL Hit")
                        st.rerun()
                if _exec_url:
                    with c3:
                        if st.button(f"🚀 Send to execution service {i}", key=f"exec_btn_{i}"):
                            ok, msg = _send_to_exec_service(t)
                            if ok:
                                st.success(msg)
                                log_event(user, "exec_order_sent", f"paper_id={t.get('id')} {t.get('symbol')}")
                            else:
                                st.error(msg)

        if closed_trades:
            st.markdown(f"#### Closed ({len(closed_trades)})")
            ct_df = pd.DataFrame(closed_trades)
            st.dataframe(
                ct_df[[
                    "timestamp", "direction", "entry",
                    "ml_score", "outcome", "pnl_pct", "regime",
                ]],
                hide_index=True, use_container_width=True,
            )

            evaluated = [
                t for t in closed_trades
                if t["outcome"] in ("TP Hit", "SL Hit")
            ]
            if evaluated:
                wins   = [t for t in evaluated if t["outcome"] == "TP Hit"]
                losses = [t for t in evaluated if t["outcome"] == "SL Hit"]
                wr     = len(wins) / len(evaluated)
                st.metric("Win Rate", f"{wr:.1%}")

                avg_win  = np.mean([t["pnl_pct"] for t in wins])            if wins   else 0
                avg_loss = np.mean([abs(t["pnl_pct"]) for t in losses])     if losses else 0.01

                min_kelly_trades = ml_cfg.kelly_min_trades
                if len(evaluated) >= min_kelly_trades:
                    kf = kelly_half(wr, avg_win / avg_loss) if avg_loss > 0 else 0
                    st.metric(
                        "Kelly ½", f"{kf:.1%}",
                        f"Based on {len(evaluated)} trades",
                    )
                else:
                    remaining = min_kelly_trades - len(evaluated)
                    st.metric(
                        "Kelly ½", "N/A",
                        f"Need {remaining} more closed trades "
                        f"(min {min_kelly_trades})",
                    )

    # ── TAB 8: BACKTESTER ─────────────────────────────────────────────────
    with tabs[7]:
        st.markdown("### Full Backtester (v4.0)")
        st.caption(
            "Uses the same decide_bar rule as the Live tab. PnL is NET of entry and exit fees. "
            "Slippage is charged on both legs. Simplified margin (no liquidation model) and "
            "flat funding (no real funding history)."
        )
        bt_model = st.session_state["trained_model"]
        if bt_model and bt_model.is_valid:
            _oof = getattr(bt_model, "oof_scores", None)
            st.caption(
                "Test scores: walk-forward out-of-sample (OOF)." if _oof is not None
                else "Test scores: in-sample (optimistic). Retrain to get OOF scores."
            )
            st.caption(
                "Signals use the Live VP-level rule (same direction, stop, target). "
                "Entry is at the next bar open. The ML score filters signals."
            )
            if st.button("▶ Run Backtest", type="primary"):
                bt_kronos = None
                if use_kronos and kronos_forecaster is not None and kronos_forecaster.available:
                    bt_kronos = _ensure_kronos_matrix(
                        df, symbol, timeframe, ml_cfg, kronos_forecaster,
                    )
                with st.spinner("Running backtest…"):
                    result = run_backtest(df, bt_model, vp, ml_cfg, kronos_df=bt_kronos)
                if result.total_trades > 0:
                    b1, b2, b3, b4, b5 = st.columns(5)
                    b1.metric("Total Trades", result.total_trades)
                    b2.metric("Win Rate",      f"{result.win_rate:.1%}")
                    b3.metric("Total P&L",     f"{result.total_pnl_pct:.2f}%")
                    b4.metric("Max Drawdown",  f"{result.max_drawdown_pct:.2f}%")
                    b5.metric("Sharpe (ann.)", f"{result.sharpe_ratio:.2f}")

                    st.markdown(
                        f"**Costs (net PnL):** "
                        f"Commission=${result.commission_total:.2f} | "
                        f"Slippage=${result.slippage_total:.2f} | "
                        f"Funding=${result.funding_total:.2f}"
                    )
                    if result.expectancy_ci_low is not None:
                        st.caption(
                            f"Net expectancy per trade: ${result.expectancy:.2f} "
                            f"(95% CI ${result.expectancy_ci_low:.2f} … ${result.expectancy_ci_high:.2f}, 2000 resamples) | "
                            f"Win rate 95% CI {result.win_rate_ci_low:.1%} … {result.win_rate_ci_high:.1%} | "
                            "Simplified margin, flat funding."
                        )
                    if result.warning:
                        st.warning(result.warning)
                    st.dataframe(pd.DataFrame(result.trade_log), hide_index=True, use_container_width=True)

                    eq_fig = go.Figure(go.Scatter(
                        y=result.equity_curve, mode="lines",
                        line=dict(color="#16a34a", width=2),
                    ))
                    eq_fig.update_layout(
                        **PLOTLY_LAYOUT, height=350,
                        title="Equity Curve",
                        xaxis_title="Bar",
                        yaxis_title="Capital ($)",
                    )
                    st.plotly_chart(
                        eq_fig, use_container_width=True, key="equity_curve",
                    )
                else:
                    st.warning("No trades generated in backtest period.")
        else:
            st.info("Train a model first.")

    # ── TAB 9: LOG ────────────────────────────────────────────────────────
    with tabs[8]:
        st.markdown("### Research Log")
        log_entries = st.session_state.get("training_log", [])
        if log_entries:
            st.dataframe(
                pd.DataFrame(log_entries), hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No training runs recorded yet.")

        st.markdown("#### Version Info")
        from ml_pipeline import _get_version_info
        vi = _get_version_info()
        st.json(vi)

    # ── TAB 10: KRONOS MONITOR ────────────────────────────────────────────
    with tabs[9]:
        st.markdown("### Kronos Forecast Monitor (v4.3)")
        _k_avail, _k_reason = kronos_availability()
        st.markdown(
            f"**Engine:** {'available' if _k_avail else 'unavailable — ' + _k_reason} "
            f"| **Enabled:** {'yes' if use_kronos else 'no'}"
        )
        st.caption(
            "Kronos forecasts are probabilistic. No profit is claimed. "
            "Evaluation compares each stored forecast with the realized outcome after its horizon."
        )
        if kronos_fc is None:
            st.info("Enable Kronos forecast in the sidebar to see the current forecast.")
        else:
            kf = kronos_fc.features
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Expected return", f"{float(kf.get('kronos_exp_ret_pct', float('nan'))):+.2f}%")
            k2.metric("Up probability", f"{float(kf.get('kronos_up_prob', float('nan'))):.0%}")
            k3.metric("Uncertainty", f"{float(kf.get('kronos_uncertainty_pct', float('nan'))):.2f}%")
            k4.metric("Edge", f"{float(kf.get('kronos_edge', float('nan'))):+.2f}")
            k5.metric("Expected high", f"{float(kf.get('kronos_exp_high_pct', float('nan'))):+.2f}%")
            k6.metric("Expected low", f"{float(kf.get('kronos_exp_low_pct', float('nan'))):+.2f}%")
            path_df = kronos_fc.mean_path.copy()
            path_df.index.name = "timestamp"
            st.markdown("#### Mean forecast path")
            st.dataframe(path_df.round(6), use_container_width=True)
            hist = df["close"].tail(150)
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(
                x=hist.index, y=hist.values, mode="lines",
                name="History", line=dict(color="#334155"),
            ))
            if len(path_df):
                fig_k.add_trace(go.Scatter(
                    x=path_df.index, y=path_df["close"], mode="lines",
                    name="Kronos mean", line=dict(color="#7c3aed", dash="dash"),
                ))
                fig_k.add_trace(go.Scatter(
                    x=path_df.index, y=path_df["high"], mode="lines",
                    name="Kronos high", line=dict(color="#a78bfa", width=1),
                ))
                fig_k.add_trace(go.Scatter(
                    x=path_df.index, y=path_df["low"], mode="lines",
                    name="Kronos low", line=dict(color="#a78bfa", width=1),
                ))
            fig_k.update_layout(**PLOTLY_LAYOUT, height=360, title="Kronos forecast vs history")
            st.plotly_chart(fig_k, use_container_width=True, key="kronos_chart")

        try:
            krows = list_kronos_forecasts(symbol, timeframe, limit=1000)
        except Exception as exc:
            krows = []
            st.warning(f"Could not read stored Kronos forecasts: {exc}")
        _rt_cost = round_trip_cost_pct(ml_cfg)
        # v4.3.1 (H6): score one settings key at a time. Never mix settings.
        _groups: dict[str, list[dict]] = {}
        for _r in krows:
            _groups.setdefault(str(_r.get("settings_key", "")), []).append(_r)
        if not _groups:
            st.info("No stored Kronos forecasts yet for this symbol and timeframe.")
        else:
            if len(_groups) > 1:
                st.caption(
                    f"Stored forecasts come from {len(_groups)} settings keys. "
                    "Scores are shown per settings key and are not mixed."
                )
            _evals: dict[str, dict] = {}
            for _skey, _grows in _groups.items():
                _ev = evaluate_kronos_forecasts(
                    _grows, round_trip_cost_pct=_rt_cost,
                    min_abs_expected_pct=max(0.05, _rt_cost),
                    min_edge=ml_cfg.kronos_min_edge,
                    max_uncertainty_pct=ml_cfg.kronos_max_uncertainty_pct,
                )
                _evals[_skey] = _ev
                if len(_groups) > 1:
                    st.markdown(f"**Settings:** `{_skey}` ({len(_grows)} stored)")
                st.markdown("#### 1) Forecast accuracy")
                st.caption("Does Kronos forecast direction and size well? This is not strategy profit.")
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Forecasts", _ev["n_evaluated"], f"{_ev['n_forecasts']} stored")
                e2.metric("Directional hit", "N/A" if _ev["directional_hit_rate"] is None else f"{_ev['directional_hit_rate']:.1%}")
                e3.metric("IC (Spearman)", "N/A" if _ev["ic_spearman"] is None else f"{_ev['ic_spearman']:+.3f}")
                e4.metric("MAE", "N/A" if _ev["mae_pct"] is None else f"{_ev['mae_pct']:.2f}%")

                st.markdown("#### 1b) Direction share quality (path share)")
                st.caption(
                    "Brier score and log loss of the path share against realized direction. "
                    + ("Reliable sample (n >= 200)." if _ev["reliable"] else "n < 200 — not reliable.")
                )
                q1, q2, q3 = st.columns(3)
                q1.metric("Scored shares", _ev["n_calibration"])
                q2.metric("Brier score", "N/A" if _ev["brier_score"] is None else f"{_ev['brier_score']:.4f}")
                q3.metric("Log loss", "N/A" if _ev["log_loss"] is None else f"{_ev['log_loss']:.4f}")
                if _ev["reliability"]:
                    st.dataframe(pd.DataFrame(_ev["reliability"]), hide_index=True, use_container_width=True)

                st.markdown("#### 2) Forecast rule check — no size, no SL/TP, not account profit")
                st.caption(
                    f"Each scored forecast is traded in its forecast direction and charged the "
                    f"{_ev['round_trip_cost_pct']:.2f}% round-trip cost. Scored = |expected return| >= "
                    f"{_ev['min_abs_expected_pct']:.2f}%. Gated = the decision-rule filters pass "
                    f"(move floor, path share, edge, width). This is a forecast rule check only: "
                    f"no position size, no stop-loss, no take-profit, and it is NOT account profit. "
                    f"Small samples are noise."
                )
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("Scored / gated", f"{_ev['n_scored']} / {_ev['gate_n']}")
                g2.metric("All: after cost / forecast", "N/A" if _ev["after_cost_mean_pct"] is None else f"{_ev['after_cost_mean_pct']:+.3f}%")
                g3.metric("All: after cost hit", "N/A" if _ev["after_cost_hit_rate"] is None else f"{_ev['after_cost_hit_rate']:.1%}")
                g4.metric("Gated: after cost / forecast", "N/A" if _ev["gate_after_cost_mean_pct"] is None else f"{_ev['gate_after_cost_mean_pct']:+.3f}%")

            if len(_groups) > 1:
                st.markdown("#### Per-settings summary")
                st.dataframe(pd.DataFrame([
                    {"settings_key": _sk, "n": _ev["n_evaluated"], "gate_n": _ev["gate_n"],
                     "gate_after_cost_mean_pct": _ev["gate_after_cost_mean_pct"],
                     "brier": _ev["brier_score"], "log_loss": _ev["log_loss"]}
                    for _sk, _ev in _evals.items()
                ]), hide_index=True, use_container_width=True)

            # v4.3.1 (2.3): calibration map from 200+ evaluated forecasts only.
            pooled = evaluate_kronos_forecasts(krows, round_trip_cost_pct=_rt_cost)
            _cal_cur = load_calibration()
            st.markdown("#### Probability calibration")
            st.caption(
                (f"Active map: version {_cal_cur['version']}, n={_cal_cur['n']}, "
                 f"fitted {_cal_cur['created_at']}. The gate uses the calibrated probability "
                 "instead of the raw path share.")
                if _cal_cur else
                (f"No calibration map. It needs {CALIBRATION_MIN_N}+ evaluated forecasts with a "
                 f"path share (pooled now: {pooled['n_calibration']}).")
            )
            if pooled["n_calibration"] >= CALIBRATION_MIN_N and st.button("Fit calibration map (Platt)"):
                _new_cal = fit_probability_calibration(krows)
                if _new_cal:
                    save_calibration(_new_cal)
                    st.success(f"Calibration map v{_new_cal['version']} saved (n={_new_cal['n']}).")
                else:
                    st.warning("Calibration fit returned nothing (need both outcome classes).")

        if krows:
            kdf = pd.DataFrame(krows)
            show_cols = [
                c for c in ("asof", "pred_len", "model", "revision", "lookback", "samples",
                            "expected_ret_pct", "up_prob", "uncertainty_pct", "edge",
                            "realized_ret_pct", "settings_key") if c in kdf.columns
            ]
            st.dataframe(kdf[show_cols].head(200), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()