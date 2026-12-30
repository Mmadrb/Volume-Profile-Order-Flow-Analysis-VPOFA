"""VPOFA x Kronos — foundation-model forecast engine (v4.3).

Wraps the Kronos financial K-line foundation model
(shiyu-coder/Kronos, MIT licence, vendored in ``vendor/kronos``) behind a
small, testable interface for VPOFA.

What this module does
---------------------
1. Runs Kronos on a *past-only* window of OHLCV bars and returns sampled
   forecast paths: ``KronosForecaster.forecast(df, symbol, timeframe)``.
2. Turns the forecast paths into a fixed set of numeric features
   (``KRONOS_FEATURES``) for the LightGBM pipeline.
3. Builds those features for historical bars without look-ahead
   (``build_kronos_feature_matrix``). Each bar only sees bars up to and
   including itself.
4. Caches forecasts on disk under ``data/kronos_cache`` so that training
   runs and dashboard refreshes do not recompute the same bar.
5. Evaluates stored forecasts against realized outcomes
   (``evaluate_kronos_forecasts``, ``refresh_forecast_evaluations``).

Honesty note
------------
Kronos is a probabilistic forecast model. A forecast is not a promise of
future prices and no profit is claimed. Independent reviews of Kronos
find weak or no tradeable directional signal; this engine exists so the
project can measure the forecast after costs instead of assuming an edge.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

log = logging.getLogger("vpofa.kronos")

PROJECT_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PROJECT_DIR / "vendor" / "kronos"
DEFAULT_CACHE_DIR = PROJECT_DIR / "data" / "kronos_cache"

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE DEFINITION (kept in one place; ml_pipeline imports this list)
# ─────────────────────────────────────────────────────────────────────────────
KRONOS_FEATURES: list[str] = [
    "kronos_exp_ret_pct",      # mean sampled close at horizon vs current close (%)
    "kronos_ret_1_pct",        # first forecast bar close vs current close (%)
    "kronos_up_prob",          # probability that the horizon return is > 0 (0..1)
    "kronos_uncertainty_pct",  # forecast uncertainty in % of price (see below)
    "kronos_range_pct",        # (max predicted high - min predicted low) / close * 100
    "kronos_dd_pct",           # max drawdown along the mean predicted close path (%)
    "kronos_vol_ratio",        # mean predicted volume / mean input volume
    "kronos_bull_frac",        # fraction of forecast bars with close > current close
    "kronos_edge",             # exp_ret_pct / uncertainty_pct (risk-adjusted signal)
    "kronos_exp_high_pct",     # highest predicted high vs current close (%)
    "kronos_exp_low_pct",      # lowest predicted low vs current close (%)
    "kronos_path_dispersion_pct",  # std across sampled paths of horizon return (%)
]

# Published Kronos models (https://huggingface.co/NeoQuasar).
KRONOS_MODELS: dict[str, dict[str, Any]] = {
    "NeoQuasar/Kronos-mini": {
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
        "max_context": 2048,
        "params": "4.1M",
    },
    "NeoQuasar/Kronos-small": {
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "24.7M",
    },
    "NeoQuasar/Kronos-base": {
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "102.3M",
    },
}

_TF_DELTA = {
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}

MIN_BARS = 32
# Bump when the cache payload or feature definition changes, so old cached
# forecasts are never mixed with new ones.
CACHE_KEY_VERSION = 3
# A path share (kronos_up_prob) needs at least this many sampled paths.
# Fewer paths give no usable direction probability: the value is NaN.
MIN_SAMPLES_FOR_PROB = 8
# A probability calibration map is fitted only on at least this many rows.
CALIBRATION_MIN_N = 200
CALIBRATION_VERSION = 1
CALIBRATION_PATH = PROJECT_DIR / "data" / "kronos_calibration.json"
_TF_STEP = {
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}


def kronos_model_spec(model_id: str) -> dict[str, Any]:
    """Return tokenizer id, max context and parameter count for a model."""
    if model_id in KRONOS_MODELS:
        return dict(KRONOS_MODELS[model_id])
    # Unknown id: assume the small-context base tokenizer so that the
    # predictor still truncates safely.
    return {"tokenizer": "NeoQuasar/Kronos-Tokenizer-base", "max_context": 512, "params": "?"}


def _resolve_vendor(vendor_dir: Optional[str] = None) -> Path:
    raw = vendor_dir or os.environ.get("VPOFA_KRONOS_REPO") or ""
    return Path(raw).expanduser().resolve() if raw else VENDOR_DIR


def _resolve_cache_dir(cache_dir: Optional[str] = None) -> Path:
    raw = cache_dir or os.environ.get("VPOFA_KRONOS_CACHE") or ""
    return Path(raw).expanduser().resolve() if raw else DEFAULT_CACHE_DIR


def kronos_availability(vendor_dir: Optional[str] = None) -> tuple[bool, str]:
    """Check whether the Kronos source and PyTorch can be imported.

    Does NOT download or load model weights.
    """
    vendor = _resolve_vendor(vendor_dir)
    if not (vendor / "model" / "kronos.py").exists():
        return False, f"Kronos source not found at {vendor}"
    try:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch is not installed (pip install torch)"
        if importlib.util.find_spec("huggingface_hub") is None:
            return False, "huggingface_hub is not installed"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: F401
        return True, ""
    except Exception as exc:  # pragma: no cover - depends on environment
        return False, str(exc)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG / RESULT TYPES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class KronosConfig:
    model_id: str = "NeoQuasar/Kronos-mini"
    tokenizer_id: str = ""          # empty -> derived from model_id
    max_context: int = 0            # 0 -> derived from model_id
    lookback: int = 400             # bars given to Kronos (past-only)
    pred_len: int = 10              # bars to forecast
    sample_count: int = 1           # independent sampled paths
    temperature: float = 1.0
    top_p: float = 0.9
    seed: int = 42
    device: str = "auto"            # "auto" | "cpu" | "cuda:0" | ...
    revision: str = ""              # optional Hugging Face model/tokenizer revision
    cache_dir: str = ""             # empty -> data/kronos_cache
    vendor_dir: str = ""            # empty -> vendor/kronos


@dataclass
class KronosForecast:
    symbol: str
    timeframe: str
    asof: Any                       # last input bar timestamp (pandas Timestamp)
    model: str
    pred_len: int
    features: dict[str, float]
    mean_path: pd.DataFrame         # index = future timestamps; open/high/low/close/volume
    sample_returns_pct: list[float] = field(default_factory=list)
    from_cache: bool = False
    created_at: str = ""
    # v4.3.1: settings that produced this forecast (also part of the DB key)
    revision: str = ""
    lookback: int = 0
    samples: int = 0
    temperature: float = 0.0
    top_p: float = 0.0


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE COMPUTATION (pure function — unit-testable without a model)
# ─────────────────────────────────────────────────────────────────────────────

def forecast_features_from_paths(
    paths: list[pd.DataFrame],
    current_close: float,
    input_volume: Optional[np.ndarray] = None,
    min_samples_for_prob: int = MIN_SAMPLES_FOR_PROB,
) -> dict[str, float]:
    """Convert sampled Kronos forecast paths into ``KRONOS_FEATURES``.

    ``paths`` is a list of DataFrames, each with columns
    open/high/low/close/volume indexed by future timestamps. With several
    paths, the mean path is used for level features and the spread across
    paths drives the path share and dispersion features.

    ``kronos_up_prob`` is the share of sampled paths whose horizon return is
    positive. It is NaN when fewer than ``min_samples_for_prob`` paths exist:
    one or a few paths give no usable direction share, and a normal-CDF fill
    would look like a probability without being one.
    ``kronos_uncertainty_pct`` is the forecast width (max of path volatility
    and dispersion across paths), not a statistical error bar.

    All returns are plain percentage moves relative to ``current_close``.
    """
    feats = {f: np.nan for f in KRONOS_FEATURES}
    clean: list[pd.DataFrame] = []
    for p in paths or []:
        if isinstance(p, pd.DataFrame) and len(p) > 0 and "close" in p.columns:
            c = pd.to_numeric(p["close"], errors="coerce")
            if c.notna().all() and len(c) == len(p):
                clean.append(p)
    cur = float(current_close)
    if not clean or not np.isfinite(cur) or cur <= 0:
        return feats

    horizon = len(clean[0])
    if horizon <= 0:
        return feats

    closes = np.vstack([p["close"].to_numpy(dtype=float) for p in clean])
    highs = np.vstack([
        p["high"].to_numpy(dtype=float) if "high" in p.columns else p["close"].to_numpy(dtype=float)
        for p in clean
    ])
    lows = np.vstack([
        p["low"].to_numpy(dtype=float) if "low" in p.columns else p["close"].to_numpy(dtype=float)
        for p in clean
    ])
    vols = np.vstack([
        np.nan_to_num(p["volume"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if "volume" in p.columns else np.zeros(horizon)
        for p in clean
    ])

    mean_close = closes.mean(axis=0)
    mean_high = highs.max(axis=1).mean() if len(clean) == 1 else highs.mean(axis=0)
    mean_low = lows.min(axis=1).mean() if len(clean) == 1 else lows.mean(axis=0)
    mean_high = np.maximum(mean_high, mean_close)
    mean_low = np.minimum(mean_low, mean_close)

    # Per-path horizon return (fraction).
    path_rets = closes[:, -1] / cur - 1.0
    exp_ret_pct = float(np.mean(path_rets) * 100.0)
    ret_1_pct = float((mean_close[0] / cur - 1.0) * 100.0)

    # Volatility of the mean path (per bar log returns, scaled to horizon).
    path_with_start = np.concatenate([[cur], mean_close])
    log_bar_rets = np.diff(np.log(np.maximum(path_with_start, 1e-12)))
    if horizon > 1:
        intraday_vol_pct = float(np.std(log_bar_rets, ddof=0) * math.sqrt(horizon) * 100.0)
    else:
        intraday_vol_pct = float(abs(log_bar_rets[0]) * 100.0)

    if len(clean) > 1:
        path_dispersion_pct = float(np.std(path_rets, ddof=1) * 100.0)
    else:
        path_dispersion_pct = 0.0

    uncertainty_pct = float(max(intraday_vol_pct, path_dispersion_pct))
    if not np.isfinite(uncertainty_pct) or uncertainty_pct <= 0:
        uncertainty_pct = 1e-6

    if len(clean) >= int(min_samples_for_prob) and len(clean) > 0:
        up_prob = float(np.mean(path_rets > 0))
    else:
        up_prob = float("nan")

    running_peak = np.maximum.accumulate(np.concatenate([[cur], mean_close]))
    dd_series = (running_peak - np.concatenate([[cur], mean_close])) / np.maximum(running_peak, 1e-12)
    dd_pct = float(np.max(dd_series) * 100.0)

    highest = float(np.max(mean_high))
    lowest = float(np.min(mean_low))
    range_pct = float((highest - lowest) / cur * 100.0)
    exp_high_pct = float((highest / cur - 1.0) * 100.0)
    exp_low_pct = float((lowest / cur - 1.0) * 100.0)

    in_vol = 0.0
    if input_volume is not None and len(input_volume) > 0:
        arr = np.asarray(input_volume, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            in_vol = float(np.mean(arr))
    pred_vol = float(np.mean(vols))
    vol_ratio = (pred_vol / in_vol) if in_vol > 0 else 1.0

    bull_frac = float(np.mean(mean_close > cur))
    edge = float(exp_ret_pct / uncertainty_pct) if uncertainty_pct > 0 else 0.0

    feats.update({
        "kronos_exp_ret_pct": exp_ret_pct,
        "kronos_ret_1_pct": ret_1_pct,
        "kronos_up_prob": float(np.clip(up_prob, 0.0, 1.0)) if np.isfinite(up_prob) else float("nan"),
        "kronos_uncertainty_pct": uncertainty_pct,
        "kronos_range_pct": range_pct,
        "kronos_dd_pct": dd_pct,
        "kronos_vol_ratio": float(vol_ratio),
        "kronos_bull_frac": bull_frac,
        "kronos_edge": edge,
        "kronos_exp_high_pct": exp_high_pct,
        "kronos_exp_low_pct": exp_low_pct,
        "kronos_path_dispersion_pct": path_dispersion_pct,
    })
    return {k: float(v) for k, v in feats.items()}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    """Wilson 95% interval for a share (x out of n). Returns (lo, hi) or (None, None)."""
    if n <= 0:
        return None, None
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def drop_open_candle(
    df: pd.DataFrame,
    timeframe: str = "",
    now: Optional[Any] = None,
) -> tuple[pd.DataFrame, bool]:
    """Drop the last bar when it is still open at ``now`` (UTC).

    A bar is open when its close time (open time + one bar) is after ``now``.
    Returns (df_without_open_bar, dropped). Never forecast on an open candle.
    """
    if df is None or len(df) == 0:
        return df, False
    step = _TF_STEP.get(timeframe)
    if step is None and isinstance(df.index, pd.DatetimeIndex) and len(df) >= 2:
        diffs = pd.Series(df.index).diff().dropna()
        diffs = diffs[diffs > pd.Timedelta(0)]
        step = diffs.median() if len(diffs) else None
    if step is None:
        return df, False
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(timezone.utc))
    last_open = pd.Timestamp(df.index[-1])
    if last_open.tzinfo is None and now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)
    elif last_open.tzinfo is not None and now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    if last_open + step > now_ts:
        return df.iloc[:-1].copy(), True
    return df, False


def fit_probability_calibration(
    rows: list[dict[str, Any]],
    min_n: int = CALIBRATION_MIN_N,
) -> Optional[dict[str, Any]]:
    """Fit a map from (expected move, edge) to P(realized move > 0).

    This is Platt scaling (logistic regression). The map is fitted only on
    at least ``min_n`` evaluated forecasts, and must never be fitted on the
    same fold it is tested on. Returns None when the data is too small or
    has only one outcome class.
    """
    xs: list[list[float]] = []
    ys: list[int] = []
    for r in rows or []:
        try:
            exp = float(r.get("expected_ret_pct"))
            real = float(r.get("realized_ret_pct"))
            edge = float(r.get("edge")) if r.get("edge") is not None else None
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(exp) and np.isfinite(real)):
            continue
        if edge is None or not np.isfinite(edge):
            continue
        xs.append([exp, edge])
        ys.append(1 if real > 0 else 0)
    if len(xs) < int(min_n) or len(set(ys)) < 2:
        return None
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception:
        return None
    try:
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=int))
        return {
            "version": CALIBRATION_VERSION,
            "features": ["expected_ret_pct", "edge"],
            "coef": [float(c) for c in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "n": int(len(xs)),
            "created_at": _now_str(),
        }
    except Exception as exc:
        log.debug("Calibration fit failed: %s", exc)
        return None


def apply_probability_calibration(
    expected_ret_pct: float,
    edge: float,
    calibration: Optional[dict[str, Any]],
) -> Optional[float]:
    """Return the calibrated probability P(realized return > 0), or None."""
    if not calibration:
        return None
    try:
        x = np.array([
            float(expected_ret_pct) * float(calibration["coef"][0]),
            float(edge) * float(calibration["coef"][1]),
        ])
        z = float(np.sum(x) + float(calibration["intercept"]))
        z = max(-30.0, min(30.0, z))
        return float(1.0 / (1.0 + math.exp(-z)))
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def save_calibration(calibration: dict[str, Any], path: Optional[str] = None) -> Path:
    p = Path(path) if path else CALIBRATION_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(calibration, indent=2, sort_keys=True) + "\n")
    return p


def load_calibration(path: Optional[str] = None) -> Optional[dict[str, Any]]:
    p = Path(path) if path else CALIBRATION_PATH
    if not p.exists():
        return None
    try:
        cal = json.loads(p.read_text())
        if isinstance(cal, dict) and cal.get("version") == CALIBRATION_VERSION and "coef" in cal:
            return cal
    except (OSError, json.JSONDecodeError):
        pass
    return None


def mean_path_from_paths(paths: list[pd.DataFrame]) -> pd.DataFrame:
    """Average sampled paths into one OHLCV path (same index as path 0)."""
    clean = [p for p in paths if isinstance(p, pd.DataFrame) and len(p) > 0]
    if not clean:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    out = pd.DataFrame(index=clean[0].index)
    for col, fn in (("open", "mean"), ("high", "mean"), ("low", "mean"),
                    ("close", "mean"), ("volume", "mean")):
        if all(col in p.columns for p in clean):
            stacked = np.vstack([p[col].to_numpy(dtype=float) for p in clean])
            out[col] = stacked.mean(axis=0) if fn == "mean" else stacked[0]
        elif col == "close":
            out["close"] = np.vstack([p["close"].to_numpy(dtype=float) for p in clean]).mean(axis=0)
        else:
            out[col] = np.nan
    # Keep the bar consistent: high >= max(open, close) >= min(open, close) >= low.
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FORECASTER
# ─────────────────────────────────────────────────────────────────────────────

_LOADED_PREDICTORS: dict[tuple, Any] = {}


def clear_model_cache() -> None:
    """Drop loaded Kronos predictors (useful in tests or after OOM errors)."""
    _LOADED_PREDICTORS.clear()


def _load_predictor(cfg: KronosConfig) -> Any:
    spec = kronos_model_spec(cfg.model_id)
    tokenizer_id = cfg.tokenizer_id or spec["tokenizer"]
    max_context = int(min(cfg.max_context or spec["max_context"], spec["max_context"]))
    device_key = cfg.device or "auto"
    key = (cfg.model_id, tokenizer_id, max_context, device_key, cfg.revision or "")
    if key in _LOADED_PREDICTORS:
        return _LOADED_PREDICTORS[key]

    vendor = _resolve_vendor(cfg.vendor_dir)
    if not (vendor / "model" / "kronos.py").exists():
        raise FileNotFoundError(f"Kronos source not found at {vendor}")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from model import Kronos, KronosTokenizer, KronosPredictor

    log.info("Loading Kronos model %s (%s)…", cfg.model_id, spec.get("params"))
    rev = {"revision": cfg.revision} if cfg.revision else {}
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id, **rev)
    model = Kronos.from_pretrained(cfg.model_id, **rev)
    device = None if device_key in ("", "auto") else device_key
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_context)
    _LOADED_PREDICTORS[key] = predictor
    return predictor


class KronosForecaster:
    """Thin, cached wrapper around ``KronosPredictor``.

    Pass ``predictor=<fake>`` to test the pipeline without PyTorch or the
    real weights. A fake predictor must implement
    ``predict(df=..., x_timestamp=..., y_timestamp=..., pred_len=..., T=...,
    top_p=..., sample_count=..., verbose=...) -> DataFrame`` and expose
    ``max_context``.
    """

    def __init__(
        self,
        cfg: Optional[KronosConfig] = None,
        predictor: Any = None,
        load: bool = True,
    ) -> None:
        self.cfg = cfg or KronosConfig()
        self._predictor = predictor
        self._load_error: str = ""
        if predictor is None and load:
            try:
                self._predictor = _load_predictor(self.cfg)
            except Exception as exc:
                self._load_error = str(exc)
                log.warning("Kronos model could not be loaded: %s", exc)

    @property
    def available(self) -> bool:
        return self._predictor is not None

    def unavailable_reason(self) -> str:
        return self._load_error or "Kronos predictor is not loaded."

    def _effective_lookback(self) -> int:
        spec = kronos_model_spec(self.cfg.model_id)
        max_ctx = int(self.cfg.max_context or spec["max_context"])
        if self._predictor is not None:
            max_ctx = min(max_ctx, int(getattr(self._predictor, "max_context", max_ctx)))
        max_ctx = min(max_ctx, int(spec["max_context"]))
        return max(MIN_BARS, min(int(self.cfg.lookback), max_ctx))

    def _future_timestamps(self, index: pd.DatetimeIndex, pred_len: int, timeframe: str) -> pd.DatetimeIndex:
        fallback = _TF_DELTA.get(timeframe, pd.Timedelta(hours=1))
        if len(index) >= 2:
            diffs = pd.Series(index).diff().dropna()
            diffs = diffs[diffs > pd.Timedelta(0)]
            step = diffs.median() if len(diffs) else fallback
        else:
            step = fallback
        if step is None or not np.isfinite(step.total_seconds()) or step <= pd.Timedelta(0):
            step = fallback
        return pd.date_range(start=index[-1] + step, periods=pred_len, freq=step)

    def predict_paths(
        self,
        df: pd.DataFrame,
        pred_len: Optional[int] = None,
        n_samples: Optional[int] = None,
        timeframe: str = "",
    ) -> list[pd.DataFrame]:
        """Run Kronos on the last ``lookback`` bars of ``df``.

        Returns one DataFrame per independent sampled path. The input is
        cut to past bars only; no timestamp after the last bar is used.
        """
        if not self.available:
            raise RuntimeError(f"Kronos unavailable: {self.unavailable_reason()}")
        if df is None or len(df) < MIN_BARS:
            raise ValueError(f"Kronos needs at least {MIN_BARS} bars; got {0 if df is None else len(df)}.")
        pred_len = int(pred_len or self.cfg.pred_len)
        if pred_len <= 0:
            raise ValueError("pred_len must be > 0.")
        n_samples = max(1, int(n_samples or self.cfg.sample_count))

        lookback = self._effective_lookback()
        window = df.tail(lookback)
        cols = ["open", "high", "low", "close", "volume"]
        for c in cols:
            if c not in window.columns:
                raise ValueError(f"Kronos input is missing column {c!r}.")

        x_df = window[cols].apply(pd.to_numeric, errors="coerce").copy()
        for c in ("open", "high", "low", "close"):
            x_df[c] = x_df[c].ffill().bfill()
        x_df["volume"] = x_df["volume"].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
        if x_df[["open", "high", "low", "close"]].isna().any().any():
            raise ValueError("Kronos input contains NaN prices.")
        x_df["amount"] = x_df["volume"] * x_df[["open", "high", "low", "close"]].mean(axis=1)

        if isinstance(window.index, pd.DatetimeIndex) and len(window.index) >= 2:
            ts = pd.DatetimeIndex(window.index)
        else:
            ts = pd.date_range("2000-01-01", periods=len(window), freq=_TF_DELTA.get(timeframe, pd.Timedelta(hours=1)))
        y_ts = self._future_timestamps(ts, pred_len, timeframe)

        torch_mod = None
        try:
            import torch as _torch
            torch_mod = _torch
        except Exception:
            torch_mod = None

        x_series = pd.Series(ts)
        y_series = pd.Series(y_ts)
        paths: list[pd.DataFrame] = []
        for k in range(n_samples):
            seed = int(self.cfg.seed) + k
            random.seed(seed)
            np.random.seed(seed)
            if torch_mod is not None:
                torch_mod.manual_seed(seed)
            out = self._predictor.predict(
                df=x_df,
                x_timestamp=x_series,
                y_timestamp=y_series,
                pred_len=pred_len,
                T=float(self.cfg.temperature),
                top_p=float(self.cfg.top_p),
                sample_count=1,
                verbose=False,
            )
            if not isinstance(out, pd.DataFrame) or len(out) == 0:
                raise ValueError("Kronos predictor returned no forecast rows.")
            out = out.copy()
            out.index = y_ts[: len(out)]
            paths.append(out)
        return paths

    # ── cache helpers ────────────────────────────────────────────────────

    def _cache_key(
        self, window: pd.DataFrame, pred_len: int, n_samples: int,
        last_candle_closed: bool = True,
    ) -> str:
        """Cache key: OHLCV content hash + every setting that changes output."""
        ohlcv = window[["open", "high", "low", "close", "volume"]]
        ohlcv_hash = hashlib.sha256(
            ohlcv.to_numpy(dtype=float).round(8).tobytes()
        ).hexdigest()
        payload = {
            "cache_version": CACHE_KEY_VERSION,
            "model": self.cfg.model_id,
            "revision": self.cfg.revision or "",
            "tokenizer": self.cfg.tokenizer_id or kronos_model_spec(self.cfg.model_id)["tokenizer"],
            "max_context": int(self.cfg.max_context or kronos_model_spec(self.cfg.model_id)["max_context"]),
            "lookback": int(len(window)),
            "pred_len": int(pred_len),
            "samples": int(n_samples),
            "temperature": float(self.cfg.temperature),
            "top_p": float(self.cfg.top_p),
            "seed": int(self.cfg.seed),
            "last_ts": str(window.index[-1]),
            "last_candle_closed": bool(last_candle_closed),
            "ohlcv_sha256": ohlcv_hash,
        }
        raw = json.dumps(payload, separators=(",", ":"), default=str)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _cache_file(self, symbol: str, timeframe: str, key: str) -> Path:
        root = _resolve_cache_dir(self.cfg.cache_dir)
        safe_sym = (symbol or "unknown").replace("/", "_").replace(":", "_")
        safe_tf = (timeframe or "na").replace("/", "_")
        return root / f"{safe_sym}_{safe_tf}" / f"{key}.json"

    @staticmethod
    def _path_to_json(path: pd.DataFrame) -> dict[str, Any]:
        return {
            "timestamps": [pd.Timestamp(t).isoformat() for t in path.index],
            "columns": list(path.columns),
            "data": path.to_numpy(dtype=float).round(10).tolist(),
        }

    @staticmethod
    def _path_from_json(payload: dict[str, Any]) -> pd.DataFrame:
        idx = pd.DatetimeIndex([pd.Timestamp(t) for t in payload.get("timestamps", [])])
        cols = payload.get("columns", [])
        data = payload.get("data", [])
        if not cols or not data:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        return pd.DataFrame(data, index=idx, columns=cols)

    # ── public forecast API ──────────────────────────────────────────────

    def forecast(
        self,
        df: pd.DataFrame,
        symbol: str = "",
        timeframe: str = "",
        pred_len: Optional[int] = None,
        n_samples: Optional[int] = None,
        use_cache: bool = True,
        last_candle_closed: bool = True,
    ) -> KronosForecast:
        """Forecast the next ``pred_len`` bars from the end of ``df``.

        Only the last ``lookback`` bars of ``df`` are given to Kronos, so
        the forecast is causal even when ``df`` is a long history.
        Call ``drop_open_candle(df, timeframe)`` first when the last bar may
        still be open. ``last_candle_closed`` is part of the cache key.
        """
        if df is None or len(df) < MIN_BARS:
            raise ValueError(f"Kronos needs at least {MIN_BARS} bars; got {0 if df is None else len(df)}.")
        pred_len = int(pred_len or self.cfg.pred_len)
        n_samples = max(1, int(n_samples or self.cfg.sample_count))
        window = df.tail(self._effective_lookback())
        key = self._cache_key(window, pred_len, n_samples, last_candle_closed=last_candle_closed)
        cache_file = self._cache_file(symbol, timeframe, key)

        if use_cache and cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as fh:
                    blob = json.load(fh)
                mean_path = self._path_from_json(blob.get("mean_path") or {})
                feats = {f: float(blob["features"].get(f, np.nan)) for f in KRONOS_FEATURES}
                if len(mean_path) == pred_len:
                    return KronosForecast(
                        symbol=symbol,
                        timeframe=timeframe,
                        asof=pd.Timestamp(window.index[-1]),
                        model=self.cfg.model_id,
                        pred_len=pred_len,
                        features=feats,
                        mean_path=mean_path,
                        sample_returns_pct=[float(x) for x in blob.get("sample_returns_pct", [])],
                        from_cache=True,
                        created_at=str(blob.get("created_at", "")),
                        revision=self.cfg.revision or "",
                        lookback=int(len(window)),
                        samples=int(n_samples),
                        temperature=float(self.cfg.temperature),
                        top_p=float(self.cfg.top_p),
                    )
            except Exception as exc:
                log.debug("Ignoring unreadable Kronos cache %s: %s", cache_file, exc)

        paths = self.predict_paths(
            window, pred_len=pred_len, n_samples=n_samples, timeframe=timeframe,
        )
        mean_path = mean_path_from_paths(paths)
        last_close = float(pd.to_numeric(window["close"], errors="coerce").iloc[-1])
        in_volume = pd.to_numeric(window.get("volume", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float) \
            if "volume" in window.columns else None
        feats = forecast_features_from_paths(
            paths, last_close, in_volume, min_samples_for_prob=MIN_SAMPLES_FOR_PROB,
        )
        sample_returns = [
            float((float(p["close"].iloc[-1]) / last_close - 1.0) * 100.0)
            for p in paths if len(p) and last_close > 0
        ]
        created = _now_str()
        fc = KronosForecast(
            symbol=symbol,
            timeframe=timeframe,
            asof=pd.Timestamp(window.index[-1]),
            model=self.cfg.model_id,
            pred_len=pred_len,
            features=feats,
            mean_path=mean_path,
            sample_returns_pct=sample_returns,
            from_cache=False,
            created_at=created,
            revision=self.cfg.revision or "",
            lookback=int(len(window)),
            samples=int(n_samples),
            temperature=float(self.cfg.temperature),
            top_p=float(self.cfg.top_p),
        )
        if use_cache:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                blob = {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "asof": pd.Timestamp(fc.asof).isoformat(),
                    "model": self.cfg.model_id,
                    "pred_len": pred_len,
                    "created_at": created,
                    "features": feats,
                    "mean_path": self._path_to_json(mean_path),
                    "sample_returns_pct": sample_returns,
                }
                tmp = cache_file.with_suffix(".json.tmp")
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(blob, fh)
                tmp.replace(cache_file)
            except Exception as exc:
                log.debug("Could not write Kronos cache %s: %s", cache_file, exc)
        return fc


# ─────────────────────────────────────────────────────────────────────────────
# HISTORICAL FEATURE MATRIX (causal, cached)
# ─────────────────────────────────────────────────────────────────────────────

def build_kronos_feature_matrix(
    df: pd.DataFrame,
    forecaster: KronosForecaster,
    symbol: str = "",
    timeframe: str = "",
    pred_len: Optional[int] = None,
    start_index: Optional[int] = None,
    end_index: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[Any] = None,
) -> pd.DataFrame:
    """Kronos feature rows for historical bars of ``df``.

    Row i is produced by a forecast made with bars
    ``[max(0, i-lookback+1) .. i]`` only, so row i never sees bar i+1.
    Disk caching makes repeated runs fast. This is still expensive on the
    first run (about 0.7 s per bar on a 2-core CPU with Kronos-mini); pass
    ``progress_cb(done, total)`` for UI feedback.
    """
    empty = pd.DataFrame(columns=KRONOS_FEATURES)
    if df is None or len(df) < MIN_BARS + 1:
        return empty
    n = len(df)
    lookback = forecaster._effective_lookback()
    first = max(MIN_BARS - 1, 0 if start_index is None else int(start_index))
    last = n - 1 if end_index is None else min(int(end_index), n - 1)
    if first > last:
        return empty

    total = last - first + 1
    rows: list[dict[str, float]] = []
    labels: list[Any] = []
    for count, i in enumerate(range(first, last + 1), start=1):
        if stop_event is not None and stop_event.is_set():
            break
        window = df.iloc[max(0, i - lookback + 1): i + 1]
        try:
            fc = forecaster.forecast(
                window, symbol=symbol, timeframe=timeframe, pred_len=pred_len,
            )
            feats = dict(fc.features)
        except Exception as exc:
            log.warning("Kronos feature bar %d failed: %s", i, exc)
            feats = {f: np.nan for f in KRONOS_FEATURES}
        rows.append({f: float(feats.get(f, np.nan)) for f in KRONOS_FEATURES})
        labels.append(df.index[i])
        if progress_cb is not None:
            progress_cb(count, total)

    if not rows:
        return empty
    return pd.DataFrame(rows, index=pd.Index(labels)).reindex(columns=KRONOS_FEATURES)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION (forecasts vs realized outcomes)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_kronos_forecasts(
    rows: list[dict[str, Any]],
    round_trip_cost_pct: float = 0.0,
    min_abs_expected_pct: float = 0.0,
    up_prob_high: float = 0.55,
    up_prob_low: float = 0.45,
    min_edge: float = 0.0,
    max_uncertainty_pct: Optional[float] = None,
) -> dict[str, Any]:
    """Score stored forecasts against realized horizon returns.

    Two reports in one result:
      - Forecast accuracy: directional hit rate, Spearman IC, MAE.
      - Trading rule check: every forecast traded in the direction of its
        expected return ``sign(expected_ret_pct)``, minus the round-trip
        cost. ``after_cost_*`` uses the scored forecasts; ``gate_*`` uses
        only forecasts that pass the decision-rule filters (move floor,
        probability, edge, uncertainty). Stop-loss and take-profit are not
        modelled here. None of these numbers imply future profit.
    """
    def _num(v: Any) -> float:
        try:
            f = float(v)
            return f if np.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    pairs: list[tuple[float, float, float, float, float]] = []
    for r in rows or []:
        exp = _num(r.get("expected_ret_pct"))
        real = _num(r.get("realized_ret_pct"))
        up = _num(r.get("up_prob"))
        edge = _num(r.get("edge"))
        unc = _num(r.get("uncertainty_pct"))
        if np.isfinite(exp) and np.isfinite(real):
            pairs.append((exp, real, up, edge, unc))

    out: dict[str, Any] = {
        "n_forecasts": len(rows or []),
        "n_evaluated": len(pairs),
        "n_scored": 0,
        "directional_hit_rate": None,
        "ic_spearman": None,
        "mae_pct": None,
        "mean_expected_pct": None,
        "mean_realized_pct": None,
        "after_cost_mean_pct": None,
        "after_cost_hit_rate": None,
        "after_cost_total_pct": None,
        "gate_n": 0,
        "gate_after_cost_mean_pct": None,
        "gate_after_cost_hit_rate": None,
        "gate_after_cost_total_pct": None,
        "up_prob_high_realized_pct": None,
        "up_prob_low_realized_pct": None,
        # v4.3.1: probability quality (only for forecasts with a path share)
        "brier_score": None,
        "log_loss": None,
        "reliability": [],
        "n_calibration": 0,
        "reliable": False,
        "round_trip_cost_pct": float(round_trip_cost_pct),
        "min_abs_expected_pct": float(min_abs_expected_pct),
    }
    if not pairs:
        return out

    exp_a = np.array([p[0] for p in pairs], dtype=float)
    real_a = np.array([p[1] for p in pairs], dtype=float)
    up_a = np.array([p[2] for p in pairs], dtype=float)
    edge_a = np.array([p[3] for p in pairs], dtype=float)
    unc_a = np.array([p[4] for p in pairs], dtype=float)

    scored_mask = (np.abs(exp_a) >= float(min_abs_expected_pct)) & (exp_a != 0)
    sc_exp, sc_real = exp_a[scored_mask], real_a[scored_mask]
    n_scored = int(scored_mask.sum())
    out["n_scored"] = n_scored
    out["mae_pct"] = float(np.mean(np.abs(exp_a - real_a)))
    out["mean_expected_pct"] = float(np.mean(exp_a))
    out["mean_realized_pct"] = float(np.mean(real_a))

    if len(pairs) >= 3:
        try:
            ic = spearmanr(exp_a, real_a).statistic
            out["ic_spearman"] = None if (ic is None or np.isnan(ic)) else float(ic)
        except Exception:
            out["ic_spearman"] = None

    if n_scored > 0:
        direction = np.sign(sc_exp)
        hits = (np.sign(sc_real) == direction).astype(float)
        out["directional_hit_rate"] = float(hits.mean())
        after_cost = direction * sc_real - float(round_trip_cost_pct)
        out["after_cost_mean_pct"] = float(after_cost.mean())
        out["after_cost_hit_rate"] = float(np.mean(after_cost > 0))
        out["after_cost_total_pct"] = float(after_cost.sum())

    high_mask = np.isfinite(up_a) & (up_a >= up_prob_high)
    low_mask = np.isfinite(up_a) & (up_a <= up_prob_low)
    if high_mask.any():
        out["up_prob_high_realized_pct"] = float(real_a[high_mask].mean())
    if low_mask.any():
        out["up_prob_low_realized_pct"] = float(real_a[low_mask].mean())

    # v4.3.1: probability quality of the path share. Only forecasts with a
    # finite path share count (8+ sampled paths). Bins: 5 equal width bins.
    cal_mask = np.isfinite(up_a) & (up_a >= 0.0) & (up_a <= 1.0)
    n_cal = int(cal_mask.sum())
    out["n_calibration"] = n_cal
    out["reliable"] = bool(n_cal >= CALIBRATION_MIN_N)
    if n_cal > 0:
        p = np.clip(up_a[cal_mask], 1e-6, 1.0 - 1e-6)
        y = (real_a[cal_mask] > 0).astype(float)
        out["brier_score"] = float(np.mean((p - y) ** 2))
        out["log_loss"] = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        edges = np.linspace(0.0, 1.0, 6)
        rel = []
        for b in range(5):
            lo, hi = float(edges[b]), float(edges[b + 1])
            mask = (up_a[cal_mask] >= lo) & (
                (up_a[cal_mask] <= hi) if b == 4 else (up_a[cal_mask] < hi)
            )
            nb = int(mask.sum())
            rel.append({
                "bin_lo": lo, "bin_hi": hi, "n": nb,
                "mean_predicted": float(up_a[cal_mask][mask].mean()) if nb else None,
                "realized_freq": float((real_a[cal_mask][mask] > 0).mean()) if nb else None,
            })
        out["reliability"] = rel

    # Trading rule check: would the decision gate have accepted each forecast?
    cost_floor = max(float(min_abs_expected_pct), float(round_trip_cost_pct))
    long_side = exp_a > 0
    prob_dir = np.where(long_side, up_a, 1.0 - up_a)
    prob_need = np.where(long_side, float(up_prob_high), 1.0 - float(up_prob_low))
    gate = (np.abs(exp_a) >= cost_floor) & (exp_a != 0) & np.isfinite(prob_dir)
    gate &= prob_dir >= prob_need - 1e-12
    if float(min_edge) > 0:
        gate &= np.isfinite(edge_a) & (np.abs(edge_a) >= float(min_edge))
    if max_uncertainty_pct is not None:
        gate &= np.isfinite(unc_a) & (unc_a <= float(max_uncertainty_pct))
    gate_n = int(gate.sum())
    out["gate_n"] = gate_n
    if gate_n > 0:
        g_dir = np.sign(exp_a[gate])
        g_after = g_dir * real_a[gate] - float(round_trip_cost_pct)
        out["gate_after_cost_mean_pct"] = float(g_after.mean())
        out["gate_after_cost_hit_rate"] = float(np.mean(g_after > 0))
        out["gate_after_cost_total_pct"] = float(g_after.sum())
    return out


def forecast_to_record(fc: KronosForecast, symbol: str = "", timeframe: str = "") -> dict[str, Any]:
    """Convert a forecast into a row for ``storage.add_kronos_forecast``."""
    f = fc.features
    return {
        "created_at": fc.created_at or _now_str(),
        "symbol": symbol or fc.symbol,
        "tf": timeframe or fc.timeframe,
        "asof": pd.Timestamp(fc.asof).isoformat(),
        "pred_len": int(fc.pred_len),
        "model": fc.model,
        "expected_ret_pct": float(f.get("kronos_exp_ret_pct", np.nan)),
        "up_prob": float(f.get("kronos_up_prob", np.nan)),
        "uncertainty_pct": float(f.get("kronos_uncertainty_pct", np.nan)),
        "edge": float(f.get("kronos_edge", np.nan)),
        "features_json": json.dumps({k: float(v) for k, v in f.items()}),
        "revision": fc.revision or "",
        "lookback": int(fc.lookback),
        "samples": int(fc.samples),
        "temperature": float(fc.temperature),
        "top_p": float(fc.top_p),
    }


def refresh_forecast_evaluations(df: pd.DataFrame, symbol: str, timeframe: str) -> int:
    """Fill realized returns for stored forecasts whose horizon has passed."""
    try:
        import storage
    except Exception as exc:  # pragma: no cover
        log.debug("storage unavailable for Kronos evaluation: %s", exc)
        return 0
    if df is None or len(df) == 0 or "close" not in df.columns:
        return 0
    idx = pd.DatetimeIndex(df.index)
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    updated = 0
    try:
        pending = storage.list_kronos_forecasts(symbol, timeframe, limit=5000, only_unevaluated=True)
    except Exception as exc:
        log.debug("Could not list Kronos forecasts: %s", exc)
        return 0
    for row in pending:
        try:
            asof = pd.Timestamp(row["asof"])
            if idx.tz is not None and asof.tzinfo is None:
                asof = asof.tz_localize(idx.tz)
            elif idx.tz is None and asof.tzinfo is not None:
                asof = asof.tz_convert("UTC").tz_localize(None)
            if asof not in idx:
                continue
            i = int(idx.get_loc(asof))
            h = int(row["pred_len"])
            if i + h >= len(df):
                continue
            c0, c1 = closes[i], closes[i + h]
            if not (np.isfinite(c0) and np.isfinite(c1) and c0 > 0):
                continue
            ret_pct = float((c1 / c0 - 1.0) * 100.0)
            storage.update_kronos_realized(int(row["id"]), ret_pct)
            updated += 1
        except Exception as exc:
            log.debug("Kronos evaluation failed for row %s: %s", row.get("id"), exc)
    return updated
