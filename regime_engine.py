"""Market Regime Detection module (VPOFA v4.4).

This module is independent of the trading rule and the ML filter.

Tasks and labels are kept separate:
  1. DETECT the current regime from trailing (past-only) information.
     All features at time t use bars up to and including t only.
  2. Training labels for the supervised model come from a trailing heuristic
     (rule) on the same trailing features. The LightGBM model is therefore a
     smoother / more stable version of the heuristic, not a predictor of the
     future. Its value must be shown by out-of-sample trading results.

Candidate models:
  - RuleRegimeDetector: transparent baseline.
  - LightGBMRegimeDetector: multiclass classifier with sigmoid calibration
    fitted on time-ordered inner folds of the training data only.
  - HMMRegimeDetector: Gaussian HMM with diagonal covariance, trained by EM.
    States are mapped to regime names after training (state interpretation).

Regimes: TRENDING_UP, TRENDING_DOWN, RANGING, HIGH_VOLATILITY, UNCERTAIN.
When confidence is below the threshold the result is UNCERTAIN.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ml_pipeline import _vp_arrays_at, purged_walk_forward_splits

log = logging.getLogger("vpofa.regime")

REGIMES = ["TRENDING_UP", "TRENDING_DOWN", "RANGING", "HIGH_VOLATILITY", "UNCERTAIN"]

REGIME_FEATURES: list[str] = [
    # Trend
    "adx_14", "di_plus", "di_minus", "ema_slope_20", "ema_slope_50",
    "linreg_slope_20", "linreg_r2_20", "linreg_slope_50", "linreg_r2_50",
    "dist_ema20_pct", "dist_ema50_pct", "structure_score",
    # Volatility
    "atr_pct", "atr_pct_rank", "realvol_10", "realvol_30",
    "bb_width_pct", "vol_expansion",
    # Momentum
    "rsi_14", "roc_5", "roc_10", "roc_20", "mom_persistence",
    # Volume
    "rel_volume", "volume_z", "vwap_dev_pct",
    # Market structure
    "swing_high_dist_pct", "swing_low_dist_pct", "range_pos_20",
    "break_of_structure",
    # Volume profile (past-only window)
    "dist_poc_pct", "dist_vah_pct", "dist_val_pct",
    "va_position", "va_width_atr", "va_migration",
    # Order flow (provenance checked by data_layer; NaN when unavailable)
    "delta_z", "cvd_slope_10", "order_imbalance",
]


# ─────────────────────────────────────────────────────────────────────────────
# FEATURES (causal)
# ─────────────────────────────────────────────────────────────────────────────

def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / float(period), adjust=False, min_periods=period).mean()


def _rolling_linreg(y: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    """Rolling slope (per bar, in price units) and R^2. Uses window ending at t."""
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    sxx = float(((x - x_mean) ** 2).sum())

    def _fit(vals: np.ndarray) -> tuple[float, float]:
        if not np.all(np.isfinite(vals)):
            return np.nan, np.nan
        y_mean = vals.mean()
        sxy = float(((x - x_mean) * (vals - y_mean)).sum())
        slope = sxy / sxx if sxx > 0 else 0.0
        pred = y_mean + slope * (x - x_mean)
        ss_res = float(((vals - pred) ** 2).sum())
        ss_tot = float(((vals - y_mean) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return float(slope), float(np.clip(r2, 0.0, 1.0))

    res = y.rolling(window, min_periods=window).apply(
        lambda a: _fit(a)[0], raw=True
    )
    r2 = y.rolling(window, min_periods=window).apply(
        lambda a: _fit(a)[1], raw=True
    )
    return res, r2


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def build_regime_features(
    df: pd.DataFrame,
    *,
    vp_window: int = 200,
    vp_bins: int = 40,
    include_vp: bool = True,
) -> pd.DataFrame:
    """Compute trailing regime features for every bar.

    Every column at row t is computed from data at or before t. No centered
    windows, no negative shifts, no forward fill from future bars.
    """
    if df is None or len(df) < 2:
        return pd.DataFrame(columns=REGIME_FEATURES)
    out = df.copy()
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    close, high, low, volume = out["close"], out["high"], out["low"], out["volume"]
    n = len(out)
    res: dict[str, pd.Series] = {}

    # ── Trend ────────────────────────────────────────────────────────────
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=out.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=out.index)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1
    ).max(axis=1)
    atr14 = _wilder(tr, 14)
    di_plus = 100.0 * _wilder(plus_dm, 14) / atr14.replace(0, np.nan)
    di_minus = 100.0 * _wilder(minus_dm, 14) / atr14.replace(0, np.nan)
    dx = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx = _wilder(dx.fillna(0.0), 14)
    res["adx_14"] = adx
    res["di_plus"] = di_plus
    res["di_minus"] = di_minus

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    res["ema_slope_20"] = ema20.pct_change(5) * 100.0
    res["ema_slope_50"] = ema50.pct_change(5) * 100.0
    res["dist_ema20_pct"] = (close / ema20 - 1.0) * 100.0
    res["dist_ema50_pct"] = (close / ema50 - 1.0) * 100.0
    slope20, r2_20 = _rolling_linreg(close, 20)
    slope50, r2_50 = _rolling_linreg(close, 50)
    res["linreg_slope_20"] = slope20 / close * 100.0
    res["linreg_r2_20"] = r2_20
    res["linreg_slope_50"] = slope50 / close * 100.0
    res["linreg_r2_50"] = r2_50
    hh = (high > high.shift(1)).rolling(10).sum()
    ll = (low < low.shift(1)).rolling(10).sum()
    res["structure_score"] = (hh - ll) / 10.0

    # ── Volatility ───────────────────────────────────────────────────────
    log_ret = np.log(close / close.shift(1))
    res["atr_pct"] = atr14 / close * 100.0
    res["atr_pct_rank"] = res["atr_pct"].rolling(100, min_periods=30).rank(pct=True)
    res["realvol_10"] = log_ret.rolling(10).std() * 100.0
    res["realvol_30"] = log_ret.rolling(30).std() * 100.0
    mid = close.rolling(20).mean()
    sd = close.rolling(20).std()
    res["bb_width_pct"] = (4.0 * sd) / mid.replace(0, np.nan) * 100.0
    res["vol_expansion"] = res["atr_pct"] / res["atr_pct"].shift(10).replace(0, np.nan) - 1.0

    # ── Momentum ─────────────────────────────────────────────────────────
    res["rsi_14"] = _rsi(close, 14)
    res["roc_5"] = close.pct_change(5) * 100.0
    res["roc_10"] = close.pct_change(10) * 100.0
    res["roc_20"] = close.pct_change(20) * 100.0
    res["mom_persistence"] = (log_ret > 0).astype(float).rolling(10).mean()

    # ── Volume ───────────────────────────────────────────────────────────
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    res["rel_volume"] = volume / vol_mean.replace(0, np.nan)
    res["volume_z"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    typ = (high + low + close) / 3.0
    vwap = (typ * volume).rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)
    res["vwap_dev_pct"] = (close / vwap - 1.0) * 100.0

    # ── Structure ────────────────────────────────────────────────────────
    swing_hi = high.rolling(20).max()
    swing_lo = low.rolling(20).min()
    res["swing_high_dist_pct"] = (close / swing_hi.replace(0, np.nan) - 1.0) * 100.0
    res["swing_low_dist_pct"] = (close / swing_lo.replace(0, np.nan) - 1.0) * 100.0
    res["range_pos_20"] = (close - swing_lo) / (swing_hi - swing_lo).replace(0, np.nan)
    prev_hi = high.shift(1).rolling(20).max()
    prev_lo = low.shift(1).rolling(20).min()
    res["break_of_structure"] = np.where(
        (close > prev_hi) | (close < prev_lo), 1.0, 0.0
    )
    res["break_of_structure"] = pd.Series(res["break_of_structure"], index=out.index).rolling(3).max()

    # ── Volume profile (past-only per bar) ───────────────────────────────
    if include_vp and n >= 20:
        highs = out["high"].to_numpy(dtype=float)
        lows = out["low"].to_numpy(dtype=float)
        vols = out["volume"].to_numpy(dtype=float)
        closes = out["close"].to_numpy(dtype=float)
        poc = np.full(n, np.nan)
        vah = np.full(n, np.nan)
        val = np.full(n, np.nan)
        for i in range(19, n):
            vp_i = _vp_arrays_at(highs, lows, vols, i, bins=vp_bins, max_bars=vp_window)
            if not vp_i:
                continue
            poc[i] = vp_i["poc"]
            vah[i] = vp_i["vah"]
            val[i] = vp_i["val"]
        poc_s = pd.Series(poc, index=out.index)
        vah_s = pd.Series(vah, index=out.index)
        val_s = pd.Series(val, index=out.index)
        res["dist_poc_pct"] = (close / poc_s.replace(0, np.nan) - 1.0) * 100.0
        res["dist_vah_pct"] = (close / vah_s.replace(0, np.nan) - 1.0) * 100.0
        res["dist_val_pct"] = (close / val_s.replace(0, np.nan) - 1.0) * 100.0
        width = (vah_s - val_s).replace(0, np.nan)
        res["va_position"] = ((close - val_s) / width).clip(-1, 2)
        res["va_width_atr"] = (vah_s - val_s) / atr14.replace(0, np.nan)
        res["va_migration"] = (poc_s - poc_s.shift(10)) / close * 100.0
    else:
        for f in ("dist_poc_pct", "dist_vah_pct", "dist_val_pct",
                  "va_position", "va_width_atr", "va_migration"):
            res[f] = pd.Series(np.nan, index=out.index)

    # ── Order flow (only if present; provenance is set by data_layer) ────
    if "delta" in out.columns:
        delta = pd.to_numeric(out["delta"], errors="coerce")
        cvd = pd.to_numeric(out["cvd"], errors="coerce") if "cvd" in out.columns else delta.cumsum()
        d_mean = delta.rolling(20).mean()
        d_std = delta.rolling(20).std().replace(0, np.nan)
        res["delta_z"] = (delta - d_mean) / d_std
        res["cvd_slope_10"] = (cvd - cvd.shift(10)) / volume.rolling(10).sum().replace(0, np.nan)
        imb = pd.to_numeric(out["imb_ratio"], errors="coerce") if "imb_ratio" in out.columns else pd.Series(np.nan, index=out.index)
        res["order_imbalance"] = imb
    else:
        for f in ("delta_z", "cvd_slope_10", "order_imbalance"):
            res[f] = pd.Series(np.nan, index=out.index)

    feats = pd.DataFrame(res, index=out.index).reindex(columns=REGIME_FEATURES)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats


# ─────────────────────────────────────────────────────────────────────────────
# TRAILING HEURISTIC LABELS (training target, not a prediction)
# ─────────────────────────────────────────────────────────────────────────────

def label_regime(
    features: pd.DataFrame,
    *,
    adx_trend: float = 20.0,
    adx_weak: float = 15.0,
    r2_min: float = 0.25,
    vol_rank_high: float = 0.85,
) -> pd.Series:
    """Trailing heuristic regime label for each bar (same-time information)."""
    f = features
    vol_hi = (f["atr_pct_rank"] >= vol_rank_high) & (f["vol_expansion"] > 0.10)
    up = (f["adx_14"] >= adx_trend) & (f["linreg_r2_20"] >= r2_min) & (
        (f["linreg_slope_20"] > 0) | (f["ema_slope_20"] > 0)
    ) & (f["di_plus"] >= f["di_minus"])
    dn = (f["adx_14"] >= adx_trend) & (f["linreg_r2_20"] >= r2_min) & (
        (f["linreg_slope_20"] < 0) | (f["ema_slope_20"] < 0)
    ) & (f["di_minus"] >= f["di_plus"])
    strong_trend = (f["adx_14"] >= 30.0) & (f["linreg_r2_20"] >= 0.5)
    weak = (f["adx_14"] < adx_weak) | (f["linreg_r2_20"] < 0.15)

    lab = pd.Series("UNCERTAIN", index=f.index, dtype=object)
    lab[weak] = "RANGING"
    lab[up] = "TRENDING_UP"
    lab[dn] = "TRENDING_DOWN"
    lab[vol_hi & ~strong_trend] = "HIGH_VOLATILITY"
    lab[f[REGIME_FEATURES].isna().all(axis=1)] = np.nan
    lab[lab.index[~f["adx_14"].notna()]] = np.nan
    return lab


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS AND SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeResult:
    regime: str
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    uncertain: bool = False
    reasons: list[str] = field(default_factory=list)
    previous_regime: Optional[str] = None
    transition: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "probabilities": dict(self.probabilities),
            "confidence": float(self.confidence),
            "uncertain": bool(self.uncertain),
            "reasons": list(self.reasons),
            "previous_regime": self.previous_regime,
            "transition": bool(self.transition),
        }


def _normalize_probs(raw: dict[str, float]) -> dict[str, float]:
    vals = {r: max(0.0, float(raw.get(r, 0.0) or 0.0)) for r in REGIMES}
    total = sum(vals.values())
    if total <= 0:
        uniform = 1.0 / len(REGIMES)
        return {r: uniform for r in REGIMES}
    return {r: v / total for r, v in vals.items()}


def result_from_probs(
    probs: dict[str, float], min_confidence: float = 0.50,
    reasons: Optional[list[str]] = None,
    previous_regime: Optional[str] = None,
) -> RegimeResult:
    p = _normalize_probs(probs)
    top = max(REGIMES, key=lambda r: p[r])
    conf = float(p[top])
    rs = list(reasons or [])
    if conf < float(min_confidence):
        rs.append(
            f"Confidence {conf:.2f} is below the {min_confidence:.2f} threshold: uncertain."
        )
        return RegimeResult(
            regime="UNCERTAIN", probabilities=p, confidence=conf, uncertain=True,
            reasons=rs, previous_regime=previous_regime,
            transition=bool(previous_regime and previous_regime != "UNCERTAIN"),
        )
    return RegimeResult(
        regime=top, probabilities=p, confidence=conf, uncertain=False, reasons=rs,
        previous_regime=previous_regime,
        transition=bool(previous_regime and previous_regime != top),
    )


# ─────────────────────────────────────────────────────────────────────────────
# A. RULE-BASED BASELINE
# ─────────────────────────────────────────────────────────────────────────────

class RuleRegimeDetector:
    name = "rule"

    def __init__(self, min_confidence: float = 0.45) -> None:
        self.min_confidence = float(min_confidence)

    @staticmethod
    def _scores(row: pd.Series) -> dict[str, float]:
        adx = float(row.get("adx_14", np.nan))
        r2 = float(row.get("linreg_r2_20", np.nan))
        slope = float(row.get("linreg_slope_20", np.nan))
        ema_slope = float(row.get("ema_slope_20", np.nan))
        di_up = float(row.get("di_plus", np.nan))
        di_dn = float(row.get("di_minus", np.nan))
        vol_rank = float(row.get("atr_pct_rank", np.nan))
        vol_exp = float(row.get("vol_expansion", np.nan))
        if not np.isfinite(adx) or not np.isfinite(r2):
            return {r: 0.2 for r in REGIMES}

        def _clip01(v: float, lo: float, hi: float) -> float:
            if not np.isfinite(v):
                return 0.0
            return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))

        trend_power = _clip01(adx, 15.0, 40.0) * _clip01(r2, 0.15, 0.65)
        dir_raw = slope if np.isfinite(slope) and abs(slope) > 1e-12 else ema_slope
        direction = float(np.sign(dir_raw)) if np.isfinite(dir_raw) else 0.0
        di_bias = 0.0
        if np.isfinite(di_up) and np.isfinite(di_dn):
            di_bias = (di_up - di_dn) / max(di_up + di_dn, 1e-9)
        bias = float(np.clip(0.5 + 0.5 * direction + 0.25 * di_bias, 0.0, 1.0))
        up = trend_power * bias
        dn = trend_power * (1.0 - bias)
        vol = 0.8 * _clip01(vol_rank, 0.70, 0.95) + 0.5 * _clip01(vol_exp, 0.0, 0.35)
        vol = float(np.clip(vol, 0.0, 1.2))
        calm = 1.0 - _clip01(adx, 12.0, 28.0)
        range_s = float(np.clip(calm * (1.0 - _clip01(r2, 0.15, 0.55)) * (1.0 - 0.5 * vol), 0.0, 1.0))
        unresolved = 0.15 + 0.25 * (1.0 - trend_power) * (1.0 - calm)
        return {
            "TRENDING_UP": max(up, 0.01),
            "TRENDING_DOWN": max(dn, 0.01),
            "RANGING": max(range_s, 0.01),
            "HIGH_VOLATILITY": max(vol, 0.01),
            "UNCERTAIN": unresolved,
        }

    def predict_row(self, row: pd.Series, previous_regime: Optional[str] = None) -> RegimeResult:
        scores = self._scores(row)
        total = sum(scores.values())
        probs = {r: v / total for r, v in scores.items()}
        reasons = self._reasons(row)
        return result_from_probs(probs, self.min_confidence, reasons, previous_regime)

    @staticmethod
    def _reasons(row: pd.Series) -> list[str]:
        rs: list[str] = []
        adx = row.get("adx_14", np.nan)
        r2 = row.get("linreg_r2_20", np.nan)
        slope = row.get("linreg_slope_20", np.nan)
        vr = row.get("atr_pct_rank", np.nan)
        if np.isfinite(adx):
            rs.append(f"ADX {float(adx):.1f}")
        if np.isfinite(r2):
            rs.append(f"trend fit R2 {float(r2):.2f}")
        if np.isfinite(slope):
            rs.append(f"20-bar slope {float(slope):+.3f}% per bar")
        if np.isfinite(vr):
            rs.append(f"ATR percentile {float(vr) * 100:.0f}")
        return rs

    def predict_series(self, features: pd.DataFrame) -> pd.DataFrame:
        rows = []
        prev: Optional[str] = None
        for _, row in features.iterrows():
            res = self.predict_row(row, prev)
            prev = res.regime
            rows.append(_result_row(res, row))
        out = pd.DataFrame(rows, index=features.index)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# B. LIGHTGBM MULTICLASS WITH CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def _clean_feature_columns(X: pd.DataFrame, coverage: float = 0.5) -> list[str]:
    cols: list[str] = []
    n = len(X)
    for c in X.columns:
        s = pd.to_numeric(X[c], errors="coerce")
        if int(s.notna().sum()) >= max(20, int(n * coverage)) and s.nunique(dropna=True) > 1:
            cols.append(c)
    return cols


class LightGBMRegimeDetector:
    name = "lightgbm"

    def __init__(
        self, min_confidence: float = 0.45, n_estimators: int = 120,
        learning_rate: float = 0.05, num_leaves: int = 15, max_depth: int = 4,
        min_child_samples: int = 30, random_state: int = 42,
        calibrate: bool = True,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.params = dict(
            n_estimators=int(n_estimators), learning_rate=float(learning_rate),
            num_leaves=int(num_leaves), max_depth=int(max_depth),
            min_child_samples=int(min_child_samples),
        )
        self.random_state = int(random_state)
        self.calibrate = bool(calibrate)
        self.model: Any = None
        self.feature_names_: list[str] = []
        self.medians_: pd.Series = pd.Series(dtype=float)
        self.classes_: list[str] = []
        self.calibrated_ = False
        self._raw_model: Any = None
        self.feature_importance_: dict[str, float] = {}

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        Xa = X.reindex(columns=self.feature_names_)
        Xa = Xa.apply(pd.to_numeric, errors="coerce").fillna(self.medians_)
        return Xa.to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMRegimeDetector":
        import lightgbm as lgb
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.model_selection import TimeSeriesSplit

        y = pd.Series(y).reindex(X.index)
        valid = y.notna()
        X = X.loc[valid]
        y = y.loc[valid].astype(str)
        self.classes_ = sorted(y.unique().tolist())
        if len(self.classes_) < 2:
            raise ValueError("Regime training needs at least two classes in the training fold.")
        if len(X) < 60:
            raise ValueError("Regime training needs at least 60 rows in the training fold.")

        self.feature_names_ = _clean_feature_columns(X)
        if len(self.feature_names_) < 3:
            raise ValueError("Too few usable regime features in the training fold.")
        self.medians_ = X[self.feature_names_].apply(pd.to_numeric, errors="coerce").median()
        Xm = self._matrix(X)
        y_enc = np.array([self.classes_.index(v) for v in y])

        n_splits = min(3, max(1, len(X) // 80))
        base = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(self.classes_),
            random_state=self.random_state, verbose=-1, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0,
            **self.params,
        )
        self.calibrated_ = False
        if self.calibrate and n_splits >= 2:
            try:
                cv = list(TimeSeriesSplit(n_splits=n_splits).split(Xm))
                cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)
                cal.fit(Xm, y_enc)
                self.model = cal
                self.calibrated_ = True
            except Exception as exc:  # fall back to the uncalibrated model
                log.warning("Regime calibration failed, using raw probabilities: %s", exc)
                self.model = None
        if self.model is None:
            base.fit(Xm, y_enc)
            self.model = base

        # Raw fit for feature importance and per-row explanations (not calibrated)
        self._raw_model = None
        try:
            imp_model = lgb.LGBMClassifier(
                objective="multiclass", num_class=len(self.classes_),
                random_state=self.random_state, verbose=-1, **self.params,
            )
            imp_model.fit(Xm, y_enc)
            self._raw_model = imp_model
            imp = imp_model.feature_importances_.astype(float)
            tot = float(imp.sum()) or 1.0
            self.feature_importance_ = {
                f: float(v / tot) for f, v in zip(self.feature_names_, imp)
            }
        except Exception:
            self.feature_importance_ = {}
        return self

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("LightGBMRegimeDetector is not fitted.")
        Xm = self._matrix(X)
        raw = self.model.predict_proba(Xm)
        out = pd.DataFrame(0.0, index=X.index, columns=REGIMES)
        classes = list(getattr(self.model, "classes_", range(raw.shape[1])))
        for j, cls in enumerate(classes):
            try:
                name = self.classes_[int(cls)]
            except (ValueError, IndexError):
                name = str(cls)
            if name in out.columns and j < raw.shape[1]:
                out[name] = raw[:, j]
        row_sum = out.sum(axis=1).replace(0, np.nan)
        out = out.div(row_sum, axis=0).fillna(1.0 / len(REGIMES))
        return out

    def _explain(self, X: pd.DataFrame, regime: str, k: int = 4) -> list[str]:
        if not self.feature_names_:
            return []
        try:
            raw_model = getattr(self, "_raw_model", None)
            if raw_model is None:
                return []
            Xm = self._matrix(X)
            contrib = raw_model.predict(Xm, pred_contrib=True)
            contrib = np.asarray(contrib, dtype=float)
            n_feat = len(self.feature_names_) + 1
            if contrib.ndim == 2 and contrib.shape[1] >= n_feat * len(self.classes_):
                idx = self.classes_.index(regime) if regime in self.classes_ else 0
                block = contrib[0, idx * n_feat:(idx + 1) * n_feat][:n_feat - 1]
                order = np.argsort(-np.abs(block))[:k]
                return [
                    f"{self.feature_names_[int(i)]} contributes {block[int(i)]:+.2f} to {regime}"
                    for i in order
                ]
        except Exception as exc:
            log.debug("Regime explanation failed: %s", exc)
        return []

    def predict_row(self, row: pd.Series, previous_regime: Optional[str] = None) -> RegimeResult:
        X = pd.DataFrame([row])
        probs_df = self.predict_proba(X)
        probs = {r: float(probs_df[r].iloc[0]) for r in REGIMES}
        top = max(REGIMES, key=lambda r: probs[r])
        reasons = self._explain(X, top) if (previous_regime is None or top != "UNCERTAIN") else []
        return result_from_probs(probs, self.min_confidence, reasons, previous_regime)

    def predict_series(self, features: pd.DataFrame) -> pd.DataFrame:
        probs_df = self.predict_proba(features)
        rows = []
        prev: Optional[str] = None
        for i, (idx, row) in enumerate(features.iterrows()):
            probs = {r: float(probs_df.iloc[i][r]) for r in REGIMES}
            top = max(REGIMES, key=lambda r: probs[r])
            res = result_from_probs(probs, self.min_confidence, [], prev)
            prev = res.regime
            rows.append(_result_row(res, row))
        return pd.DataFrame(rows, index=features.index)


# ─────────────────────────────────────────────────────────────────────────────
# C. GAUSSIAN HMM (state discovery + state interpretation)
# ─────────────────────────────────────────────────────────────────────────────

class GaussianHMM:
    """Gaussian HMM with diagonal covariance, fitted by EM in log space."""

    def __init__(self, n_states: int = 5, n_iter: int = 30, tol: float = 1e-4,
                 var_floor: float = 1e-3, n_restarts: int = 2, seed: int = 42) -> None:
        self.n_states = int(n_states)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.var_floor = float(var_floor)
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)
        self.means_: Optional[np.ndarray] = None
        self.vars_: Optional[np.ndarray] = None
        self.transmat_: Optional[np.ndarray] = None
        self.startprob_: Optional[np.ndarray] = None
        self.loglik_: float = -np.inf

    @staticmethod
    def _log_emission(X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
        # X: (T, D), means/vars: (K, D) -> (T, K)
        diff = X[:, None, :] - means[None, :, :]
        logp = -0.5 * (np.log(2.0 * np.pi * vars_)[None, :, :] + diff ** 2 / vars_[None, :, :])
        return logp.sum(axis=2)

    def _forward_backward(self, log_emit: np.ndarray, logA: np.ndarray, logpi: np.ndarray):
        T, K = log_emit.shape
        alpha = np.zeros((T, K))
        scales = np.zeros(T)
        alpha[0] = logpi + log_emit[0]
        scales[0] = logsumexp(alpha[0])
        alpha[0] -= scales[0]
        for t in range(1, T):
            alpha[t] = log_emit[t] + logsumexp(alpha[t - 1][:, None] + logA, axis=0)
            scales[t] = logsumexp(alpha[t])
            alpha[t] -= scales[t]
        beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = logsumexp(logA + (log_emit[t + 1] + beta[t + 1])[None, :], axis=1)
            beta[t] -= scales[t + 1]
        log_gamma = alpha + beta
        gamma = np.exp(log_gamma - logsumexp(log_gamma, axis=1, keepdims=True))
        return gamma, alpha, beta, scales

    def _fit_once(self, X: np.ndarray, rng: np.random.Generator):
        T, D = X.shape
        K = self.n_states
        # Initialise states along the first feature quantiles (trend / return).
        order = np.argsort(X[:, 0])
        chunks = np.array_split(order, K)
        means = np.array([X[c].mean(axis=0) for c in chunks])
        vars_ = np.tile(X.var(axis=0) + self.var_floor, (K, 1))
        A = np.full((K, K), 0.05 / max(1, K - 1)) + np.eye(K) * 0.95
        pi = np.full(K, 1.0 / K)
        prev_ll = -np.inf
        ll = -np.inf
        for _ in range(self.n_iter):
            log_emit = self._log_emission(X, means, vars_)
            logA = np.log(np.clip(A, 1e-12, None))
            logpi = np.log(np.clip(pi, 1e-12, None))
            gamma, alpha, beta, scales = self._forward_backward(log_emit, logA, logpi)
            ll = float(scales.sum())
            # xi sums (expected transitions)
            for t in range(T - 1):
                log_xi = (
                    alpha[t][:, None] + logA + (log_emit[t + 1] + beta[t + 1])[None, :]
                    - scales[t + 1]
                )
                xi_t = np.exp(log_xi - logsumexp(log_xi))
                if t == 0:
                    xi_sum = xi_t
                else:
                    xi_sum = xi_sum + xi_t
            pi = gamma[0]
            A = xi_sum / np.clip(xi_sum.sum(axis=1, keepdims=True), 1e-12, None)
            A = (A + 1e-9) / (A + 1e-9).sum(axis=1, keepdims=True)
            Nk = gamma.sum(axis=0) + 1e-9
            means = (gamma.T @ X) / Nk[:, None]
            diff2 = (X[:, None, :] - means[None, :, :]) ** 2
            vars_ = np.einsum("tk,tkd->kd", gamma, diff2) / Nk[:, None]
            vars_ = np.clip(vars_, self.var_floor, None)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        return ll, pi, A, means, vars_, gamma

    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = np.asarray(X, dtype=float)
        best = None
        for r in range(max(1, self.n_restarts)):
            rng = np.random.default_rng(self.seed + 101 * r)
            out = self._fit_once(X, rng)
            if best is None or out[0] > best[0]:
                best = out
        ll, pi, A, means, vars_, _ = best
        self.loglik_ = float(ll)
        self.startprob_ = pi
        self.transmat_ = A
        self.means_ = means
        self.vars_ = vars_
        return self

    def filter_proba(self, X: np.ndarray) -> np.ndarray:
        """Causal filtered state probabilities P(state_t | x_1..t)."""
        if self.means_ is None:
            raise RuntimeError("GaussianHMM is not fitted.")
        X = np.asarray(X, dtype=float)
        log_emit = self._log_emission(X, self.means_, self.vars_)
        logA = np.log(np.clip(self.transmat_, 1e-12, None))
        logpi = np.log(np.clip(self.startprob_, 1e-12, None))
        T, K = log_emit.shape
        alpha = np.zeros((T, K))
        alpha[0] = logpi + log_emit[0]
        alpha[0] -= logsumexp(alpha[0])
        for t in range(1, T):
            alpha[t] = log_emit[t] + logsumexp(alpha[t - 1][:, None] + logA, axis=0)
            alpha[t] -= logsumexp(alpha[t])
        return np.exp(alpha)


HMM_FEATURES = ["log_ret_1", "atr_pct", "linreg_slope_20", "linreg_r2_20"]


class HMMRegimeDetector:
    """Prepare features, fit the HMM, map states to regime names."""

    name = "hmm"

    def __init__(self, n_states: int = 5, min_confidence: float = 0.45,
                 n_iter: int = 30, seed: int = 42) -> None:
        self.n_states = int(n_states)
        self.min_confidence = float(min_confidence)
        self.n_iter = int(n_iter)
        self.seed = int(seed)
        self.hmm = GaussianHMM(n_states=self.n_states, n_iter=self.n_iter, seed=self.seed)
        self.use_features_: list[str] = []
        self.medians_: pd.Series = pd.Series(dtype=float)
        self.mean_: np.ndarray = np.zeros(1)
        self.std_: np.ndarray = np.ones(1)
        self.state_map_: dict[int, str] = {}
        self.state_summary_: list[dict[str, Any]] = []
        self.transition_matrix_: Optional[np.ndarray] = None

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        Xa = X.reindex(columns=self.use_features_).apply(pd.to_numeric, errors="coerce")
        Xa = Xa.fillna(self.medians_).fillna(0.0)
        return (Xa.to_numpy(dtype=float) - self.mean_) / self.std_

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "HMMRegimeDetector":
        """Fit on training features only. ``y`` is not used (unsupervised)."""
        Xa = X.copy()
        if "log_ret_1" not in Xa.columns:
            Xa["log_ret_1"] = 0.0
        # Keep features that are present and have data.
        cols = [c for c in HMM_FEATURES if c in Xa.columns]
        if len(cols) < 2:
            raise ValueError("HMM needs at least two regime features with data.")
        self.use_features_ = cols
        Xa = Xa[cols].apply(pd.to_numeric, errors="coerce")
        self.medians_ = Xa.median()
        Xa = Xa.fillna(self.medians_).fillna(0.0)
        if len(Xa) < max(80, self.n_states * 15):
            raise ValueError("HMM training needs more rows for stable states.")
        arr = Xa.to_numpy(dtype=float)
        self.mean_ = arr.mean(axis=0)
        self.std_ = arr.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        Z = (arr - self.mean_) / self.std_
        self.hmm = GaussianHMM(n_states=self.n_states, n_iter=self.n_iter, seed=self.seed).fit(Z)
        self._interpret_states()
        self.transition_matrix_ = self.hmm.transmat_.copy()
        return self

    def _interpret_states(self) -> None:
        """Map each hidden state to a regime name by its learned parameters."""
        hmm = self.hmm
        K = hmm.n_states
        cols = self.use_features_
        idx = {c: i for i, c in enumerate(cols)}
        ret_i = idx.get("log_ret_1")
        vol_i = idx.get("atr_pct")
        slope_i = idx.get("linreg_slope_20")
        r2_i = idx.get("linreg_r2_20")
        # State means mapped back to raw units for readability.
        raw_means = hmm.means_ * self.std_[None, :] + self.mean_[None, :]
        self.state_summary_ = []
        vol_scores = np.array([
            float(raw_means[k, vol_i]) if vol_i is not None else 0.0 for k in range(K)
        ])
        trend_scores = np.array([
            (float(raw_means[k, slope_i]) if slope_i is not None else
             float(raw_means[k, ret_i]) if ret_i is not None else 0.0) for k in range(K)
        ])
        high_vol_state = int(np.argmax(vol_scores))
        vol_threshold = float(np.quantile(vol_scores, 0.75)) if K > 1 else np.inf
        remaining = [k for k in range(K) if k != high_vol_state]
        # Trend score threshold: half the cross-state spread.
        spread = float(np.std(trend_scores)) or 1e-9
        labels: dict[int, str] = {high_vol_state: "HIGH_VOLATILITY"}
        for k in remaining:
            ts = float(trend_scores[k])
            if ts > 0.5 * spread:
                labels[k] = "TRENDING_UP"
            elif ts < -0.5 * spread:
                labels[k] = "TRENDING_DOWN"
        remaining = [k for k in remaining if k not in labels]
        if remaining:
            calm = min(remaining, key=lambda k: abs(float(trend_scores[k])) + abs(float(vol_scores[k])))
            labels[calm] = "RANGING"
            for k in remaining:
                labels.setdefault(k, "UNCERTAIN")
        self.state_map_ = labels
        for k in range(K):
            self.state_summary_.append({
                "state": k,
                "regime": labels.get(k, "UNCERTAIN"),
                "mean_return_pct": float(raw_means[k, ret_i]) if ret_i is not None else None,
                "mean_atr_pct": float(raw_means[k, vol_i]) if vol_i is not None else None,
                "mean_slope": float(raw_means[k, slope_i]) if slope_i is not None else None,
                "mean_r2": float(raw_means[k, r2_i]) if r2_i is not None else None,
                "stay_probability": float(hmm.transmat_[k, k]) if hmm.transmat_ is not None else None,
            })
        del vol_threshold

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self._prep(X)
        state_probs = self.hmm.filter_proba(Z)
        out = pd.DataFrame(0.0, index=X.index, columns=REGIMES)
        for k in range(state_probs.shape[1]):
            name = self.state_map_.get(k, "UNCERTAIN")
            out[name] += state_probs[:, k]
        row_sum = out.sum(axis=1).replace(0, np.nan)
        out = out.div(row_sum, axis=0).fillna(1.0 / len(REGIMES))
        return out

    def predict_row(self, row: pd.Series, previous_regime: Optional[str] = None) -> RegimeResult:
        raise NotImplementedError(
            "HMM uses a filtered sequence. Call predict_series() or walk_forward."
        )

    def predict_series(self, features: pd.DataFrame) -> pd.DataFrame:
        state_probs = self.hmm.filter_proba(self._prep(features))
        prob_df = pd.DataFrame(0.0, index=features.index, columns=REGIMES)
        for k in range(state_probs.shape[1]):
            name = self.state_map_.get(k, "UNCERTAIN")
            prob_df[name] += state_probs[:, k]
        prob_df = prob_df.div(prob_df.sum(axis=1).replace(0, np.nan), axis=0).fillna(
            1.0 / len(REGIMES))
        rows = []
        prev: Optional[str] = None
        for i, (_, row) in enumerate(features.iterrows()):
            probs = {r: float(prob_df.iloc[i][r]) for r in REGIMES}
            top_state = int(np.argmax(state_probs[i]))
            reasons = [f"HMM state {top_state} -> {self.state_map_.get(top_state, 'UNCERTAIN')}"]
            res = result_from_probs(probs, self.min_confidence, reasons, prev)
            prev = res.regime
            rows.append(_result_row(res, row))
        return pd.DataFrame(rows, index=features.index)


def _result_row(res: RegimeResult, row: pd.Series) -> dict[str, Any]:
    d: dict[str, Any] = {
        "regime": res.regime,
        "confidence": float(res.confidence),
        "uncertain": bool(res.uncertain),
        "transition": bool(res.transition),
        "reason": "; ".join(res.reasons),
    }
    for r in REGIMES:
        d[f"prob_{r}"] = float(res.probabilities.get(r, 0.0))
    return d


# ─────────────────────────────────────────────────────────────────────────────
# WALK-FORWARD EVALUATION (no leakage)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeWalkForwardResult:
    predictions: pd.DataFrame
    features: pd.DataFrame
    labels: pd.Series
    metrics: dict[str, Any]
    fold_results: list[dict[str, Any]] = field(default_factory=list)
    models: dict[int, Any] = field(default_factory=dict)
    model_type: str = "rule"


def _make_detector(model_type: str, min_confidence: float, **kwargs: Any) -> Any:
    if model_type == "rule":
        return RuleRegimeDetector(min_confidence=min_confidence)
    if model_type == "lightgbm":
        return LightGBMRegimeDetector(min_confidence=min_confidence,
                                      **{k: v for k, v in kwargs.items() if k in (
                                          "n_estimators", "learning_rate", "num_leaves", "max_depth",
                                          "min_child_samples", "random_state", "calibrate")})
    if model_type == "hmm":
        return HMMRegimeDetector(min_confidence=min_confidence,
                                 **{k: v for k, v in kwargs.items() if k in (
                                     "n_states", "n_iter", "seed")})
    raise ValueError(f"Unknown regime model type: {model_type!r}")


def _model_frame(model_type: str, model: Any, features: pd.DataFrame) -> pd.DataFrame:
    """Predict a feature slice with any model. All models see test rows only."""
    if model_type in ("rule", "hmm"):
        return model.predict_series(features)
    # LightGBM predicts row by row without state; use vectorized predictions.
    probs_df = model.predict_proba(features)
    rows = []
    prev = None
    for i, (idx, _) in enumerate(features.iterrows()):
        probs = {r: float(probs_df.iloc[i][r]) for r in REGIMES}
        top = max(REGIMES, key=lambda r: probs[r])
        res = result_from_probs(probs, model.min_confidence, [], prev)
        prev = res.regime
        rows.append(_result_row(res, features.iloc[i]))
    return pd.DataFrame(rows, index=features.index)


def walk_forward_regime_predictions(
    df: pd.DataFrame,
    model_type: str = "lightgbm",
    *,
    features: Optional[pd.DataFrame] = None,
    labels: Optional[pd.Series] = None,
    n_folds: int = 5,
    embargo_bars: int = 10,
    min_train: int = 200,
    min_test: int = 50,
    min_confidence: float = 0.45,
    vp_window: int = 200,
    vp_bins: int = 40,
    include_vp: bool = True,
    **model_kwargs: Any,
) -> RegimeWalkForwardResult:
    """Chronological walk-forward: fit on train fold, predict the next fold.

    Each row of ``predictions`` is out-of-sample: the model that produced it
    saw no bar from that test fold. Labels are trailing heuristic labels and
    are used for supervised training and evaluation only.
    """
    if features is None:
        features = build_regime_features(df, vp_window=vp_window, vp_bins=vp_bins,
                                         include_vp=include_vp)
    if labels is None:
        labels = label_regime(features)

    valid_mask = features.notna().any(axis=1) & labels.notna()
    Xv = features.loc[valid_mask]
    yv = labels.loc[valid_mask].astype(str)
    idx = Xv.index

    splits = purged_walk_forward_splits(
        len(Xv), int(n_folds), int(embargo_bars), int(min_train), int(min_test)
    )
    if not splits:
        raise ValueError(
            f"Not enough valid rows ({len(Xv)}) for {n_folds} walk-forward folds "
            f"(min_train={min_train}, min_test={min_test})."
        )

    pred_parts: list[pd.DataFrame] = []
    fold_results: list[dict[str, Any]] = []
    models: dict[int, Any] = {}
    for k, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te = Xv.iloc[tr_idx], Xv.iloc[te_idx]
        y_tr, y_te = yv.iloc[tr_idx], yv.iloc[te_idx]
        det = _make_detector(model_type, min_confidence, **model_kwargs)
        if model_type != "rule":
            det.fit(X_tr, y_tr)
        pred_te = _model_frame(model_type, det, X_te)
        pred_te["fold"] = k
        pred_parts.append(pred_te)
        models[k] = det
        fold_results.append({
            "fold": k,
            "train_start": str(idx[tr_idx[0]]),
            "train_end": str(idx[tr_idx[-1]]),
            "test_start": str(idx[te_idx[0]]),
            "test_end": str(idx[te_idx[-1]]),
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            **regime_metrics(y_te.to_numpy(), pred_te["regime"].to_numpy(),
                             pred_te[[f"prob_{r}" for r in REGIMES]].to_numpy()),
        })

    preds = pd.concat(pred_parts).sort_index()
    metrics = regime_metrics(
        yv.reindex(preds.index).to_numpy(), preds["regime"].to_numpy(),
        preds[[f"prob_{r}" for r in REGIMES]].to_numpy(),
    )
    metrics["model_type"] = model_type
    metrics["n_folds"] = len(splits)
    metrics["n_train_rows"] = int(len(yv))
    metrics["n_oof_rows"] = int(len(preds))
    return RegimeWalkForwardResult(
        predictions=preds, features=features, labels=labels, metrics=metrics,
        fold_results=fold_results, models=models, model_type=model_type,
    )


# ─────────────────────────────────────────────────────────────────────────────
# REGIME QUALITY METRICS
# ─────────────────────────────────────────────────────────────────────────────

def regime_metrics(
    y_true: Any, y_pred: Any, probs: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Classification, calibration, persistence and uncertainty metrics."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    n = len(y_true)
    out: dict[str, Any] = {"n": int(n)}
    if n == 0:
        return out

    labels_present = [r for r in REGIMES if r in set(y_true) | set(y_pred)]
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["macro_f1"] = float(f1_score(y_true, y_pred, labels=labels_present,
                                     average="macro", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_present, zero_division=0
    )
    out["per_class"] = {
        r: {"precision": float(prec[i]), "recall": float(rec[i]),
            "f1": float(f1[i]), "support": int(sup[i])}
        for i, r in enumerate(labels_present)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels_present)
    out["confusion_matrix"] = {
        "labels": labels_present,
        "matrix": cm.astype(int).tolist(),
    }
    out["true_distribution"] = {
        r: int((y_true == r).sum()) for r in REGIMES
    }
    out["pred_distribution"] = {
        r: int((y_pred == r).sum()) for r in REGIMES
    }

    # Persistence / transitions
    if n > 1:
        same = float(np.mean(y_pred[1:] == y_pred[:-1]))
    else:
        same = 1.0
    out["persistence"] = same
    out["transition_frequency"] = 1.0 - same
    # Mean run length of predicted regimes
    runs: list[int] = []
    cur = 1
    for a, b in zip(y_pred[:-1], y_pred[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    out["mean_run_length_bars"] = float(np.mean(runs)) if runs else 0.0

    # Detection delay: bars from a true-label change until the new label is predicted
    delays: list[float] = []
    i = 0
    while i < n:
        if i == 0 or y_true[i] != y_true[i - 1]:
            j = i
            while j + 1 < n and y_true[j + 1] == y_true[i]:
                j += 1
            seg = y_pred[i:j + 1]
            hits = np.where(seg == y_true[i])[0]
            if len(hits):
                delays.append(float(hits[0]))
        i += 1
    out["detection_delay_bars"] = float(np.mean(delays)) if delays else None

    # Calibration (multiclass Brier + log loss + confidence bins)
    if probs is not None:
        P = np.asarray(probs, dtype=float)
        P = np.clip(P, 1e-9, 1.0)
        P = P / P.sum(axis=1, keepdims=True)
        cols = list(REGIMES)
        true_idx = np.array([cols.index(v) if v in cols else 0 for v in y_true])
        onehot = np.zeros_like(P)
        onehot[np.arange(n), true_idx] = 1.0
        out["brier_score"] = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
        out["log_loss"] = float(-np.mean(np.log(P[np.arange(n), true_idx])))
        conf = P.max(axis=1)
        pred_cls = P.argmax(axis=1)
        correct = (pred_cls == true_idx).astype(float)
        bins = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
        rel: list[dict[str, Any]] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf >= lo) & (conf < hi)
            if m.any():
                rel.append({
                    "bin": f"{lo:.1f}-{min(hi, 1.0):.1f}",
                    "n": int(m.sum()),
                    "mean_confidence": float(conf[m].mean()),
                    "accuracy": float(correct[m].mean()),
                })
        out["reliability"] = rel
        # Uncertainty quality
        unc = pred_cls == cols.index("UNCERTAIN")
        conf_mask = ~unc
        out["uncertain_rate"] = float(unc.mean())
        out["coverage"] = float(conf_mask.mean())
        out["accuracy_when_confident"] = (
            float(correct[conf_mask].mean()) if conf_mask.any() else None
        )
        out["accuracy_when_uncertain"] = (
            float(correct[unc].mean()) if unc.any() else None
        )
    return out
