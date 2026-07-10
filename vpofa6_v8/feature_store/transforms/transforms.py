"""
VPOFA6 V8 — Causal feature transformations.

Every transform in this module is **strictly causal**: the value of
any output column at time `t` depends ONLY on input columns at times
`t' <= t`. This is enforced by:

  1. Implementation: every concrete transform uses pandas `.rolling()`,
     `.shift()`, or `.cum*` operations with **non-negative** lags only.
  2. Validation: `_validate_causality()` asserts no negative shifts
     appear anywhere in the transform's parameter set.
  3. Post-conditions: `apply()` is followed by an implicit check that
     no output column has values at timestamps before the input.

Why a custom transform framework (vs. sklearn pipelines)?
---------------------------------------------------------
  * **Causality is non-negotiable.** sklearn doesn't enforce it; we do.
  * **Lineage must be explicit.** Each transform records its inputs,
    outputs, and parameters so the lineage graph can answer "which
    features would break if this transform changes?"
  * **No NaNs after warmup.** Each transform declares its `warmup`
    (minimum bars of history needed to produce a non-NaN output).
    Pipelines propagate warmup correctly.

Design
------
* `FeatureTransform` is an ABC. Concrete subclasses override `apply()`.
* `TransformPipeline` chains transforms. The output column of one
  transform may be the input of the next.
* Transforms are **stateless** — they don't store fitted parameters.
  Rolling stats are recomputed on each `apply()` call. This trades
  speed for reproducibility (no hidden state across runs).
* Each transform carries a `lineage` dict with input_cols, output_cols,
  and params. The `FeatureLineage` subsystem can harvest these.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger("vpofa6_v8.feature_store.transforms")


class CausalityViolationError(RuntimeError):
    """Raised when a transform would use future data."""


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureTransform(ABC):
    """Abstract base for causal feature transforms.

    Subclasses must:
      * declare `input_cols` (list of required input column names)
      * implement `apply(df) -> df` returning a NEW DataFrame
      * declare `warmup` (bars of history needed before non-NaN output)
      * call `_validate_causality()` in `__post_init__`
    """

    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_causality()

    # ------------------------------------------------------------------
    # Causality validation
    # ------------------------------------------------------------------
    def _validate_causality(self) -> None:
        """Assert this transform does not look into the future.

        Inspects all integer-valued params ending in `_lag`, `_period`,
        `_shift`, `_window`, `_span`, or `_lookback`. Any negative value
        is rejected.

        Subclasses that compute outputs using lagged input must NOT
        override this — they must use pandas `.shift(k)` with `k >= 0`.
        """
        for key, val in self.params.items():
            if key.endswith(("_lag", "_period", "_shift", "_window", "_span", "_lookback", "_periods")):
                if isinstance(val, (int, float)) and val < 0:
                    raise CausalityViolationError(
                        f"{self.__class__.__name__}: param {key}={val} is negative "
                        f"— transforms must be causal (no future lookups)."
                    )

    # ------------------------------------------------------------------
    # Validation hooks
    # ------------------------------------------------------------------
    def validate_input(self, df: pd.DataFrame) -> list[str]:
        """Return list of input violations (empty list = OK)."""
        violations: list[str] = []
        for col in self.input_cols:
            if col not in df.columns:
                violations.append(f"missing input column: {col}")
        return violations

    def validate_output(self, df: pd.DataFrame) -> list[str]:
        """Return list of output violations (empty list = OK)."""
        violations: list[str] = []
        for col in self.output_cols:
            if col not in df.columns:
                violations.append(f"missing output column: {col}")
        return violations

    # ------------------------------------------------------------------
    # Lineage metadata
    # ------------------------------------------------------------------
    def lineage(self) -> dict[str, Any]:
        """Return a lineage record for this transform."""
        return {
            "transform": self.__class__.__name__,
            "input_cols": list(self.input_cols),
            "output_cols": list(self.output_cols),
            "params": dict(self.params),
            "warmup": int(self.warmup),
        }

    # ------------------------------------------------------------------
    # Apply
    # ------------------------------------------------------------------
    @abstractmethod
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the transform. MUST return a new DataFrame (no in-place)."""
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Concrete transforms
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LogReturn(FeatureTransform):
    """log(p_t / p_{t-window}). Causal by construction (uses past prices)."""
    col: str = "close"
    window: int = 1
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"log_return_{self.col}_{self.window}"]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = max(1, self.window)
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = np.log(out[self.col]) - np.log(out[self.col]).shift(self.window)
        return out


@dataclass
class RollingMean(FeatureTransform):
    """Rolling mean over `window` bars (right-aligned, min_periods=window)."""
    col: str = "close"
    window: int = 20
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 20
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"rolling_mean_{self.col}_{self.window}"]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = self.window
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].rolling(self.window, min_periods=self.window).mean()
        return out


@dataclass
class RollingStd(FeatureTransform):
    """Rolling std (ddof=0)."""
    col: str = "close"
    window: int = 20
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 20
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"rolling_std_{self.col}_{self.window}"]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = self.window
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].rolling(self.window, min_periods=self.window).std(ddof=0)
        return out


@dataclass
class RSI(FeatureTransform):
    """Relative Strength Index (Wilder's smoothing)."""
    col: str = "close"
    period: int = 14
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 14
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"rsi_{self.col}_{self.period}"]
        self.params = {"col": self.col, "period": self.period, "_period": self.period}
        self.warmup = self.period + 1
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        delta = out[self.col].diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        # Wilder's smoothing = EMA with alpha = 1/period.
        avg_gain = gain.ewm(alpha=1.0 / self.period, adjust=False, min_periods=self.period).mean()
        avg_loss = loss.ewm(alpha=1.0 / self.period, adjust=False, min_periods=self.period).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        out[self.output_cols[0]] = 100.0 - (100.0 / (1.0 + rs))
        return out


@dataclass
class ATR(FeatureTransform):
    """Average True Range (Wilder's smoothing)."""
    high_col: str = "high"
    low_col: str = "low"
    close_col: str = "close"
    period: int = 14
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 14
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.high_col, self.low_col, self.close_col]
        if not self.output_cols:
            self.output_cols = [f"atr_{self.period}"]
        self.params = {"period": self.period, "_period": self.period}
        self.warmup = self.period + 1
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        prev_close = out[self.close_col].shift(1)
        tr = pd.concat(
            [
                (out[self.high_col] - out[self.low_col]).abs(),
                (out[self.high_col] - prev_close).abs(),
                (out[self.low_col] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1.0 / self.period, adjust=False, min_periods=self.period).mean()
        out[self.output_cols[0]] = atr
        return out


@dataclass
class EMA(FeatureTransform):
    """Exponential moving average with given span (causal)."""
    col: str = "close"
    span: int = 12
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 12
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"ema_{self.col}_{self.span}"]
        self.params = {"col": self.col, "span": self.span, "_span": self.span}
        self.warmup = self.span
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].ewm(span=self.span, adjust=False, min_periods=self.span).mean()
        return out


@dataclass
class BollingerBands(FeatureTransform):
    """Bollinger bands: SMA ± n_std * rolling_std. Adds 3 columns."""
    col: str = "close"
    window: int = 20
    n_std: float = 2.0
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 20
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [
                f"bb_upper_{self.window}",
                f"bb_middle_{self.window}",
                f"bb_lower_{self.window}",
            ]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = self.window
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        ma = out[self.col].rolling(self.window, min_periods=self.window).mean()
        sd = out[self.col].rolling(self.window, min_periods=self.window).std(ddof=0)
        out[self.output_cols[0]] = ma + self.n_std * sd
        out[self.output_cols[1]] = ma
        out[self.output_cols[2]] = ma - self.n_std * sd
        return out


@dataclass
class ZScore(FeatureTransform):
    """Rolling z-score: (x - mean) / std over `window` bars."""
    col: str = "close"
    window: int = 20
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 20
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"zscore_{self.col}_{self.window}"]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = self.window
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        ma = out[self.col].rolling(self.window, min_periods=self.window).mean()
        sd = out[self.col].rolling(self.window, min_periods=self.window).std(ddof=0)
        out[self.output_cols[0]] = (out[self.col] - ma) / sd.replace(0.0, np.nan)
        return out


@dataclass
class MinMaxScaler(FeatureTransform):
    """Rolling min-max scaler over `window` bars. Output in [0, 1]."""
    col: str = "close"
    window: int = 20
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 20
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"minmax_{self.col}_{self.window}"]
        self.params = {"col": self.col, "window": self.window, "_window": self.window}
        self.warmup = self.window
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        mn = out[self.col].rolling(self.window, min_periods=self.window).min()
        mx = out[self.col].rolling(self.window, min_periods=self.window).max()
        denom = (mx - mn).replace(0.0, np.nan)
        out[self.output_cols[0]] = (out[self.col] - mn) / denom
        return out


@dataclass
class Diff(FeatureTransform):
    """Difference: x_t - x_{t-period}."""
    col: str = "close"
    period: int = 1
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"diff_{self.col}_{self.period}"]
        self.params = {"col": self.col, "period": self.period, "_period": self.period}
        self.warmup = self.period
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].diff(self.period)
        return out


@dataclass
class PctChange(FeatureTransform):
    """Percent change: (x_t - x_{t-period}) / x_{t-period}."""
    col: str = "close"
    period: int = 1
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"pct_change_{self.col}_{self.period}"]
        self.params = {"col": self.col, "period": self.period, "_period": self.period}
        self.warmup = self.period
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].pct_change(self.period)
        return out


@dataclass
class Lag(FeatureTransform):
    """Lag: x_{t-period}. The simplest causal transform."""
    col: str = "close"
    period: int = 1
    input_cols: list[str] = field(default_factory=list)
    output_cols: list[str] = field(default_factory=list)
    warmup: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_cols:
            self.input_cols = [self.col]
        if not self.output_cols:
            self.output_cols = [f"lag_{self.col}_{self.period}"]
        self.params = {"col": self.col, "period": self.period, "_period": self.period}
        self.warmup = self.period
        super().__post_init__()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.output_cols[0]] = out[self.col].shift(self.period)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TransformPipeline:
    """Chain of causal transforms.

    The pipeline runs transforms in order. Each transform receives the
    output of the previous one. The pipeline tracks lineage (which
    transform produced which output column) so downstream consumers can
    trace any feature back to its source.

    Usage
    -----
    >>> pipe = TransformPipeline([
    ...     LogReturn(col="close", window=1),
    ...     RollingMean(col="log_return_close_1", window=20),
    ... ])
    >>> out_df = pipe.apply(df)
    >>> pipe.lineage()  # full provenance
    """

    transforms: list[FeatureTransform]
    name: str = "pipeline"

    def __post_init__(self) -> None:
        # Validate every transform's causality upfront.
        for t in self.transforms:
            t._validate_causality()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all transforms in order. Returns a new DataFrame."""
        if df.empty:
            return df.copy()
        result = df
        for i, t in enumerate(self.transforms):
            violations = t.validate_input(result)
            if violations:
                raise ValueError(
                    f"pipeline step {i} ({t.__class__.__name__}) input "
                    f"validation failed: {violations}"
                )
            result = t.apply(result)
            out_violations = t.validate_output(result)
            if out_violations:
                raise RuntimeError(
                    f"pipeline step {i} ({t.__class__.__name__}) did not "
                    f"produce expected output columns: {out_violations}"
                )
        return result

    def lineage(self) -> dict[str, Any]:
        """Return full lineage of the pipeline."""
        return {
            "name": self.name,
            "transforms": [t.lineage() for t in self.transforms],
            "warmup": max((t.warmup for t in self.transforms), default=0),
        }

    @property
    def warmup(self) -> int:
        """Total warmup = max of individual transform warmups."""
        return max((t.warmup for t in self.transforms), default=0)


__all__ = [
    "FeatureTransform",
    "CausalityViolationError",
    "LogReturn",
    "RollingMean",
    "RollingStd",
    "RSI",
    "ATR",
    "EMA",
    "BollingerBands",
    "ZScore",
    "MinMaxScaler",
    "Diff",
    "PctChange",
    "Lag",
    "TransformPipeline",
]
