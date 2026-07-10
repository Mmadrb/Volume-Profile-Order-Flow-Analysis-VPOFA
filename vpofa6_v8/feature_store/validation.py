"""
VPOFA6 V8 — Feature validation framework.

This module provides a *declarative* feature-validation framework. A
caller supplies:

  1. A DataFrame to validate.
  2. A `feature_specs` dict mapping each feature to its constraints.

The validators return a list of `ValidationIssue` records, each
categorized by severity. The caller decides what to do (raise, log,
quarantine the dataset).

Supported checks
----------------
  * `null_fraction_max` — max allowed fraction of nulls.
  * `dtype` — expected dtype string.
  * `range` — (min, max) inclusive bounds.
  * `monotonic` — "increasing" | "decreasing" | "strictly_increasing" | "strictly_decreasing".
  * `unique` — bool; column must be unique.
  * `stationary` — bool; ADF test p-value < 0.05.

Anomaly detection
-----------------
`detect_anomalies(df, method="iqr")` flags rows where any numeric column
falls outside the IQR fence (default 1.5×IQR). Other methods: "zscore"
(|z| > 3), "modified_zscore" (|MAD-z| > 3.5).

Stats
-----
`compute_feature_stats(df)` returns per-column descriptive statistics
suitable for drift detection baselines.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

logger = logging.getLogger("vpofa6_v8.feature_store.validation")


# ─────────────────────────────────────────────────────────────────────────────
# Issue dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ValidationIssue:
    """A single validation finding."""
    column: str
    check: str
    severity: Literal["error", "warning", "info"]
    message: str
    value: Any = None
    threshold: Any = None

    def __str__(self) -> str:
        return (
            f"[{self.severity.upper()}] {self.column} / {self.check}: "
            f"{self.message} (value={self.value!r}, threshold={self.threshold!r})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main validator
# ─────────────────────────────────────────────────────────────────────────────

def validate_feature_values(
    df: pd.DataFrame,
    feature_specs: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    """Validate `df` against `feature_specs`.

    Parameters
    ----------
    df : pd.DataFrame
    feature_specs : dict[str, dict[str, Any]]
        Mapping column name → spec dict. Supported spec keys:

          * ``null_fraction_max``: float in [0, 1].
          * ``dtype``: expected dtype string (e.g., ``"float64"``).
          * ``range``: ``(min, max)`` tuple, inclusive.
          * ``monotonic``: ``"increasing"`` | ``"decreasing"`` |
            ``"strictly_increasing"`` | ``"strictly_decreasing"``.
          * ``unique``: bool; column must be unique.
          * ``stationary``: bool; require ADF p-value < 0.05.

    Returns
    -------
    list of ValidationIssue
    """
    issues: list[ValidationIssue] = []
    if df.empty:
        issues.append(ValidationIssue(
            column="*", check="non_empty", severity="warning",
            message="DataFrame is empty; no checks applied.",
        ))
        return issues

    for col, spec in feature_specs.items():
        if col not in df.columns:
            issues.append(ValidationIssue(
                column=col, check="exists", severity="error",
                message=f"column {col!r} not in df",
            ))
            continue
        series = df[col]

        # Null fraction.
        if "null_fraction_max" in spec:
            null_frac = float(series.isna().mean())
            if null_frac > spec["null_fraction_max"]:
                issues.append(ValidationIssue(
                    column=col, check="null_fraction_max", severity="error",
                    message=f"null fraction {null_frac:.4f} exceeds max",
                    value=null_frac,
                    threshold=spec["null_fraction_max"],
                ))

        # Dtype.
        if "dtype" in spec:
            expected = spec["dtype"]
            actual = str(series.dtype)
            if not _dtype_matches(actual, expected):
                issues.append(ValidationIssue(
                    column=col, check="dtype", severity="error",
                    message=f"dtype {actual!r} != expected {expected!r}",
                    value=actual, threshold=expected,
                ))

        # Range.
        if "range" in spec:
            lo, hi = spec["range"]
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().any():
                if lo is not None and numeric.min() < lo:
                    issues.append(ValidationIssue(
                        column=col, check="range_min", severity="error",
                        message=f"min {numeric.min()} < {lo}",
                        value=float(numeric.min()), threshold=lo,
                    ))
                if hi is not None and numeric.max() > hi:
                    issues.append(ValidationIssue(
                        column=col, check="range_max", severity="error",
                        message=f"max {numeric.max()} > {hi}",
                        value=float(numeric.max()), threshold=hi,
                    ))

        # Monotonicity.
        if "monotonic" in spec:
            mode = spec["monotonic"]
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if len(numeric) > 1:
                if mode == "increasing" and not numeric.is_monotonic_increasing:
                    issues.append(ValidationIssue(
                        column=col, check="monotonic_increasing", severity="error",
                        message="not monotonically increasing",
                    ))
                elif mode == "decreasing" and not numeric.is_monotonic_decreasing:
                    issues.append(ValidationIssue(
                        column=col, check="monotonic_decreasing", severity="error",
                        message="not monotonically decreasing",
                    ))
                elif mode == "strictly_increasing" and not (numeric.diff().dropna() > 0).all():
                    issues.append(ValidationIssue(
                        column=col, check="strictly_increasing", severity="error",
                        message="not strictly increasing",
                    ))
                elif mode == "strictly_decreasing" and not (numeric.diff().dropna() < 0).all():
                    issues.append(ValidationIssue(
                        column=col, check="strictly_decreasing", severity="error",
                        message="not strictly decreasing",
                    ))

        # Uniqueness.
        if spec.get("unique"):
            dup_count = int(series.duplicated().sum())
            if dup_count:
                issues.append(ValidationIssue(
                    column=col, check="unique", severity="error",
                    message=f"{dup_count} duplicate values",
                    value=dup_count,
                ))

        # Stationarity (ADF).
        if spec.get("stationary"):
            p_value = _adf_p_value(series)
            if p_value is not None and p_value >= 0.05:
                issues.append(ValidationIssue(
                    column=col, check="stationary", severity="warning",
                    message=f"ADF p-value {p_value:.4f} >= 0.05 (non-stationary)",
                    value=p_value, threshold=0.05,
                ))

    return issues


def _dtype_matches(actual: str, expected: str) -> bool:
    """Loose dtype matching."""
    if actual == expected:
        return True
    # int / float promotion.
    if expected in ("float64", "float") and actual.startswith(("int", "float")):
        return True
    if expected in ("int64", "int") and actual.startswith("int"):
        return True
    if expected in ("object", "str", "string") and actual in ("object", "string", "category"):
        return True
    if expected.startswith("datetime") and actual.startswith("datetime"):
        return True
    if expected == "bool" and actual == "bool":
        return True
    return False


def _adf_p_value(series: pd.Series) -> float | None:
    """Run Augmented Dickey-Fuller; return p-value or None if unavailable."""
    try:
        from statsmodels.tsa.stattools import adfuller  # type: ignore
    except Exception:
        # Fallback: statsmodels not installed. Use a simplified check.
        return _simple_adf_fallback(series)
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 20:
        return None
    try:
        result = adfuller(numeric, autolag="AIC")
        return float(result[1])
    except Exception as exc:
        logger.debug("ADF test failed: %s", exc)
        return None


def _simple_adf_fallback(series: pd.Series) -> float | None:
    """Fallback stationarity proxy when statsmodels isn't installed.

    Compares the variance of the first difference to the variance of the
    series itself. If diff(s) is much smaller than s, the series is
    likely stationary. Returns a pseudo p-value in [0, 1].
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 20:
        return None
    var_orig = float(numeric.var())
    var_diff = float(numeric.diff().dropna().var())
    if var_orig == 0:
        return 1.0
    ratio = var_diff / var_orig
    # If diff has more variance than original → likely non-stationary.
    # Map ratio → p-value heuristically.
    if ratio > 1.0:
        return 0.9  # probably non-stationary
    if ratio < 0.1:
        return 0.001  # very stationary
    # Linear interpolation in log space.
    log_ratio = math.log(max(ratio, 1e-10))
    # Map log(0.1)=-2.3 → 0.001, log(1)=0 → 0.9
    p = 0.001 + (0.9 - 0.001) * (log_ratio + 2.3) / 2.3
    return float(max(0.0, min(1.0, p)))


# ─────────────────────────────────────────────────────────────────────────────
# Anomaly detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_anomalies(
    df: pd.DataFrame,
    method: Literal["iqr", "zscore", "modified_zscore"] = "iqr",
    columns: list[str] | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Flag anomalous rows in `df`.

    Parameters
    ----------
    df : pd.DataFrame
    method : {"iqr", "zscore", "modified_zscore"}, default "iqr"
    columns : list[str], optional
        Columns to check. Defaults to all numeric columns.
    threshold : float, optional
        * IQR: multiplier (default 1.5).
        * zscore: |z| threshold (default 3.0).
        * modified_zscore: |MAD-z| threshold (default 3.5).

    Returns
    -------
    pd.DataFrame
        Subset of `df` containing only anomalous rows. An additional
        column ``anomaly_reason`` lists which columns triggered.
    """
    if df.empty:
        return df.copy()

    if columns is None:
        columns = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
        ]
    if not columns:
        return df.iloc[0:0].copy()

    if threshold is None:
        threshold = {"iqr": 1.5, "zscore": 3.0, "modified_zscore": 3.5}[method]

    reason_sets: list[set[str]] = [set() for _ in range(len(df))]

    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() < 4:
            continue
        if method == "iqr":
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0 or pd.isna(iqr):
                continue
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            mask = (s < lower) | (s > upper)
        elif method == "zscore":
            mu = s.mean()
            sd = s.std()
            if sd == 0 or pd.isna(sd):
                continue
            z = (s - mu).abs() / sd
            mask = z > threshold
        elif method == "modified_zscore":
            med = s.median()
            mad = (s - med).abs().median()
            if mad == 0 or pd.isna(mad):
                continue
            m_z = 0.6745 * (s - med) / mad
            mask = m_z.abs() > threshold
        else:
            raise ValueError(f"unknown method: {method!r}")

        for idx in s.index[mask.fillna(False)]:
            reason_sets[df.index.get_loc(idx)].add(col)

    # Build the output frame.
    anomaly_mask = [len(rs) > 0 for rs in reason_sets]
    out = df.loc[anomaly_mask].copy()
    out["anomaly_reason"] = [
        ",".join(sorted(rs)) for rs in reason_sets if rs
    ]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────────────────────────────────────

def compute_feature_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute per-column descriptive statistics.

    Returns
    -------
    dict[str, dict[str, float]]
        Column → stats dict with keys: count, null_fraction,
        unique_count, mean, std, min, max, skew, kurtosis, q01, q05,
        q25, q50, q75, q95, q99.
    """
    out: dict[str, dict[str, float]] = {}
    if df.empty:
        return out
    for col in df.columns:
        s = df[col]
        stats: dict[str, float] = {
            "count": int(s.notna().sum()),
            "null_fraction": float(s.isna().mean()),
            "unique_count": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            numeric = pd.to_numeric(s, errors="coerce")
            stats.update({
                "mean": float(numeric.mean()) if numeric.notna().any() else float("nan"),
                "std": float(numeric.std()) if numeric.notna().any() else float("nan"),
                "min": float(numeric.min()) if numeric.notna().any() else float("nan"),
                "max": float(numeric.max()) if numeric.notna().any() else float("nan"),
                "skew": float(numeric.skew()) if numeric.notna().sum() >= 3 else float("nan"),
                "kurtosis": float(numeric.kurt()) if numeric.notna().sum() >= 4 else float("nan"),
                "q01": float(numeric.quantile(0.01)) if numeric.notna().any() else float("nan"),
                "q05": float(numeric.quantile(0.05)) if numeric.notna().any() else float("nan"),
                "q25": float(numeric.quantile(0.25)) if numeric.notna().any() else float("nan"),
                "q50": float(numeric.quantile(0.50)) if numeric.notna().any() else float("nan"),
                "q75": float(numeric.quantile(0.75)) if numeric.notna().any() else float("nan"),
                "q95": float(numeric.quantile(0.95)) if numeric.notna().any() else float("nan"),
                "q99": float(numeric.quantile(0.99)) if numeric.notna().any() else float("nan"),
            })
        out[col] = stats
    return out


__all__ = [
    "ValidationIssue",
    "validate_feature_values",
    "detect_anomalies",
    "compute_feature_stats",
]
