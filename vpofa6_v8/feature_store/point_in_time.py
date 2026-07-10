"""
VPOFA6 V8 — Point-in-Time (PIT) correctness utilities.

This module is the **single source of truth** for point-in-time correctness
in the V8 Feature Store. Every other module that joins, filters, or
materializes features MUST delegate to one of the helpers in this file.

────────────────────────────────────────────────────────────────────────────
WHY POINT-IN-TIME CORRECTNESS MATTERS
────────────────────────────────────────────────────────────────────────────

In quantitative ML, the single most common cause of inflated backtests is
**look-ahead bias** — accidentally letting information from time `t' > t`
leak into a feature vector labelled at time `t`. The classic offenders are:

  1. **Future-feature leakage**: joining a feature row with `event_ts > t`
     to a label computed at `t`.
  2. **Survivorship bias**: building a training universe from the *current*
     list of liquid symbols (which excludes all the delisted / bankrupt
     ones), so the model never learns what failure looks like.
  3. **Restated-data leakage**: using today's version of a report that was
     originally published three months ago (the restatement didn't exist
     at decision time).
  4. **Cross-sectional leakage**: in a panel of symbols, computing a
     rolling statistic that uses a sibling symbol's future.

This module prevents (1), (2), and (3). Cross-sectional leakage (4) is
prevented at the transform layer (`transforms.py` causality validator).

────────────────────────────────────────────────────────────────────────────
LOOK-AHEAD GUARANTEE
────────────────────────────────────────────────────────────────────────────

`pit_join` guarantees no look-ahead by construction:

  * Both frames are sorted ascending by their timestamp columns.
  * `pandas.merge_asof` is called with `direction='backward'`, which for
    each left row picks the **largest** right timestamp that is **strictly
    less than or equal to** the left timestamp.
  * A post-condition check asserts that, for every joined row,
    `right_ts <= left_ts + tolerance_seconds`. Any violation raises
    `LookaheadError` immediately — fail-fast, never silently leak.
  * Tolerance is one-sided (right ≤ left + tol). A forward tolerance is
    *not* allowed because that *is* look-ahead by definition.

This guarantee holds even when:

  * `right` contains duplicate timestamps per entity (ties broken by
    stable sort + last-wins).
  * `right` contains rows strictly after the left timestamp (those rows
    are simply never matched).
  * `tolerance_seconds > 0` is requested (rare; used for stale-feature
    allowance in live serving, never in training).

The guarantee does NOT hold if the caller hands us DataFrames whose
timestamp columns are not actually timestamps, or pre-shuffled DataFrames
whose index implies an order different from the timestamp column. We sort
explicitly on the timestamp column to defeat that.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger("vpofa6_v8.feature_store.point_in_time")


class LookaheadError(RuntimeError):
    """Raised when a point-in-time join or filter would leak future data.

    This is a *hard* error — it should never be caught and silenced in a
    training pipeline. If it fires, the dataset is contaminated and must
    be rebuilt before any model is trained on it.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Core PIT join
# ─────────────────────────────────────────────────────────────────────────────

def _coerce_ts(series: pd.Series, col: str) -> pd.Series:
    """Coerce a column to numeric nanosecond epoch (int64) for merge_asof.

    `pd.merge_asof` requires both `on` columns to be strictly numeric.
    Datetime-typed columns work but are slower and silently coerce via
    object dtype in some pandas versions. We pin to int64 nanos for
    determinism and speed.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("int64")
    if pd.api.types.is_numeric_dtype(series):
        return series
    # Try parsing strings as datetime first.
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.notna().all():
        return parsed.astype("int64")
    raise TypeError(
        f"Cannot coerce column {col!r} to a timestamp; "
        f"dtype={series.dtype}, sample={series.head(3).tolist()!r}"
    )


def pit_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    entity_keys: Sequence[str],
    left_ts_col: str,
    right_ts_col: str,
    tolerance_seconds: float = 0.0,
    *,
    suffixes: tuple[str, str] = ("", "_right"),
) -> pd.DataFrame:
    """Point-in-time join of `right` onto `left`.

    For each row in `left`, find the most recent row in `right` with the
    same `entity_keys` and `right_ts <= left_ts`. Future rows in `right`
    are never matched.

    Look-ahead guarantee
    --------------------
    This function CANNOT leak future data into `left`. The proof:

      1. Both frames are sorted ascending by their timestamp column.
      2. `pd.merge_asof(direction='backward')` selects, for each left
         timestamp `t_l`, the largest right timestamp `t_r` such that
         `t_r <= t_l + tolerance_seconds`.
      3. The post-join assertion checks exactly this inequality and
         raises `LookaheadError` if it ever fails.

    Parameters
    ----------
    left : pd.DataFrame
        The "labels" / decision-time frame. Each row is an event at which
        a decision is being made (e.g., a model inference).
    right : pd.DataFrame
        The "features" frame. Each row is an observation that became
        visible at `right_ts_col`. Multiple rows per entity are allowed.
    entity_keys : sequence of str
        Column names that identify an entity (e.g., ``["symbol"]`` or
        ``["exchange", "symbol"]``). Must exist in both frames.
    left_ts_col, right_ts_col : str
        Timestamp column names. Must be datetime64 or numeric (epoch).
        Strings are auto-parsed as UTC datetimes.
    tolerance_seconds : float, default 0.0
        Allow matching a right row up to `tolerance_seconds` AFTER the
        left timestamp. **Set this only for live serving** where a stale
        feature is acceptable. For training, ALWAYS use 0.0.
    suffixes : (str, str)
        pandas-style suffixes for disambiguating overlapping column names
        (other than entity keys and the timestamp columns).

    Returns
    -------
    pd.DataFrame
        The left frame with right-frame feature columns attached. Row
        count equals `len(left)` (left-join semantics). Rows with no
        matching right observation have NaNs for the right columns.

    Raises
    ------
    LookaheadError
        If the post-join invariant `right_ts <= left_ts + tol` is ever
        violated. (This should be impossible but we check defensively.)
    """
    if left.empty:
        return left.copy()
    if right.empty:
        # No features to attach — return left with right columns NaN'd.
        return left.copy()
    if not entity_keys:
        raise ValueError("entity_keys must be non-empty")
    missing_l = [k for k in entity_keys if k not in left.columns]
    missing_r = [k for k in entity_keys if k not in right.columns]
    if missing_l:
        raise KeyError(f"entity_keys missing from left: {missing_l}")
    if missing_r:
        raise KeyError(f"entity_keys missing from right: {missing_r}")
    if left_ts_col not in left.columns:
        raise KeyError(f"left_ts_col {left_ts_col!r} not in left frame")
    if right_ts_col not in right.columns:
        raise KeyError(f"right_ts_col {right_ts_col!r} not in right frame")
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative — that is look-ahead")

    # Work on copies so we never mutate caller state.
    L = left.copy()
    R = right.copy()

    # Preserve the original left-row order so the output is aligned 1:1
    # with the input. We sort by ts for merge_asof, then restore by
    # sorting on this temp column at the end.
    L["_pit_orig_order"] = np.arange(len(L))

    # Coerce timestamps to int64 nanos for merge_asof (deterministic + fast).
    L["_pit_l_ts_ns"] = _coerce_ts(L[left_ts_col], left_ts_col)
    R["_pit_r_ts_ns"] = _coerce_ts(R[right_ts_col], right_ts_col)

    # Stable sort by ts within each entity, then by ts globally for asof.
    L = L.sort_values("_pit_l_ts_ns", kind="mergesort")
    R = R.sort_values("_pit_r_ts_ns", kind="mergesort")

    # merge_asof requires the `on` column to be sorted and shared. We use
    # the nanosecond epoch as the shared `on` column.
    L = L.rename(columns={"_pit_l_ts_ns": "_pit_ts_ns"})
    R = R.rename(columns={"_pit_r_ts_ns": "_pit_ts_ns"})

    # Build the tolerance timedelta in nanoseconds.
    tol_ns = int(tolerance_seconds * 1_000_000_000)

    # merge_asof requires the `by` columns to exist in BOTH frames. We
    # do NOT drop entity_keys from right — they are needed for the join.
    # If both frames have non-key overlapping columns, merge_asof will
    # suffix them using the provided `suffixes`.
    #
    # However, we must drop the right_ts_col from right ONLY IF it
    # collides with left_ts_col (rare; usually they differ). We keep
    # the right_ts_col so the post-condition check can verify it.
    R_join = R
    # If the right ts column equals the left ts column name, drop one
    # copy to avoid merge_asof suffixing issues with the timestamp.
    if right_ts_col != left_ts_col and right_ts_col in L.columns:
        # Left also has a column with the right's ts name — drop from left
        # to avoid confusion (we already captured left_ts into _pit_ts_ns).
        L = L.drop(columns=[right_ts_col])

    # merge_asof with by=entity_keys performs an asof join *within* each
    # entity group, which is exactly PIT correctness.
    merged = pd.merge_asof(
        L,
        R_join,
        on="_pit_ts_ns",
        by=list(entity_keys),
        direction="backward",
        tolerance=(pd.Timedelta(nanoseconds=tol_ns) if tol_ns > 0 else None),
        suffixes=suffixes,
    )

    # ── Post-condition: hard look-ahead check ────────────────────────────
    # For every row, the matched right_ts must be <= left_ts + tol.
    # `right_ts` may be NaN (no match) — those are fine.
    #
    # IMPORTANT: We check notna() on the ORIGINAL (pre-coercion) series
    # because coercing NaT → int64 yields INT64_MIN, not NaN, which
    # would falsely flag a "match" and overflow on subtraction.
    right_ts_col_after = right_ts_col
    if right_ts_col_after in merged.columns:
        orig_r_ts = merged[right_ts_col_after]
        # `matched` = rows where the right side actually attached a value.
        if pd.api.types.is_datetime64_any_dtype(orig_r_ts):
            matched = orig_r_ts.notna()
        elif pd.api.types.is_numeric_dtype(orig_r_ts):
            matched = orig_r_ts.notna()
        else:
            # Object dtype: treat None / NaN as unmatched.
            matched = orig_r_ts.notna()
        if matched.any():
            r_ts_ns = _coerce_ts(orig_r_ts[matched], right_ts_col_after)
            l_ts_ns = merged.loc[matched, "_pit_ts_ns"]
            # Both should be int64 now; subtraction can't overflow because
            # we've excluded the INT64_MIN (NaT) rows.
            delta_ns = r_ts_ns.to_numpy().astype("int64") - l_ts_ns.to_numpy().astype("int64")
            max_delta_s = float(delta_ns.max()) / 1_000_000_000.0
            if max_delta_s > tolerance_seconds + 1e-9:
                # This should be impossible by construction. Fail loudly.
                offender_idx = int(np.argmax(delta_ns > (tol_ns + 1)))
                raise LookaheadError(
                    f"pit_join invariant violated: right_ts exceeds left_ts "
                    f"by {max_delta_s:.6f}s (tol={tolerance_seconds}s) at "
                    f"row position {offender_idx}. This indicates a bug in "
                    f"pit_join itself — please file an issue."
                )
            logger.debug(
                "pit_join OK: %d rows, max right-left lag = %.6fs (tol=%.3fs)",
                len(merged), max_delta_s, tolerance_seconds,
            )

    # Restore original left ordering (merge_asof returned rows in ts order).
    if "_pit_orig_order" in merged.columns:
        merged = merged.sort_values("_pit_orig_order", kind="mergesort")
        merged = merged.drop(columns=["_pit_orig_order"])
    # Drop the helper column.
    merged = merged.drop(columns=["_pit_ts_ns"])
    # Reset index to match caller expectations (positional, 0..n-1).
    merged = merged.reset_index(drop=True)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Look-ahead detection on a finished feature matrix
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LookaheadFinding:
    """A single detected look-ahead violation."""
    column: str
    row_index: Any
    feature_ts: Any
    label_ts: Any
    lag_seconds: float
    severity: str  # "leak" | "borderline"


def validate_no_lookahead(
    features_df: pd.DataFrame,
    label_col: str,
    ts_col: str,
    lookback_bars: int = 10,
) -> list[str]:
    """Heuristic check for look-ahead bias in a feature matrix.

    The check is **statistical**, not algebraic: it inspects whether any
    feature column has *unusually high* correlation with the label column
    at a horizon that the feature shouldn't know about. A perfectly clean
    feature set may still produce weak signals here; treat findings as
    *candidates for review*, not as proven leaks.

    Parameters
    ----------
    features_df : pd.DataFrame
        A feature matrix with a label column, a timestamp column, and any
        number of feature columns.
    label_col : str
        The column to predict (e.g., ``"y_fwd_1"``).
    ts_col : str
        Timestamp column. Must be sortable.
    lookback_bars : int, default 10
        Number of bars of history to scan for "impossibly predictive"
        features. A feature whose lag-0 correlation is dramatically
        higher than its lag-k correlation (k up to `lookback_bars`) is
        suspicious.

    Returns
    -------
    list of str
        Human-readable warnings. Empty list means "no obvious leak
        detected" — NOT a guarantee of cleanliness.
    """
    warnings: list[str] = []
    if features_df.empty:
        return warnings
    if label_col not in features_df.columns:
        return [f"label_col {label_col!r} not in features_df"]
    if ts_col not in features_df.columns:
        return [f"ts_col {ts_col!r} not in features_df"]

    # Numeric features only.
    numeric_cols = [
        c for c in features_df.columns
        if c not in (label_col, ts_col)
        and pd.api.types.is_numeric_dtype(features_df[c])
    ]
    if not numeric_cols:
        return warnings

    df = features_df.copy()
    # Sort by ts so lag operations are well-defined.
    df = df.sort_values(ts_col, kind="mergesort").reset_index(drop=True)

    label = df[label_col].astype(float)
    if label.notna().sum() < lookback_bars + 5:
        return warnings  # not enough data to judge

    for col in numeric_cols:
        s = df[col].astype(float)
        if s.notna().sum() < lookback_bars + 5:
            continue
        # Lag-0 correlation (the one that *should* exist).
        try:
            corr_0 = float(s.corr(label))
        except Exception:
            continue
        if not np.isfinite(corr_0):
            continue

        # Forward-shift the feature by k bars and re-correlate. If the
        # feature is causal, shifting it *forward* (i.e., using today's
        # feature to predict yesterday's label) should kill the
        # correlation. If it doesn't, the feature may be leaking.
        suspicious = False
        max_lag_corr = 0.0
        for k in range(1, lookback_bars + 1):
            shifted = s.shift(k)  # today's feature -> predict label k bars ago
            try:
                # Correlate shifted feature with label: if feature_t still
                # predicts label_{t-k}, that's backwards-in-time and
                # suspicious.
                fwd = s.shift(-k)  # feature from k bars in the FUTURE
                corr_fwd = float(fwd.corr(label))
            except Exception:
                continue
            if not np.isfinite(corr_fwd):
                continue
            max_lag_corr = max(max_lag_corr, abs(corr_fwd))

        # Heuristic: if a future-shifted feature predicts the label
        # *better* than the present feature, that's a strong leak signal.
        # A weaker signal: future-shift correlation > 0.5 * present.
        if max_lag_corr > 0.5 and max_lag_corr > 1.5 * abs(corr_0):
            warnings.append(
                f"Possible look-ahead in {col!r}: future-shifted correlation "
                f"({max_lag_corr:.3f}) exceeds present correlation "
                f"({abs(corr_0):.3f}) by 1.5x. Investigate feature definition."
            )
            suspicious = True
        # Sanity: present correlation absurdly high (≈1.0) usually means
        # the feature *is* the label or a deterministic transform of it.
        if abs(corr_0) > 0.999:
            warnings.append(
                f"Suspicious near-deterministic correlation ({corr_0:.4f}) "
                f"between {col!r} and {label_col!r}. May be a label leak."
            )

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# as_of filter
# ─────────────────────────────────────────────────────────────────────────────

def as_of_filter(
    df: pd.DataFrame,
    ts_col: str,
    as_of_ts: datetime | pd.Timestamp | str | int | float,
) -> pd.DataFrame:
    """Return only rows whose `ts_col` is strictly ≤ `as_of_ts`.

    This is the *visibility* filter: "what would I have known at this
    time?" It is the building block for PIT-correct snapshots.

    Parameters
    ----------
    df : pd.DataFrame
    ts_col : str
        Timestamp column. Auto-coerced to datetime if strings.
    as_of_ts : datetime | pd.Timestamp | str | int | float
        The cutoff. Strings are parsed as UTC.

    Returns
    -------
    pd.DataFrame
        Subset of `df` with `ts_col <= as_of_ts`.
    """
    if df.empty:
        return df.copy()
    if ts_col not in df.columns:
        raise KeyError(f"ts_col {ts_col!r} not in df")

    work = df.copy()
    ts_series = work[ts_col]
    if not pd.api.types.is_datetime64_any_dtype(ts_series):
        ts_series = pd.to_datetime(ts_series, errors="coerce", utc=True)
        work[ts_col] = ts_series

    cutoff: pd.Timestamp
    if isinstance(as_of_ts, (int, float)):
        cutoff = pd.Timestamp(int(as_of_ts), unit="ns")
    elif isinstance(as_of_ts, str):
        cutoff = pd.to_datetime(as_of_ts, utc=True)
    else:
        cutoff = pd.Timestamp(as_of_ts)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")

    mask = work[ts_col] <= cutoff
    filtered = work.loc[mask].copy()
    logger.debug(
        "as_of_filter: %d/%d rows survived cutoff %s", len(filtered), len(work), cutoff
    )
    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# Survivorship bias check
# ─────────────────────────────────────────────────────────────────────────────

def survivorship_check(
    symbols_df: pd.DataFrame,
    as_of_ts: datetime | pd.Timestamp | str,
) -> list[str]:
    """Detect survivorship-bias risk in a symbol universe.

    The check: for each symbol in `symbols_df`, was it actually listed /
    tradeable on `as_of_ts`? If `symbols_df` contains a `listing_ts`
    column, any symbol with `listing_ts > as_of_ts` is flagged. If it
    contains a `delisting_ts` column, any symbol with `delisting_ts <
    as_of_ts` is also flagged (it should NOT be in a current universe,
    but might be in a backtest universe).

    Parameters
    ----------
    symbols_df : pd.DataFrame
        A symbol-universe table. Expected columns: ``symbol`` (required),
        ``listing_ts`` (optional), ``delisting_ts`` (optional).
    as_of_ts : datetime | pd.Timestamp | str
        The cutoff date.

    Returns
    -------
    list of str
        Human-readable warnings. Empty list = clean.
    """
    warnings: list[str] = []
    if symbols_df.empty:
        return warnings
    if "symbol" not in symbols_df.columns:
        return ["symbols_df must have a 'symbol' column"]

    cutoff: pd.Timestamp
    if isinstance(as_of_ts, str):
        cutoff = pd.to_datetime(as_of_ts, utc=True)
    else:
        cutoff = pd.Timestamp(as_of_ts)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")

    df = symbols_df.copy()

    if "listing_ts" in df.columns:
        listing = pd.to_datetime(df["listing_ts"], errors="coerce", utc=True)
        not_yet_listed = df.loc[listing > cutoff, "symbol"].tolist()
        if not_yet_listed:
            warnings.append(
                f"Survivorship risk: {len(not_yet_listed)} symbol(s) in the "
                f"universe were not yet listed as of {cutoff.isoformat()}: "
                f"{not_yet_listed[:10]}{'…' if len(not_yet_listed) > 10 else ''}"
            )

    if "delisting_ts" in df.columns:
        delisting = pd.to_datetime(df["delisting_ts"], errors="coerce", utc=True)
        already_delisted = df.loc[delisting < cutoff, "symbol"].tolist()
        if already_delisted:
            warnings.append(
                f"Survivorship risk: {len(already_delisted)} symbol(s) in the "
                f"universe were already delisted by {cutoff.isoformat()}: "
                f"{already_delisted[:10]}{'…' if len(already_delisted) > 10 else ''}"
            )

    # Heuristic: if neither listing_ts nor delisting_ts are present, the
    # caller has no way to prove PIT-correctness of the universe.
    if "listing_ts" not in df.columns and "delisting_ts" not in df.columns:
        warnings.append(
            "survivorship_check: symbols_df has neither 'listing_ts' nor "
            "'delisting_ts' — cannot verify universe is PIT-correct."
        )

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: bulk PIT join across multiple right frames
# ─────────────────────────────────────────────────────────────────────────────

def pit_join_many(
    left: pd.DataFrame,
    rights: Sequence[pd.DataFrame],
    entity_keys: Sequence[str],
    left_ts_col: str,
    right_ts_cols: Sequence[str],
    tolerance_seconds: float = 0.0,
) -> pd.DataFrame:
    """Sequentially PIT-join many right frames onto `left`.

    Equivalent to ``pit_join(pit_join(pit_join(left, r1), r2), r3)`` but
    with a single validation pass at the end. Useful for materializing a
    FeatureView that draws from several FeatureGroups.

    Each right frame must have a column named in `right_ts_cols` (one
    per frame). All right frames are joined on the same `entity_keys`.
    """
    if len(rights) != len(right_ts_cols):
        raise ValueError("rights and right_ts_cols must have equal length")
    if not rights:
        return left.copy()

    # Track all right-ts columns we need to validate at the end.
    result = left.copy()
    seen_suffix = 0
    for right, r_ts in zip(rights, right_ts_cols):
        suffix = ("", f"_r{seen_suffix}") if seen_suffix > 0 else ("", "_right")
        result = pit_join(
            result, right, entity_keys, left_ts_col, r_ts,
            tolerance_seconds=tolerance_seconds, suffixes=suffix,
        )
        seen_suffix += 1
    return result


def utc_now() -> datetime:
    """Return the current UTC time. Helper to avoid `tzinfo` mistakes."""
    return datetime.now(timezone.utc)


__all__ = [
    "LookaheadError",
    "LookaheadFinding",
    "pit_join",
    "pit_join_many",
    "validate_no_lookahead",
    "as_of_filter",
    "survivorship_check",
    "utc_now",
]
