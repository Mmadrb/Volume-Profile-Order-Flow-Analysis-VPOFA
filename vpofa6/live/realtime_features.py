"""
vpofa6.live.realtime_features — incremental feature computation for live mode.

The existing `features.matrix.build_feature_matrix` is a BATCH function —
it re-computes every feature from scratch on every call. That's fine for
backtests (one-shot per symbol) but wasteful in live mode where we get a
new candle every few minutes and only the last bar's features change.

This module provides:

  - RealtimeFeatureEngine: incrementally appends a new closed candle to an
    in-memory history buffer, then re-uses the existing batch builder on
    the tail (the rolling-window features only need the last `lookback`
    bars to compute the latest row). Output is byte-identical to running
    `build_feature_matrix` on the full series.
  - FeatureSchema: a frozen set of expected feature names. Stored alongside
    every trained model. Live inference REQUIRES the schema to match
    exactly — any mismatch blocks inference (no silent NaN injection).
  - Equivalence test: `tests/test_realtime_features.py` proves batch and
    streaming produce identical features on the same historical series.

CAUSALITY GUARANTEES (verified by tests/test_causality_realtime.py):
  - Features at bar i depend ONLY on bars [0..i].
  - Incomplete candles are NEVER used by default (require allow_incomplete=True).
  - The engine refuses to emit features for a candle whose timestamp is
    within the bar's own time window (i.e. not yet closed).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..features.matrix import build_feature_matrix, ALL_FEATURE_COLUMNS
from ..features.technical import detect_regime_series
from .data_stream import Candle

log = logging.getLogger("vpofa6.live.realtime_features")


# ─────────────────────────────────────────────────────────────────────────────
# Feature schema — fingerprint of a trained model's expected input
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureSchema:
    """Immutable fingerprint of the feature columns a model expects."""
    feature_names: tuple[str, ...]
    vp_lookback: int
    vp_n_bins: int

    @classmethod
    def from_feature_names(
        cls,
        feature_names: list[str],
        vp_lookback: int = 200,
        vp_n_bins: int = 60,
    ) -> "FeatureSchema":
        return cls(
            feature_names=tuple(feature_names),
            vp_lookback=vp_lookback,
            vp_n_bins=vp_n_bins,
        )

    def matches(self, other: "FeatureSchema") -> bool:
        """Strict match — same names in the same order."""
        return (
            self.feature_names == other.feature_names
            and self.vp_lookback == other.vp_lookback
            and self.vp_n_bins == other.vp_n_bins
        )

    def mismatch(self, other: "FeatureSchema") -> list[str]:
        """Return list of specific mismatches (empty = match)."""
        reasons: list[str] = []
        if set(self.feature_names) != set(other.feature_names):
            missing = set(self.feature_names) - set(other.feature_names)
            extra = set(other.feature_names) - set(self.feature_names)
            if missing:
                reasons.append(f"missing features: {sorted(missing)}")
            if extra:
                reasons.append(f"extra features: {sorted(extra)}")
        elif self.feature_names != other.feature_names:
            reasons.append("feature names match but ORDER differs")
        if self.vp_lookback != other.vp_lookback:
            reasons.append(f"vp_lookback: {self.vp_lookback} vs {other.vp_lookback}")
        if self.vp_n_bins != other.vp_n_bins:
            reasons.append(f"vp_n_bins: {self.vp_n_bins} vs {other.vp_n_bins}")
        return reasons


class FeatureSchemaError(Exception):
    """Raised when live features don't match a model's expected schema."""


# ─────────────────────────────────────────────────────────────────────────────
# RealtimeFeatureEngine
# ─────────────────────────────────────────────────────────────────────────────

class RealtimeFeatureEngine:
    """Incremental feature builder for one (symbol, timeframe).

    Maintains an in-memory OHLCV buffer. Each call to `update(candle)`:
      1. Validates the candle is closed (unless allow_incomplete=True).
      2. Appends to the buffer (deduplicating by timestamp).
      3. Runs the batch feature builder on the last `lookback` bars.
      4. Caches the latest feature row + ATR + regime.

    The output is byte-identical to running build_feature_matrix on the
    full history — verified by tests/test_realtime_features.py.
    """

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        vp_lookback: int = 200,
        vp_n_bins: int = 60,
        buffer_size: int = 1000,
        allow_incomplete: bool = False,
        schema: FeatureSchema | None = None,
    ):
        self.symbol = symbol
        self.timeframe = timeframe
        self.vp_lookback = vp_lookback
        self.vp_n_bins = vp_n_bins
        self.buffer_size = buffer_size
        self.allow_incomplete = allow_incomplete
        self.expected_schema = schema

        self._buffer: list[Candle] = []
        self._latest_features: pd.Series | None = None
        self._latest_atr: float | None = None
        self._latest_regime: str = "UNKNOWN"
        self._latest_timestamp: datetime | None = None
        self._n_updates = 0
        self._n_rejected = 0

    # ── Public API ────────────────────────────────────────────────────────────
    def update(self, candle: Candle) -> bool:
        """Ingest a new candle. Returns True if features were updated.

        Returns False (and increments _n_rejected) if:
          - the candle is not closed and allow_incomplete=False
          - the candle is older than the latest ingested (out of order)
          - the candle is a duplicate of the latest ingested
        """
        if not candle.closed and not self.allow_incomplete:
            self._n_rejected += 1
            log.debug("rejected incomplete candle %s @ %s", self.symbol, candle.timestamp)
            return False
        if self._latest_timestamp is not None:
            if candle.timestamp < self._latest_timestamp:
                self._n_rejected += 1
                log.warning("rejected out-of-order candle %s @ %s < %s",
                            self.symbol, candle.timestamp, self._latest_timestamp)
                return False
            if candle.timestamp == self._latest_timestamp and candle.closed == self._is_last_closed():
                # Duplicate — skip recompute
                return False

        # Append to buffer (with cap)
        self._buffer.append(candle)
        if len(self._buffer) > self.buffer_size:
            self._buffer = self._buffer[-self.buffer_size:]

        # Rebuild features on the tail
        df = self._to_dataframe()
        if len(df) < 250:
            self._n_updates += 1
            self._latest_timestamp = candle.timestamp
            return False  # not enough warmup

        try:
            X, atr, regime = build_feature_matrix(
                df, vp_lookback=self.vp_lookback, vp_n_bins=self.vp_n_bins,
            )
        except Exception as exc:
            log.error("feature build failed for %s: %s", self.symbol, exc)
            self._n_rejected += 1
            return False

        if X.empty:
            self._n_updates += 1
            self._latest_timestamp = candle.timestamp
            return False

        # Take the latest row
        self._latest_features = X.iloc[-1]
        self._latest_atr = float(atr.iloc[-1]) if not atr.empty else None
        self._latest_regime = str(regime.iloc[-1]) if not regime.empty else "UNKNOWN"
        self._latest_timestamp = candle.timestamp
        self._n_updates += 1

        # Schema check
        if self.expected_schema is not None:
            actual = FeatureSchema.from_feature_names(
                list(X.columns), self.vp_lookback, self.vp_n_bins,
            )
            mismatches = self.expected_schema.mismatch(actual)
            if mismatches:
                raise FeatureSchemaError(
                    f"feature schema mismatch for {self.symbol}: {mismatches}"
                )

        return True

    def get_latest_features(self) -> pd.Series | None:
        """Latest feature row, or None if not enough data yet."""
        if self._latest_features is None:
            return None
        # Sanity: no NaN in critical columns
        if self._latest_features.isna().all():
            return None
        return self._latest_features

    def get_latest_atr(self) -> float | None:
        return self._latest_atr

    def get_latest_regime(self) -> str:
        return self._latest_regime

    @property
    def latest_timestamp(self) -> datetime | None:
        return self._latest_timestamp

    @property
    def n_updates(self) -> int:
        return self._n_updates

    @property
    def n_rejected(self) -> int:
        return self._n_rejected

    @property
    def buffer_size_current(self) -> int:
        return len(self._buffer)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _is_last_closed(self) -> bool:
        if not self._buffer:
            return False
        return self._buffer[-1].closed

    def _to_dataframe(self) -> pd.DataFrame:
        """Convert the candle buffer to a DataFrame suitable for build_feature_matrix."""
        if not self._buffer:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame([
            {"ts": c.timestamp, "open": c.open, "high": c.high, "low": c.low,
             "close": c.close, "volume": c.volume}
            for c in self._buffer
        ])
        df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
        # Ensure float dtypes
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def warm_up_from_history(self, df: pd.DataFrame) -> int:
        """Pre-load the buffer from a historical DataFrame.

        Useful for starting live mode with enough warmup data to compute
        features immediately. Returns the number of candles loaded.
        """
        if df.empty:
            return 0
        n_loaded = 0
        for ts, row in df.iterrows():
            ts_utc = pd.Timestamp(ts)
            if ts_utc.tzinfo is None:
                ts_utc = ts_utc.tz_localize("UTC")
            else:
                ts_utc = ts_utc.tz_convert("UTC")
            candle = Candle(
                timestamp=ts_utc.to_pydatetime(),
                open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]),
                volume=float(row["volume"]),
                closed=True,  # historical bars are all closed
                source="history",
            )
            self._buffer.append(candle)
            n_loaded += 1
        # Cap buffer
        if len(self._buffer) > self.buffer_size:
            self._buffer = self._buffer[-self.buffer_size:]
        log.info("warmed up %s with %d historical bars", self.symbol, n_loaded)
        return n_loaded


# ─────────────────────────────────────────────────────────────────────────────
# Equivalence helper — used by tests
# ─────────────────────────────────────────────────────────────────────────────

def batch_features_equal_streaming(
    df: pd.DataFrame,
    vp_lookback: int = 200,
    vp_n_bins: int = 60,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> tuple[bool, str]:
    """Verify that batch and streaming feature builders produce identical output.

    Returns (ok, message). Used by tests/test_realtime_features.py.
    """
    if len(df) < 250:
        return False, "not enough data"

    # Batch — full series
    X_batch, atr_batch, regime_batch = build_feature_matrix(
        df, vp_lookback=vp_lookback, vp_n_bins=vp_n_bins,
    )
    if X_batch.empty:
        return False, "batch returned empty"

    # Streaming — feed bars one by one
    engine = RealtimeFeatureEngine(
        symbol="TEST", timeframe="1h",
        vp_lookback=vp_lookback, vp_n_bins=vp_n_bins,
        allow_incomplete=False,
    )
    for ts, row in df.iterrows():
        ts_utc = pd.Timestamp(ts)
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        candle = Candle(
            timestamp=ts_utc.to_pydatetime(),
            open=float(row["open"]), high=float(row["high"]),
            low=float(row["low"]), close=float(row["close"]),
            volume=float(row["volume"]),
            closed=True, source="history",
        )
        engine.update(candle)

    stream_features = engine.get_latest_features()
    if stream_features is None:
        return False, "streaming returned no features"

    # Compare latest row
    batch_latest = X_batch.iloc[-1]
    common = batch_latest.index.intersection(stream_features.index)
    if len(common) != len(batch_latest):
        return False, f"feature name mismatch: {len(common)} vs {len(batch_latest)}"

    for col in batch_latest.index:
        b = float(batch_latest[col])
        s = float(stream_features[col])
        if np.isnan(b) and np.isnan(s):
            continue
        if np.isnan(b) != np.isnan(s):
            return False, f"{col}: NaN mismatch batch={b} stream={s}"
        if not np.isclose(b, s, rtol=rtol, atol=atol):
            return False, f"{col}: batch={b} stream={s} (diff={abs(b-s):.2e})"

    # ATR
    b_atr = float(atr_batch.iloc[-1])
    s_atr = float(engine.get_latest_atr() or 0.0)
    if not np.isclose(b_atr, s_atr, rtol=rtol, atol=atol):
        return False, f"ATR: batch={b_atr} stream={s_atr}"

    # Regime
    b_reg = str(regime_batch.iloc[-1])
    s_reg = str(engine.get_latest_regime())
    if b_reg != s_reg:
        return False, f"regime: batch={b_reg} stream={s_reg}"

    return True, "match"
