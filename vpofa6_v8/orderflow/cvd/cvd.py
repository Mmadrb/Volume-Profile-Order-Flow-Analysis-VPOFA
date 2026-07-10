"""
VPOFA6 V8 — Cumulative Volume Delta (CVD) analyzer.

CVD = cumulative sum of (buy_volume - sell_volume) over time. It is the
single most important order-flow indicator: when price makes a new high
but CVD does not (bearish divergence) the up-move is suspect, and vice
versa.

**CRITICAL (V8 quality requirement #6)**: CVD is computed from the
aggressor side reported by the venue on each tick, NEVER from candle
heuristics such as ``close > open => buy``. The :meth:`compute_realtime`
method takes :class:`Tick` objects whose ``side`` field is the venue's
verdict; :meth:`compute_from_footprint` uses a :class:`FootprintChart`
that itself was built from real aggressor-side ticks.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from vpofa6_v8.orderflow.footprint.footprint import FootprintChart
from vpofa6_v8.orderflow.tick.tick_processor import Tick

logger = logging.getLogger(__name__)


@dataclass
class Divergence:
    """A detected CVD-vs-price divergence."""
    ts: str
    type: str               # "bullish" | "bearish"
    strength: float         # 0..1 magnitude
    description: str
    price_window: tuple[float, float] = (0.0, 0.0)
    cvd_window: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "type": self.type,
            "strength": self.strength,
            "description": self.description,
            "price_window": list(self.price_window),
            "cvd_window": list(self.cvd_window),
        }


class CVDAnalyzer:
    """Compute CVD from ticks or footprint bars and detect divergences."""

    def __init__(self) -> None:
        self._last_cvd: Optional[pd.Series] = None

    # ── realtime computation ─────────────────────────────────────────────
    def compute_realtime(self, ticks: list[Tick]) -> pd.Series:
        """
        Compute CVD from a list of :class:`Tick` objects.

        Returns a pandas Series indexed by tick timestamp; each value is
        the cumulative (buy_volume - sell_volume) up to and including
        that tick.
        """
        if not ticks:
            return pd.Series(dtype=np.float64)
        rows = []
        for t in ticks:
            delta = 0.0
            if t.side == "buy":
                delta = t.volume
            elif t.side == "sell":
                delta = -t.volume
            # 'unknown' ticks contribute 0 — they are not summed into CVD.
            rows.append({"ts": pd.Timestamp(t.ts), "delta": delta})
        df = pd.DataFrame(rows)
        df = df.sort_values("ts").reset_index(drop=True)
        df["cvd"] = df["delta"].cumsum()
        cvd = df.set_index("ts")["cvd"]
        self._last_cvd = cvd
        return cvd

    # ── footprint computation ────────────────────────────────────────────
    def compute_from_footprint(self, chart: FootprintChart) -> pd.Series:
        """
        Compute CVD from a :class:`FootprintChart`.

        Each :class:`FootprintBar` already contains ``delta`` = buy_vol -
        sell_vol aggregated from real aggressor-side ticks, so this is
        equivalent to :meth:`compute_realtime` over the same tick stream.
        """
        if not chart.bars:
            return pd.Series(dtype=np.float64)
        ts = [pd.Timestamp(b.ts) for b in chart.bars]
        deltas = [b.delta for b in chart.bars]
        cvd = pd.Series(np.cumsum(deltas), index=ts, name="cvd")
        cvd.index.name = "ts"
        self._last_cvd = cvd
        return cvd

    # ── divergence detection ─────────────────────────────────────────────
    def detect_divergence(
        self,
        cvd: pd.Series,
        price: pd.Series,
        window: int = 20,
    ) -> list[Divergence]:
        """
        Detect bullish / bearish divergences between CVD and price.

        A **bullish** divergence occurs when price makes a lower low
        within the last ``window`` bars but CVD makes a higher low.

        A **bearish** divergence occurs when price makes a higher high
        within the last ``window`` bars but CVD makes a lower high.

        Returns a list of :class:`Divergence` records sorted by timestamp.
        """
        if len(cvd) < window or len(price) < window:
            return []
        # Align indices
        common = cvd.index.intersection(price.index)
        if len(common) < window:
            return []
        cvd = cvd.loc[common]
        price = price.loc[common]
        out: list[Divergence] = []
        for i in range(window, len(cvd)):
            cvd_window = cvd.iloc[i - window:i + 1]
            price_window = price.iloc[i - window:i + 1]
            # Find local minima/maxima in price
            p_idx = price_window.index
            p_vals = price_window.values
            c_vals = cvd_window.values
            # Use simple peak detection: argmin / argmax within the window
            p_argmin = int(np.argmin(p_vals))
            p_argmax = int(np.argmax(p_vals))
            c_argmin = int(np.argmin(c_vals))
            c_argmax = int(np.argmax(c_vals))
            # Bullish divergence: price lower-low, CVD higher-low
            # The most recent low must be the lowest in price but CVD's
            # corresponding low must be higher than the prior low.
            if p_argmin > 0 and p_argmin == len(p_vals) - 1:
                # The most recent price is the lowest in window
                prior_low_idx = int(np.argmin(p_vals[:-1]))
                prior_cvd_at_low = c_vals[prior_low_idx]
                cur_cvd_at_low = c_vals[-1]
                if cur_cvd_at_low > prior_cvd_at_low:
                    strength = float(min(1.0, abs(cur_cvd_at_low - prior_cvd_at_low)
                                         / (abs(prior_cvd_at_low) + 1e-9)))
                    out.append(Divergence(
                        ts=str(p_idx[-1]),
                        type="bullish",
                        strength=strength,
                        description=(
                            f"Price lower low ({p_vals[prior_low_idx]:.4f} -> {p_vals[-1]:.4f}) "
                            f"but CVD higher low ({prior_cvd_at_low:.4f} -> {cur_cvd_at_low:.4f})"
                        ),
                        price_window=(float(p_vals[prior_low_idx]), float(p_vals[-1])),
                        cvd_window=(float(prior_cvd_at_low), float(cur_cvd_at_low)),
                    ))
            # Bearish divergence: price higher-high, CVD lower-high
            if p_argmax > 0 and p_argmax == len(p_vals) - 1:
                prior_high_idx = int(np.argmax(p_vals[:-1]))
                prior_cvd_at_high = c_vals[prior_high_idx]
                cur_cvd_at_high = c_vals[-1]
                if cur_cvd_at_high < prior_cvd_at_high:
                    strength = float(min(1.0, abs(prior_cvd_at_high - cur_cvd_at_high)
                                         / (abs(prior_cvd_at_high) + 1e-9)))
                    out.append(Divergence(
                        ts=str(p_idx[-1]),
                        type="bearish",
                        strength=strength,
                        description=(
                            f"Price higher high ({p_vals[prior_high_idx]:.4f} -> {p_vals[-1]:.4f}) "
                            f"but CVD lower high ({prior_cvd_at_high:.4f} -> {cur_cvd_at_high:.4f})"
                        ),
                        price_window=(float(p_vals[prior_high_idx]), float(p_vals[-1])),
                        cvd_window=(float(prior_cvd_at_high), float(cur_cvd_at_high)),
                    ))
        return out


__all__ = ["Divergence", "CVDAnalyzer"]
