"""
VPOFA6 V8 — Footprint feature extractor.

Converts a :class:`FootprintChart` into a DataFrame of ML-ready features
describing the auction dynamics of each bar:

  * ``delta_imbalance``           — delta / total_volume.
  * ``cumulative_delta``          — running sum of delta.
  * ``poc_to_close_distance``     — |close - poc| / range.
  * ``value_area_position``       — where close sits within VA (-1=low, +1=high).
  * ``stack_imbalances``          — count of consecutive levels with strong
                                    buy- or sell-side imbalance.
  * ``absorption_ratio``          — fraction of high-volume levels where
                                    delta opposes the bar's net delta
                                    (passive absorption).
  * ``exhaustion_ratio``          — fraction of high-volume levels at the
                                    extremes where delta flipped vs prior bar.
  * ``delta_divergence``          — +1 if price up but delta down (bearish),
                                    -1 if price down but delta up (bullish).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from vpofa6_v8.orderflow.footprint.footprint import FootprintBar, FootprintChart

logger = logging.getLogger(__name__)


class FootprintFeatureExtractor:
    """Extract per-bar features from a :class:`FootprintChart`."""

    def __init__(
        self,
        imbalance_threshold: float = 0.70,    # level is "imbalanced" if buy/total >= this OR <= 1-this
        high_volume_pct: float = 0.80,        # levels above this percentile are "high volume"
        min_stack_len: int = 3,               # consecutive levels required to count a stack
    ) -> None:
        self.imbalance_threshold: float = imbalance_threshold
        self.high_volume_pct: float = high_volume_pct
        self.min_stack_len: int = min_stack_len

    # ── public API ───────────────────────────────────────────────────────
    def extract(self, chart: FootprintChart) -> pd.DataFrame:
        """Return a DataFrame indexed by bar ts with one row per bar."""
        rows: list[dict] = []
        prev_bar: Optional[FootprintBar] = None
        for i, bar in enumerate(chart.bars):
            rows.append(self._extract_bar(bar, prev_bar, i))
            prev_bar = bar
        df = pd.DataFrame(rows)
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            df = df.set_index("ts")
        return df

    # ── per-bar ──────────────────────────────────────────────────────────
    def _extract_bar(
        self,
        bar: FootprintBar,
        prev_bar: Optional[FootprintBar],
        idx: int,
    ) -> dict:
        total = bar.total_volume or 1.0
        delta_imbalance = bar.delta / total
        range_ = (bar.high - bar.low) or 1e-9
        poc_to_close_distance = abs(bar.close - (bar.poc_price or bar.close)) / range_

        # Value-area position: where does close sit relative to VA?
        if bar.value_area_high is not None and bar.value_area_low is not None:
            va_range = (bar.value_area_high - bar.value_area_low) or 1e-9
            value_area_position = (bar.close - bar.value_area_low) / va_range - 0.5
            value_area_position = max(-1.0, min(1.0, value_area_position * 2.0))
        else:
            value_area_position = 0.0

        # Stack imbalances: count of consecutive levels where one side dominates.
        stack_imbalances = self._count_stack_imbalances(bar)

        # Absorption ratio: among high-volume levels, what fraction saw delta
        # opposite to the bar's net delta?
        absorption_ratio = self._absorption_ratio(bar)

        # Exhaustion ratio: among extreme (top/bottom 20%) levels, what fraction
        # saw delta flip vs prior bar?
        exhaustion_ratio = self._exhaustion_ratio(bar, prev_bar)

        # Delta divergence: price up but delta down (bearish), price down but delta up (bullish)
        delta_divergence = 0
        if prev_bar is not None:
            price_up = bar.close > prev_bar.close
            price_down = bar.close < prev_bar.close
            delta_down = bar.delta < prev_bar.delta
            delta_up = bar.delta > prev_bar.delta
            if price_up and delta_down:
                delta_divergence = -1   # bearish divergence
            elif price_down and delta_up:
                delta_divergence = 1    # bullish divergence

        return {
            "ts": bar.ts,
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "total_volume": bar.total_volume,
            "buy_volume": bar.buy_volume,
            "sell_volume": bar.sell_volume,
            "delta": bar.delta,
            "cumulative_delta": bar.cumulative_delta,
            "delta_imbalance": delta_imbalance,
            "poc_to_close_distance": poc_to_close_distance,
            "value_area_position": value_area_position,
            "value_area_high": bar.value_area_high,
            "value_area_low": bar.value_area_low,
            "poc_price": bar.poc_price,
            "stack_imbalances": stack_imbalances,
            "absorption_ratio": absorption_ratio,
            "exhaustion_ratio": exhaustion_ratio,
            "delta_divergence": delta_divergence,
            "tick_count": bar.tick_count,
            "bar_index": idx,
        }

    # ── helpers ──────────────────────────────────────────────────────────
    def _count_stack_imbalances(self, bar: FootprintBar) -> int:
        """Count runs of ``min_stack_len`` consecutive levels whose buy/sell
        ratio is above ``imbalance_threshold`` on the same side."""
        if not bar.stacks:
            return 0
        # stacks are sorted by price ascending
        max_run = 0
        current_run = 0
        current_side: Optional[str] = None
        for price, b, s, _ in bar.stacks:
            total = b + s
            if total <= 0:
                current_run = 0
                current_side = None
                continue
            ratio = b / total
            if ratio >= self.imbalance_threshold:
                side = "buy"
            elif ratio <= (1.0 - self.imbalance_threshold):
                side = "sell"
            else:
                side = None
            if side is None:
                current_run = 0
                current_side = None
                continue
            if side == current_side:
                current_run += 1
            else:
                current_run = 1
                current_side = side
            if current_run >= self.min_stack_len:
                max_run += 1
        return max_run

    def _absorption_ratio(self, bar: FootprintBar) -> float:
        """Fraction of high-volume levels where delta opposes the bar's
        net delta (i.e. aggressive flow was absorbed)."""
        if not bar.stacks:
            return 0.0
        qtys = [b + s for _, b, s, _ in bar.stacks]
        if not qtys:
            return 0.0
        threshold = float(np.percentile(qtys, self.high_volume_pct * 100))
        high_levels = [(b, s) for _, b, s, _ in bar.stacks if (b + s) >= threshold]
        if not high_levels:
            return 0.0
        bar_delta = bar.delta
        opposing = 0
        for b, s in high_levels:
            lvl_delta = b - s
            if (bar_delta > 0 and lvl_delta < 0) or (bar_delta < 0 and lvl_delta > 0):
                opposing += 1
        return opposing / len(high_levels)

    def _exhaustion_ratio(
        self, bar: FootprintBar, prev_bar: Optional[FootprintBar]
    ) -> float:
        """Fraction of extreme levels where delta flipped vs the prior bar."""
        if prev_bar is None or not bar.stacks:
            return 0.0
        prev_map = {p: (b, s) for p, b, s, _ in prev_bar.stacks}
        prices = [p for p, _, _, _ in bar.stacks]
        if not prices:
            return 0.0
        high_pct = float(np.percentile(prices, 80))
        low_pct = float(np.percentile(prices, 20))
        extreme_levels = [(p, b, s) for p, b, s, _ in bar.stacks
                          if p >= high_pct or p <= low_pct]
        if not extreme_levels:
            return 0.0
        flipped = 0
        for p, b, s in extreme_levels:
            cur_delta = b - s
            prev = prev_map.get(p)
            if prev is None:
                continue
            prev_delta = prev[0] - prev[1]
            if (cur_delta > 0 and prev_delta < 0) or (cur_delta < 0 and prev_delta > 0):
                flipped += 1
        return flipped / len(extreme_levels)


__all__ = ["FootprintFeatureExtractor"]
