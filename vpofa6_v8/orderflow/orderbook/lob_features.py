"""
VPOFA6 V8 — Limit-Order-Book (LOB) feature extractor.

Converts an :class:`OrderBookSnapshot` plus a rolling history of prior
snapshots into a feature vector suitable for ML models (DeepLOB,
PatchTST, etc.) and rule-based strategies.

All features are documented inline. The extractor is stateless —
callers maintain the history buffer.
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd

from vpofa6_v8.orderflow.orderbook.orderbook import OrderBookSnapshot

logger = logging.getLogger(__name__)


class LOBFeatureExtractor:
    """
    Extract a comprehensive set of L2 features from a snapshot.

    The extractor accepts a current snapshot and an optional history of
    prior snapshots (most-recent-last). Features that require history
    (e.g. OFI = order-flow imbalance) use the supplied history.
    """

    def __init__(self, depth: int = 10) -> None:
        self.depth: int = depth

    # ── public API ───────────────────────────────────────────────────────
    def extract(
        self,
        snapshot: OrderBookSnapshot,
        history: Optional[list[OrderBookSnapshot]] = None,
    ) -> dict[str, float]:
        """
        Extract features.

        Parameters
        ----------
        snapshot
            Current L2 snapshot.
        history
            Optional list of prior snapshots (oldest first). At least 2
            snapshots are required for OFI and slope-change features.

        Returns
        -------
        dict[str, float]
            Feature name -> value. All values are floats.
        """
        features: dict[str, float] = {}
        bids = snapshot.bids[:self.depth]
        asks = snapshot.asks[:self.depth]

        # ── top-of-book ──────────────────────────────────────────────
        features["best_bid"] = float(bids[0][0]) if bids else 0.0
        features["best_ask"] = float(asks[0][0]) if asks else 0.0
        features["best_bid_qty"] = float(bids[0][1]) if bids else 0.0
        features["best_ask_qty"] = float(asks[0][1]) if asks else 0.0

        # ── spread / mid ─────────────────────────────────────────────
        spread = (features["best_ask"] - features["best_bid"]) if bids and asks else 0.0
        features["bid_ask_spread"] = float(spread)
        features["mid_price"] = (
            (features["best_bid"] + features["best_ask"]) / 2.0 if bids and asks else 0.0
        )

        # ── microprice ───────────────────────────────────────────────
        bq = features["best_bid_qty"]
        aq = features["best_ask_qty"]
        features["microprice"] = (
            (bq * features["best_ask"] + aq * features["best_bid"]) / (bq + aq)
            if (bq + aq) > 0 else features["mid_price"]
        )
        features["weighted_mid"] = features["microprice"]   # top-level weighted mid == microprice

        # ── imbalance ────────────────────────────────────────────────
        features["imbalance_top1"] = self._imbalance(bids[:1], asks[:1])
        features["imbalance_top5"] = self._imbalance(bids[:5], asks[:5])
        features["imbalance_top10"] = self._imbalance(bids[:10], asks[:10])
        features["queue_imbalance"] = self._queue_imbalance(bids[:1], asks[:1])

        # ── depth & ladder metrics ───────────────────────────────────
        bid_qtys = [q for _, q in bids]
        ask_qtys = [q for _, q in asks]
        bid_total = float(sum(bid_qtys))
        ask_total = float(sum(ask_qtys))
        features["bid_total_qty"] = bid_total
        features["ask_total_qty"] = ask_total
        features["depth_ratio"] = (
            bid_total / ask_total if ask_total > 0 else 0.0
        )
        features["weighted_imbalance"] = self._weighted_imbalance(bids, asks)
        features["slope"] = float(self._slope(bid_qtys) - self._slope(ask_qtys))
        features["density"] = (
            (bid_total + ask_total) / max(1, len(bid_qtys) + len(ask_qtys))
        )
        features["asymmetry"] = (
            (bid_total - ask_total) / (bid_total + ask_total)
            if (bid_total + ask_total) > 0 else 0.0
        )

        # ── order-flow imbalance (OFI) ──────────────────────────────
        # OFI = change in bid_qty - change in ask_qty between snapshots.
        if history and len(history) >= 1:
            prev = history[-1]
            prev_bids = {p: q for p, q in prev.bids[:self.depth]}
            prev_asks = {p: q for p, q in prev.asks[:self.depth]}
            cur_bids = {p: q for p, q in bids}
            cur_asks = {p: q for p, q in asks}
            d_bid = sum(cur_bids.get(p, 0.0) - prev_bids.get(p, 0.0) for p in set(cur_bids) | set(prev_bids))
            d_ask = sum(cur_asks.get(p, 0.0) - prev_asks.get(p, 0.0) for p in set(cur_asks) | set(prev_asks))
            features["ofi"] = float(d_bid - d_ask)
        else:
            features["ofi"] = 0.0

        return features

    # ── private helpers ──────────────────────────────────────────────────
    @staticmethod
    def _imbalance(bids: list[tuple[float, float]],
                   asks: list[tuple[float, float]]) -> float:
        bid_qty = sum(q for _, q in bids)
        ask_qty = sum(q for _, q in asks)
        total = bid_qty + ask_qty
        return float((bid_qty - ask_qty) / total) if total > 0 else 0.0

    @staticmethod
    def _queue_imbalance(bids: list[tuple[float, float]],
                         asks: list[tuple[float, float]]) -> float:
        """Queue imbalance: 1 if bid_qty > ask_qty else -1 (0 if equal)."""
        if not bids or not asks:
            return 0.0
        bid_qty = bids[0][1]
        ask_qty = asks[0][1]
        if bid_qty > ask_qty:
            return 1.0
        if bid_qty < ask_qty:
            return -1.0
        return 0.0

    @staticmethod
    def _weighted_imbalance(bids: list[tuple[float, float]],
                            asks: list[tuple[float, float]]) -> float:
        """Distance-weighted imbalance: closer levels contribute more."""
        if not bids or not asks:
            return 0.0
        max_levels = max(len(bids), len(asks))
        weights = [1.0 / (i + 1) for i in range(max_levels)]
        bid_weighted = sum(w * q for w, (_, q) in zip(weights, bids))
        ask_weighted = sum(w * q for w, (_, q) in zip(weights, asks))
        total = bid_weighted + ask_weighted
        return float((bid_weighted - ask_weighted) / total) if total > 0 else 0.0

    @staticmethod
    def _slope(qtys: list[float]) -> float:
        if len(qtys) < 2:
            return 0.0
        x = np.arange(len(qtys), dtype=np.float64)
        y = np.asarray(qtys, dtype=np.float64)
        denom = (x * x).sum() - x.sum() ** 2 / len(x)
        if denom == 0:
            return 0.0
        return float(((x * y).sum() - x.sum() * y.sum() / len(x)) / denom)

    # ── batch helper ─────────────────────────────────────────────────────
    def extract_frame(
        self,
        snapshots: list[OrderBookSnapshot],
    ) -> pd.DataFrame:
        """Extract features for a sequence of snapshots, returning a DataFrame."""
        rows: list[dict[str, float]] = []
        for i, snap in enumerate(snapshots):
            history = snapshots[:i]
            rows.append(self.extract(snap, history))
        return pd.DataFrame(rows)


__all__ = ["LOBFeatureExtractor"]
