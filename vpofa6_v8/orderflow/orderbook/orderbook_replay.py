"""
VPOFA6 V8 — Order book replay engine.

Useful for backtesting strategies that need a realistic L2 walk-forward
simulation. The replayer applies a sorted list of
:class:`OrderBookUpdate` objects to an :class:`OrderBook`, optionally
calling a callback after each update.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

from vpofa6_v8.orderflow.orderbook.orderbook import (
    OrderBook,
    OrderBookSnapshot,
    OrderBookUpdate,
)

logger = logging.getLogger(__name__)


class OrderBookReplay:
    """
    Replay historical L2 updates.

    The replayer maintains an internal :class:`OrderBook` and exposes
    per-timestamp snapshots for backtesting. Updates must be supplied
    in chronological order; if they are not, call :meth:`sort_updates`
    first.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol: str = symbol
        self._book: OrderBook = OrderBook(symbol=symbol)
        self._updates: list[OrderBookUpdate] = []
        # ts -> snapshot index for O(log N) time lookup
        self._ts_index: list[str] = []
        self._snapshots: list[OrderBookSnapshot] = []

    # ── ingestion ────────────────────────────────────────────────────────
    def load(self, updates: list[OrderBookUpdate]) -> None:
        """Load updates (will be sorted by ts)."""
        self._updates = self.sort_updates(updates)
        self._ts_index = []
        self._snapshots = []
        self._book = OrderBook(symbol=self.symbol)

    @staticmethod
    def sort_updates(updates: list[OrderBookUpdate]) -> list[OrderBookUpdate]:
        """Return ``updates`` sorted by ``ts``."""
        return sorted(updates, key=lambda u: u.ts)

    # ── replay ───────────────────────────────────────────────────────────
    def replay(
        self,
        updates: Optional[list[OrderBookUpdate]] = None,
        callback: Optional[Callable[[OrderBookSnapshot, OrderBookUpdate], None]] = None,
        snapshot_every: int = 1,
    ) -> list[OrderBookSnapshot]:
        """
        Replay all loaded (or supplied) updates.

        Parameters
        ----------
        updates
            If supplied, replaces the loaded update list.
        callback
            Called after each update with ``(snapshot, update)``.
        snapshot_every
            Persist a snapshot every N updates. Default 1 (every update).

        Returns the list of snapshots taken during replay.
        """
        if updates is not None:
            self.load(updates)
        snapshots: list[OrderBookSnapshot] = []
        for i, upd in enumerate(self._updates):
            self._book.update(upd)
            if snapshot_every > 0 and (i % snapshot_every == 0):
                snap = self._book.snapshot(depth=10)
                snapshots.append(snap)
                self._snapshots.append(snap)
                self._ts_index.append(snap.ts)
                if callback is not None:
                    try:
                        callback(snap, upd)
                    except Exception as exc:
                        logger.warning("Replay callback failed: %s", exc)
        return snapshots

    def snapshot_at_time(self, ts: str) -> Optional[OrderBookSnapshot]:
        """Return the most recent snapshot at or before ``ts``.

        Linear scan because snapshots are typically a few thousand at most.
        For very large replay logs, swap to ``bisect`` over a sorted list.
        """
        if not self._snapshots:
            return None
        target = ts
        result: Optional[OrderBookSnapshot] = None
        for snap, snap_ts in zip(self._snapshots, self._ts_index):
            if snap_ts <= target:
                result = snap
            else:
                break
        return result

    @property
    def book(self) -> OrderBook:
        return self._book

    @property
    def snapshots(self) -> list[OrderBookSnapshot]:
        return list(self._snapshots)


__all__ = ["OrderBookReplay"]
