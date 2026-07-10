"""
VPOFA6 V8 — Execution algorithms for large parent orders.

Each algorithm is implemented as an **async generator** that yields child
:class:`Order` objects. The caller (typically :class:`ExecutionEngine`)
dispatches each child order, waits the prescribed interval, then pulls
the next child. This lets the engine interleave algorithmic slicing with
order management, retries, and risk checks.

Implemented algorithms
----------------------
* :func:`twap`                       — time-sliced TWAP.
* :func:`vwap`                       — volume-weighted participation.
* :func:`pov`                        — percent-of-volume.
* :func:`implementation_shortfall`   — urgency/impact trade-off.
* :func:`iceberg`                    — hide true size by slicing into visible clips.

All algorithms assume the parent order's ``quantity`` is positive. For
sell orders, set ``parent.side = Side.SELL`` and the child orders inherit
the side.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator, Optional

import pandas as pd

from vpofa6_v8.execution.adapters.base_adapter import Order, OrderType, Side, TimeInForce

logger = logging.getLogger(__name__)


@dataclass
class AlgorithmConfig:
    """Common tuning knobs shared by every algorithm."""
    min_slice_size: float = 0.0          # skip slices below this qty
    max_slice_pct: float = 0.30          # no child > 30% of parent
    randomise_pct: float = 0.0           # 0..1 — add noise to slice size


# ─────────────────────────────────────────────────────────────────────────────
# TWAP
# ─────────────────────────────────────────────────────────────────────────────
async def twap(
    parent: Order,
    slices: int = 10,
    interval: float = 5.0,
    config: Optional[AlgorithmConfig] = None,
) -> AsyncIterator[Order]:
    """Time-Weighted Average Price — split ``parent`` into ``slices`` equal
    child orders, dispatched every ``interval`` seconds."""
    config = config or AlgorithmConfig()
    if slices < 1:
        raise ValueError("slices must be >= 1")
    base = parent.quantity / slices
    remaining = parent.quantity
    for i in range(slices):
        if i == slices - 1:
            qty = remaining
        else:
            qty = min(base, remaining * config.max_slice_pct)
            qty = max(qty, 0.0)
        if qty <= 0:
            break
        if config.min_slice_size > 0 and qty < config.min_slice_size:
            break
        child = _make_child(parent, qty, suffix=f"twap-{i+1}/{slices}")
        yield child
        remaining -= qty
        if remaining <= 0:
            break
        if i < slices - 1:
            await asyncio.sleep(interval)


# ─────────────────────────────────────────────────────────────────────────────
# VWAP
# ─────────────────────────────────────────────────────────────────────────────
async def vwap(
    parent: Order,
    participation_rate: float = 0.10,
    historical_volume_profile: Optional[pd.Series] = None,
    interval: float = 60.0,
    config: Optional[AlgorithmConfig] = None,
) -> AsyncIterator[Order]:
    """Volume-Weighted Average Price — participate at up to
    ``participation_rate`` of market volume per ``interval``.

    ``historical_volume_profile`` is an optional pandas Series indexed by
    intraday bucket (e.g. ``"09:30"``) giving the typical fraction of
    daily volume for that bucket. When supplied, the algorithm front-loads
    slices into high-volume periods.
    """
    config = config or AlgorithmConfig()
    if not 0 < participation_rate <= 1.0:
        raise ValueError("participation_rate must be in (0, 1]")
    # Default profile: uniform across 13 buckets (09:30-16:00 hourly)
    if historical_volume_profile is None:
        profile = pd.Series([1.0] * 13, index=[f"{9 + i}:00" for i in range(13)])
    else:
        profile = historical_volume_profile.copy()
    total_weight = float(profile.sum())
    remaining = parent.quantity
    for i, (bucket, weight) in enumerate(profile.items()):
        if remaining <= 0:
            break
        target_qty = parent.quantity * (weight / total_weight) * participation_rate
        target_qty = min(target_qty, remaining)
        target_qty = max(target_qty, 0.0)
        if config.min_slice_size > 0 and target_qty < config.min_slice_size:
            continue
        if target_qty <= 0:
            continue
        child = _make_child(parent, target_qty, suffix=f"vwap-{bucket}")
        yield child
        remaining -= target_qty
        if i < len(profile) - 1:
            await asyncio.sleep(interval)
    if remaining > 0:
        yield _make_child(parent, remaining, suffix="vwap-tail")


# ─────────────────────────────────────────────────────────────────────────────
# POV — Percent of Volume
# ─────────────────────────────────────────────────────────────────────────────
async def pov(
    parent: Order,
    participation_rate: float = 0.10,
    interval: float = 5.0,
    market_volume_fn=None,
    config: Optional[AlgorithmConfig] = None,
) -> AsyncIterator[Order]:
    """Percent-of-Volume — every ``interval`` seconds, place a child order
    sized at ``participation_rate`` of the volume observed in the previous
    interval.

    ``market_volume_fn(interval_seconds) -> float`` is a callable returning
    the market volume over the last interval. If not provided, defaults to
    1000 shares/contract per interval (uniform assumption).
    """
    config = config or AlgorithmConfig()
    if not 0 < participation_rate <= 1.0:
        raise ValueError("participation_rate must be in (0, 1]")
    if market_volume_fn is None:
        market_volume_fn = lambda _interval: 1000.0
    remaining = parent.quantity
    slice_idx = 0
    while remaining > 0:
        slice_idx += 1
        mkt_vol = float(market_volume_fn(interval) or 0.0)
        target = min(remaining, mkt_vol * participation_rate)
        if target <= 0:
            target = min(remaining, config.min_slice_size or 1.0)
        target = min(target, remaining)
        if target <= 0:
            break
        if config.min_slice_size > 0 and target < config.min_slice_size and target < remaining:
            # accumulate until we clear min_slice_size
            await asyncio.sleep(interval)
            continue
        child = _make_child(parent, target, suffix=f"pov-{slice_idx}")
        yield child
        remaining -= target
        if remaining > 0:
            await asyncio.sleep(interval)


# ─────────────────────────────────────────────────────────────────────────────
# Implementation Shortfall
# ─────────────────────────────────────────────────────────────────────────────
async def implementation_shortfall(
    parent: Order,
    alpha: float = 1.0,
    interval: float = 5.0,
    config: Optional[AlgorithmConfig] = None,
) -> AsyncIterator[Order]:
    """Implementation Shortfall — trade off urgency vs. market impact.

    ``alpha`` controls the urgency:
      * ``alpha = 0`` — minimum impact (slice infinitely thin, slowest).
      * ``alpha = 1`` — neutral.
      * ``alpha > 1`` — high urgency (front-load).

    The remaining quantity ``Q`` after ``k`` slices of total ``K`` is
    dispatched in slices proportional to ``(remaining/parent_qty) ** alpha``.
    """
    config = config or AlgorithmConfig()
    remaining = parent.quantity
    K = max(1, int(math.ceil(parent.quantity / max(1e-9, parent.quantity * 0.05))))
    for k in range(K):
        if remaining <= 0:
            break
        weight = (remaining / parent.quantity) ** alpha
        # Normalise: integrate weight over remaining steps
        future_weight = sum((remaining / parent.quantity) ** alpha
                            for _ in range(K - k))
        if future_weight <= 0:
            qty = remaining
        else:
            qty = parent.quantity * (weight / max(K, 1))
        qty = min(qty, remaining)
        if qty <= 0:
            break
        if config.min_slice_size > 0 and qty < config.min_slice_size and qty < remaining:
            qty = config.min_slice_size
        qty = min(qty, remaining)
        child = _make_child(parent, qty, suffix=f"is-{k+1}/{K}")
        yield child
        remaining -= qty
        if remaining > 0:
            await asyncio.sleep(interval)


# ─────────────────────────────────────────────────────────────────────────────
# Iceberg
# ─────────────────────────────────────────────────────────────────────────────
async def iceberg(
    parent: Order,
    visible_size: float,
    interval: float = 1.0,
    config: Optional[AlgorithmConfig] = None,
) -> AsyncIterator[Order]:
    """Iceberg — submit ``visible_size`` clips until the parent is filled.

    Each child order is a LIMIT order at the parent's limit price (or a
    MARKET order if the parent is a market order). The clip size is
    ``visible_size`` for all but the final clip.
    """
    config = config or AlgorithmConfig()
    if visible_size <= 0:
        raise ValueError("visible_size must be > 0")
    remaining = parent.quantity
    clip_idx = 0
    while remaining > 0:
        clip_idx += 1
        qty = min(visible_size, remaining)
        child = _make_child(parent, qty, suffix=f"ice-{clip_idx}")
        yield child
        remaining -= qty
        if remaining > 0:
            await asyncio.sleep(interval)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _make_child(parent: Order, qty: float, suffix: str = "") -> Order:
    """Clone ``parent`` with a new client_order_id and quantity ``qty``."""
    coid = f"{parent.client_order_id}-{suffix}" if suffix else parent.client_order_id
    return Order(
        client_order_id=coid,
        symbol=parent.symbol,
        side=parent.side,
        order_type=parent.order_type,
        quantity=qty,
        limit_price=parent.limit_price,
        stop_price=parent.stop_price,
        time_in_force=parent.time_in_force,
        reduce_only=parent.reduce_only,
        post_only=parent.post_only,
        venue=parent.venue,
        account=parent.account,
        tags={**parent.tags, "parent_coid": parent.client_order_id, "algo_suffix": suffix},
    )


__all__ = [
    "AlgorithmConfig",
    "twap",
    "vwap",
    "pov",
    "implementation_shortfall",
    "iceberg",
]
