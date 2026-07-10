"""
vpofa6.live.paper_broker — simulated broker for paper trading.

The paper broker is the v7 foundation for testing the full live stack
without risking real money. It implements the same interface as the real
broker (submit_order / cancel_order / fetch_open_orders / fetch_positions
/ fetch_balance) but executes against a realistic simulated environment:

  - Simulated starting balance (default $10,000 USDT)
  - Order lifecycle: submitted → accepted → [partially_filled] → filled
    | cancelled | rejected
  - Fees: taker fee per side (from costs.py)
  - Spread: half-spread paid on entry (live spread from ticker, or config estimate)
  - Slippage: k * ATR * sqrt(notional / ADV) — size-dependent
  - Funding: paid/received every 8h based on the live funding rate
  - Partial fills: optional, configurable fill ratio per order
  - Ledger integration: every closed trade is appended to fills.csv with source="paper"

The paper ledger is separate from the live ledger by the `source` column,
so reports can aggregate across both without double-counting.

This broker is DETERMINISTIC given the same inputs — no random fill logic
unless `random_partial_fills=True`. Tests rely on this.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any

from ..config import EXCHANGE_COSTS, TF_SPECS
from ..costs import half_spread_fraction, taker_fee
from ..security.schemas import (
    Order, Fill, OrderType, OrderSide, OrderStatus,
    Direction, TradeSource, TradeOutcome,
)
from ..observability.audit import audit
from ..observability.logging import get_logger
from ..observability.metrics import get_metrics

log = get_logger("vpofa6.live.paper_broker")


@dataclass
class PaperPosition:
    """Simulated open position."""
    symbol: str
    side: str  # "LONG" | "SHORT"
    size_frac: float  # |notional| / initial_equity
    entry_price: float
    amount: float  # base currency
    opened_at: datetime
    atr_at_entry: float = 0.0
    funding_paid: float = 0.0
    last_funding_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class PaperBalance:
    """Simulated account balance."""
    initial_equity: float = 10_000.0
    cash: float = 10_000.0
    realized_pnl: float = 0.0
    positions: dict[str, PaperPosition] = field(default_factory=dict)

    @property
    def equity(self) -> float:
        """Cash + unrealized PnL. Unrealized is computed on-demand by the broker."""
        return self.cash  # + unrealized (computed externally)

    def total_equity(self, mark_prices: dict[str, float]) -> float:
        """Equity at current mark prices."""
        unreal = 0.0
        for sym, pos in self.positions.items():
            if sym in mark_prices:
                if pos.side == "LONG":
                    unreal += (mark_prices[sym] - pos.entry_price) * pos.amount
                else:
                    unreal += (pos.entry_price - mark_prices[sym]) * pos.amount
        return self.cash + unreal


class PaperBroker:
    """Simulated broker for paper trading.

    Construct with starting balance, then submit/cancel orders as you would
    against a real exchange. The broker simulates fills, fees, spread,
    slippage, and funding.
    """

    def __init__(
        self,
        exchange: str = "binance",
        starting_equity: float = 10_000.0,
        leverage: float = 1.0,
        fill_latency_seconds: float = 0.5,
        partial_fill_probability: float = 0.0,
        random_partial_fills: bool = False,
    ):
        self.exchange = exchange
        self.balance = PaperBalance(initial_equity=starting_equity, cash=starting_equity)
        self.leverage = leverage
        self.fill_latency = fill_latency_seconds
        self.partial_fill_prob = partial_fill_probability
        self.random_partial_fills = random_partial_fills

        self._orders: dict[str, Order] = {}   # client_order_id → Order
        self._fills: dict[str, list[Fill]] = {}  # client_order_id → fills
        self._order_queue: asyncio.Queue[tuple[Order, dict]] | None = None
        self._running = False
        self._task: asyncio.Task | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._order_queue = asyncio.Queue()
        self._task = asyncio.create_task(self._process_loop(), name="paper_broker")
        log.info("PaperBroker started: equity=$%.2f exchange=%s",
                 self.balance.initial_equity, self.exchange)

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # ── Order API (mirrors ExchangeClient) ────────────────────────────────────
    def submit_order(
        self,
        symbol: str,
        side: OrderSide,
        amount: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        ticker_price: float | None = None,
        ticker_spread_frac: float | None = None,
        atr_estimate: float | None = None,
        adv_estimate: float | None = None,
    ) -> Order:
        """Submit a simulated order. Returns the Order (status=submitted)."""
        cid = client_order_id or f"paper-{uuid.uuid4().hex[:12]}"
        if cid in self._orders:
            # Idempotent — return the existing order
            return self._orders[cid]

        order = Order(
            client_order_id=cid,
            symbol=symbol,
            type=order_type,
            side=side,
            amount=amount,
            price=price,
            reduce_only=reduce_only,
            status=OrderStatus.SUBMITTED,
            exchange=self.exchange,
        )
        self._orders[cid] = order
        audit("order_submitted", symbol=symbol, client_order_id=cid,
              side=side.value, amount=amount, type=order_type.value,
              reduce_only=reduce_only)
        get_metrics().counter("vpofa6_orders_submitted_total").inc()

        # Simulate fill asynchronously (or synchronously for tests)
        market_data = {
            "ticker_price": ticker_price or price or 0.0,
            "ticker_spread_frac": ticker_spread_frac,
            "atr_estimate": atr_estimate,
            "adv_estimate": adv_estimate,
        }
        if self._order_queue is not None:
            self._order_queue.put_nowait((order, market_data))
        else:
            # Synchronous fill (test mode)
            self._fill_order(order, market_data)
        return order

    def cancel_order(self, client_order_id: str) -> Order:
        """Cancel a pending order."""
        if client_order_id not in self._orders:
            raise KeyError(f"unknown order {client_order_id}")
        order = self._orders[client_order_id]
        if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return order
        order.status = OrderStatus.CANCELLED
        audit("order_cancelled", symbol=order.symbol, client_order_id=client_order_id)
        return order

    def fetch_order(self, client_order_id: str) -> Order:
        return self._orders[client_order_id]

    def fetch_open_orders(self, symbol: str | None = None) -> list[Order]:
        return [
            o for o in self._orders.values()
            if o.status in (OrderStatus.SUBMITTED, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED)
            and (symbol is None or o.symbol == symbol)
        ]

    def fetch_positions(self) -> list[PaperPosition]:
        return list(self.balance.positions.values())

    def fetch_balance(self) -> PaperBalance:
        return self.balance

    def fetch_my_trades(self, symbol: str | None = None) -> list[Fill]:
        out: list[Fill] = []
        for fills in self._fills.values():
            for f in fills:
                if symbol is None or f.symbol == symbol:
                    out.append(f)
        return out

    # ── Position close (manual / circuit breaker) ─────────────────────────────
    def close_position(
        self,
        symbol: str,
        market_price: float | None = None,
        reason: str = "manual",
    ) -> Fill | None:
        """Close the entire position for `symbol` at the current market price."""
        if symbol not in self.balance.positions:
            return None
        pos = self.balance.positions[symbol]
        price = market_price or pos.entry_price  # fallback if no market price
        # Build a closing order
        side = OrderSide.SELL if pos.side == "LONG" else OrderSide.BUY
        order = self.submit_order(
            symbol=symbol, side=side, amount=pos.amount,
            order_type=OrderType.MARKET, reduce_only=True,
            ticker_price=price,
        )
        # Force-fill synchronously
        self._fill_order(order, {"ticker_price": price, "ticker_spread_frac": None,
                                  "atr_estimate": None, "adv_estimate": None})
        audit("manual_close", symbol=symbol, client_order_id=order.client_order_id,
              reason=reason)
        return self._fills.get(order.client_order_id, [None])[0]

    def emergency_flatten_all(self, mark_prices: dict[str, float]) -> list[str]:
        """Flatten every open position immediately. Returns closed symbols."""
        closed: list[str] = []
        for sym in list(self.balance.positions.keys()):
            price = mark_prices.get(sym)
            if price is None:
                log.warning("cannot flatten %s — no mark price", sym)
                continue
            self.close_position(sym, market_price=price, reason="emergency_flatten")
            closed.append(sym)
        audit("emergency_flatten", symbols=closed)
        return closed

    # ── Internal fill simulation ──────────────────────────────────────────────
    async def _process_loop(self) -> None:
        while self._running:
            try:
                order, mkt = await asyncio.wait_for(self._order_queue.get(), timeout=1.0)
                # Simulate fill latency
                await asyncio.sleep(self.fill_latency)
                self._fill_order(order, mkt)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _fill_order(self, order: Order, mkt: dict[str, Any]) -> None:
        """Simulate order fill against the current market state."""
        if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return

        ref_price = mkt.get("ticker_price") or order.price or 0.0
        if ref_price <= 0:
            order.status = OrderStatus.REJECTED
            order.rejected_reason = "no reference price for fill"
            audit("order_rejected", symbol=order.symbol,
                  client_order_id=order.client_order_id, reason=order.rejected_reason)
            get_metrics().counter("vpofa6_orders_rejected_total").inc()
            return

        spread_frac = mkt.get("ticker_spread_frac") or half_spread_fraction("1h", "major")
        atr_est = mkt.get("atr_estimate") or 0.0
        adv_est = mkt.get("adv_estimate") or 1_000_000.0

        # Compute fill price: pay half-spread against direction
        if order.side == OrderSide.BUY:
            fill_price = ref_price * (1.0 + spread_frac / 2.0)
        else:
            fill_price = ref_price * (1.0 - spread_frac / 2.0)

        # Size-dependent slippage: k * ATR * sqrt(notional / ADV)
        # Use small k (0.05) for majors, larger for thin books
        notional = fill_price * order.amount
        slip_frac = 0.05 * (atr_est / fill_price) * math.sqrt(max(notional / adv_est, 0.0)) if fill_price > 0 else 0.0
        slip_frac = min(slip_frac, 0.01)  # cap at 1%
        if order.side == OrderSide.BUY:
            fill_price *= (1.0 + slip_frac)
        else:
            fill_price *= (1.0 - slip_frac)

        # Partial fill?
        fill_amount = order.amount
        is_partial = False
        if self.random_partial_fills and self.partial_fill_prob > 0:
            import random
            if random.random() < self.partial_fill_prob:
                fill_amount = order.amount * random.uniform(0.4, 0.9)
                is_partial = True

        # Fee (taker)
        fee = fill_price * fill_amount * taker_fee(self.exchange)

        fill = Fill(
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            fill_price=fill_price,
            fill_amount=fill_amount,
            fee_paid=fee,
            fee_currency="USDT",
            is_partial=is_partial,
        )
        self._fills.setdefault(order.client_order_id, []).append(fill)

        # Update position / balance
        self._apply_fill(fill, order.reduce_only)

        order.status = OrderStatus.PARTIALLY_FILLED if is_partial else OrderStatus.FILLED
        order.filled_at = datetime.now(timezone.utc)
        order.exchange_order_id = f"paper-{order.client_order_id[:8]}"

        if order.status == OrderStatus.FILLED:
            audit("order_filled", symbol=order.symbol,
                  client_order_id=order.client_order_id,
                  fill_price=fill_price, fill_amount=fill_amount, fee=fee)
            get_metrics().counter("vpofa6_orders_filled_total").inc()
        else:
            audit("order_partially_filled", symbol=order.symbol,
                  client_order_id=order.client_order_id,
                  fill_amount=fill_amount, remaining=order.amount - fill_amount)

    def _apply_fill(self, fill: Fill, reduce_only: bool) -> None:
        """Apply a fill to the simulated balance + positions."""
        sym = fill.symbol
        is_buy = fill.side == OrderSide.BUY

        # If reduce_only, the fill reduces an existing position only
        if reduce_only and sym in self.balance.positions:
            pos = self.balance.positions[sym]
            close_amount = min(fill.fill_amount, pos.amount)
            # Realized PnL
            if pos.side == "LONG":
                pnl = (fill.fill_price - pos.entry_price) * close_amount
            else:
                pnl = (pos.entry_price - fill.fill_price) * close_amount
            pnl -= fill.fee_paid
            self.balance.cash += pnl
            self.balance.realized_pnl += pnl
            pos.amount -= close_amount
            if pos.amount <= 1e-9:
                # Position fully closed — write to ledger
                self._record_closed_trade(pos, fill.fill_price, TradeOutcome.TIME)
                del self.balance.positions[sym]
            return

        # Open / increase position
        if sym in self.balance.positions:
            # Increase existing
            pos = self.balance.positions[sym]
            new_amount = pos.amount + fill.fill_amount
            # Weighted avg entry
            pos.entry_price = (pos.entry_price * pos.amount + fill.fill_price * fill.fill_amount) / new_amount
            pos.amount = new_amount
        else:
            # New position
            side = "LONG" if is_buy else "SHORT"
            self.balance.positions[sym] = PaperPosition(
                symbol=sym, side=side,
                size_frac=fill.fill_price * fill.fill_amount / self.balance.initial_equity,
                entry_price=fill.fill_price,
                amount=fill.fill_amount,
                opened_at=datetime.now(timezone.utc),
            )

        # Deduct fee from cash
        self.balance.cash -= fill.fee_paid

    def _record_closed_trade(self, pos: PaperPosition, exit_price: float,
                              outcome: TradeOutcome) -> None:
        """Write a closed trade to the persistent ledger."""
        from ..ledger import append_fill
        net_pnl = (exit_price - pos.entry_price) * pos.amount
        if pos.side == "SHORT":
            net_pnl = -net_pnl
        net_pnl_frac = net_pnl / self.balance.initial_equity
        append_fill({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": pos.symbol,
            "timeframe": "1h",  # paper broker doesn't track tf per position
            "direction": pos.side,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "size_frac": pos.size_frac,
            "outcome": outcome.value,
            "net_pnl_frac": net_pnl_frac,
            "regime": "",
            "source": "paper",
        })

    # ── Funding accrual ───────────────────────────────────────────────────────
    def accrue_funding(self, funding_rates: dict[str, float]) -> float:
        """Accrue funding for every open position. Call every 8h.

        `funding_rates` is {symbol: rate_per_period}.
        Returns total funding paid (negative = received).
        """
        now = datetime.now(timezone.utc)
        total = 0.0
        for sym, pos in list(self.balance.positions.items()):
            rate = funding_rates.get(sym, 0.0)
            if rate == 0.0:
                continue
            # Funding applies to notional, sign by side
            notional = pos.entry_price * pos.amount
            sign = 1.0 if pos.side == "LONG" else -1.0
            charge = sign * rate * notional
            self.balance.cash -= charge
            pos.funding_paid += charge
            total += charge
            pos.last_funding_time = now
        if total != 0.0:
            log.debug("accrued funding: %.4f USDT", total)
        return total

    # ── State snapshot ────────────────────────────────────────────────────────
    def snapshot(self, mark_prices: dict[str, float] | None = None) -> dict[str, Any]:
        """Current state for the monitor."""
        marks = mark_prices or {}
        equity = self.balance.total_equity(marks)
        unrealized = equity - self.balance.cash
        return {
            "exchange": self.exchange,
            "initial_equity": self.balance.initial_equity,
            "cash": self.balance.cash,
            "equity": equity,
            "unrealized_pnl": unrealized,
            "realized_pnl": self.balance.realized_pnl,
            "n_open_positions": len(self.balance.positions),
            "positions": [
                {"symbol": p.symbol, "side": p.side, "amount": p.amount,
                 "entry_price": p.entry_price, "size_frac": p.size_frac,
                 "funding_paid": p.funding_paid}
                for p in self.balance.positions.values()
            ],
            "n_orders": len(self._orders),
            "n_fills": sum(len(f) for f in self._fills.values()),
        }
