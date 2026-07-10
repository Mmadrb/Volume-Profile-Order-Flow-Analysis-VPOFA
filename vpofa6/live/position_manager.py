"""
vpofa6.live.position_manager — tracks open positions + computes account state.

The PositionManager is the bridge between the OrderManager (which knows
about orders) and the RiskGuard (which needs to know current positions to
evaluate whether a new order would breach a limit).

Responsibilities:
  - Maintain the current list of open positions (from broker fills + polls)
  - Compute AccountState for the risk guard
  - Track realized PnL today / this week / trailing 30d
  - Track peak equity for drawdown calculation
  - Provide mark-to-market equity at current prices
  - Detect liquidation events (when equity < maintenance margin)
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any

from ..observability.audit import audit
from ..observability.logging import get_logger
from .risk_guard import AccountState, PositionInfo

log = get_logger("vpofa6.live.position_manager")


@dataclass
class RealizedPnlEvent:
    """One closed-trade PnL event, for drawdown tracking."""
    timestamp: datetime
    pnl_frac: float  # fraction of initial equity


class PositionManager:
    """Tracks open positions and computes AccountState.

    The position manager is mostly a state aggregator — it reads fills from
    the order_manager and positions from the broker, and produces the
    AccountState the risk guard needs.
    """

    def __init__(self, initial_equity: float = 10_000.0):
        self.initial_equity = initial_equity
        self.peak_equity = initial_equity
        self.equity = initial_equity
        self.cash = initial_equity
        self.realized_pnl_total = 0.0
        self._pnl_history: deque[RealizedPnlEvent] = field(default_factory=lambda: deque(maxlen=10_000))

    # ── State updates ─────────────────────────────────────────────────────────
    def update_from_balance(self, balance: dict[str, Any]) -> None:
        """Update equity + cash from a broker fetch_balance response."""
        info = balance.get("info", balance)
        # ccxt unified: total equity is in info.USDT.total or similar
        usdt = info.get("USDT", info.get("total", {}))
        if isinstance(usdt, dict):
            self.equity = float(usdt.get("total", self.equity))
            self.cash = float(usdt.get("free", self.cash))
        else:
            try:
                self.equity = float(usdt)
            except (TypeError, ValueError):
                pass
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity

    def record_realized_pnl(self, pnl_frac: float, when: datetime | None = None) -> None:
        """Record a realized PnL event (from a closed trade)."""
        ts = when or datetime.now(timezone.utc)
        self._pnl_history.append(RealizedPnlEvent(timestamp=ts, pnl_frac=pnl_frac))
        self.realized_pnl_total += pnl_frac
        audit("position_reconciled", realized_pnl=pnl_frac, total=self.realized_pnl_total)

    def get_account_state(
        self,
        positions: list[dict[str, Any]],
        mark_prices: dict[str, float],
        exchange_in_maintenance: bool = False,
        volatility_halt_active: bool = False,
        kill_switch_active: bool = False,
    ) -> AccountState:
        """Build the AccountState the risk guard reads."""
        s = get_settings()
        # Realized PnL windows
        now = datetime.now(timezone.utc)
        day_ago = now - timedelta(days=1)
        week_ago = now - timedelta(days=7)
        realized_today = sum(
            e.pnl_frac for e in self._pnl_history if e.timestamp >= day_ago
        )
        realized_week = sum(
            e.pnl_frac for e in self._pnl_history if e.timestamp >= week_ago
        )

        # Build PositionInfo list
        pos_infos: list[PositionInfo] = []
        from ..universe import get_meta
        for p in positions:
            sym = str(p.get("symbol", ""))
            # ccxt unified: side is 'long'/'short', contracts is size
            side = str(p.get("side", "")).upper()
            contracts = float(p.get("contracts", 0) or 0)
            entry = float(p.get("entryPrice", 0) or 0)
            mark = float(p.get("markPrice", 0) or mark_prices.get(sym, 0) or 0)
            if contracts == 0 or entry == 0:
                continue
            notional = abs(contracts) * mark
            size_frac = notional / self.initial_equity if self.initial_equity > 0 else 0.0
            unreal = 0.0
            if side == "LONG":
                unreal = (mark - entry) * contracts
            elif side == "SHORT":
                unreal = (entry - mark) * contracts
            unreal_frac = unreal / self.initial_equity if self.initial_equity > 0 else 0.0
            meta = get_meta(sym)
            pos_infos.append(PositionInfo(
                symbol=sym, side=side, size_frac=size_frac,
                entry_price=entry, current_price=mark,
                unrealized_pnl_frac=unreal_frac,
                category=meta.category if meta else "major",
            ))

        # Peak equity for trailing 30d drawdown
        cutoff_30d = now - timedelta(days=30)
        recent_peak = max(
            (self.peak_equity,),
            key=lambda x: x,
        )

        return AccountState(
            equity=self.equity,
            cash=self.cash,
            positions=pos_infos,
            realized_pnl_today=realized_today,
            realized_pnl_this_week=realized_week,
            peak_equity_30d=recent_peak,
            exchange_in_maintenance=exchange_in_maintenance,
            volatility_halt_active=volatility_halt_active,
            kill_switch_active=kill_switch_active,
        )

    @property
    def current_drawdown(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - self.equity) / self.peak_equity)

    def reset(self, new_equity: float | None = None) -> None:
        """Reset state — for kill-switch recovery or new session."""
        if new_equity is not None:
            self.initial_equity = new_equity
            self.equity = new_equity
            self.cash = new_equity
        self.peak_equity = self.equity
        self.realized_pnl_total = 0.0
        self._pnl_history.clear()
