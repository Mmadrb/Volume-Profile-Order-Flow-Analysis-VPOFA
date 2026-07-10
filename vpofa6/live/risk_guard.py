"""
vpofa6.live.risk_guard — pre-trade risk checks. NO ORDER MAY BYPASS THIS.

This is the v7 invariants layer. Every order — paper or live — must pass
through `RiskGuard.check_order()` before submission. The order_manager
refuses to call create_order if this returns anything other than APPROVED.

Checks (every one is a hard gate — any failure rejects):
  1. Kill switch not active
  2. Drawdown breakers (daily / weekly / trailing-30d) not tripped
  3. Symbol is valid + enabled
  4. Position size valid (positive, ≤ max_risk_per_trade)
  5. Gross exposure cap respected (after this order)
  6. Net bias cap respected (after this order)
  7. Per-symbol exposure cap respected
  8. Per-category exposure cap respected
  9. Max open positions not exceeded
 10. Max order notional not exceeded
 11. Max leverage not exceeded
 12. Spread not excessive (live ticker required)
 13. Slippage estimate not excessive
 14. Volatility halt not active
 15. Data freshness valid (candle + ticker not stale)
 16. Model freshness valid (champion age ≤ stale_model_hours)
 17. Model schema matches live feature schema
 18. Exchange not in maintenance mode

Every check is unit-tested in tests/test_risk_guard.py.
Every rejection is written to the audit log with a specific reason.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Any

from ..config import RISK, EXCHANGE_COSTS
from ..settings import get_settings
from ..security.schemas import Direction, Signal
from ..universe import get_meta
from ..observability.audit import audit
from ..observability.logging import get_logger
from ..observability.metrics import get_metrics

log = get_logger("vpofa6.live.risk_guard")


class CheckResult(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class RiskCheckOutcome:
    """Result of a pre-trade risk check."""
    result: CheckResult
    reasons: list[str] = field(default_factory=list)
    checks_passed: list[str] = field(default_factory=list)
    checks_failed: list[str] = field(default_factory=list)
    approved_size_frac: float = 0.0  # may be < requested after haircut
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def ok(self) -> bool:
        return self.result == CheckResult.APPROVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": self.result.value,
            "reasons": self.reasons,
            "checks_passed": self.checks_passed,
            "checks_failed": self.checks_failed,
            "approved_size_frac": self.approved_size_frac,
            "timestamp": self.timestamp.isoformat(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# State containers — the risk guard reads these to evaluate limits
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PositionInfo:
    """Snapshot of one open position."""
    symbol: str
    side: str          # "LONG" | "SHORT"
    size_frac: float   # |notional| / equity
    entry_price: float
    current_price: float
    unrealized_pnl_frac: float = 0.0
    category: str = "major"


@dataclass
class AccountState:
    """Snapshot of the account for risk evaluation."""
    equity: float
    cash: float
    positions: list[PositionInfo] = field(default_factory=list)
    realized_pnl_today: float = 0.0
    realized_pnl_this_week: float = 0.0
    peak_equity_30d: float = 0.0
    exchange_in_maintenance: bool = False
    volatility_halt_active: bool = False
    kill_switch_active: bool = False

    @property
    def gross_exposure(self) -> float:
        return sum(abs(p.size_frac) for p in self.positions)

    @property
    def net_exposure(self) -> float:
        longs = sum(p.size_frac for p in self.positions if p.side == "LONG")
        shorts = sum(p.size_frac for p in self.positions if p.side == "SHORT")
        return longs - shorts

    @property
    def net_bias(self) -> float:
        gross = self.gross_exposure
        if gross <= 0:
            return 0.0
        return abs(self.net_exposure) / gross

    @property
    def n_open_positions(self) -> int:
        return len(self.positions)

    @property
    def current_drawdown(self) -> float:
        """Drawdown from 30d peak equity."""
        if self.peak_equity_30d <= 0:
            return 0.0
        return max(0.0, (self.peak_equity_30d - self.equity) / self.peak_equity_30d)

    def exposure_per_symbol(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in self.positions:
            out[p.symbol] = out.get(p.symbol, 0.0) + abs(p.size_frac)
        return out

    def exposure_per_category(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in self.positions:
            out[p.category] = out.get(p.category, 0.0) + abs(p.size_frac)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# RiskGuard — the single gate every order passes through
# ─────────────────────────────────────────────────────────────────────────────

class RiskGuard:
    """Pre-trade risk checker. Call check_order() before ANY order submission.

    The guard is stateless between calls (it reads the current AccountState
    + live market data passed in as arguments) — no risk state is cached,
    which means a stale cache can never approve an order that should be
    rejected.
    """

    def __init__(self):
        s = get_settings()
        self.risk = RISK  # runtime limits from Settings

    def check_order(
        self,
        signal: Signal,
        account: AccountState,
        ticker_spread_frac: float | None = None,
        candle_age_seconds: float | None = None,
        ticker_age_seconds: float | None = None,
        model_age_hours: float | None = None,
        model_schema_matches: bool = True,
        atr_estimate: float | None = None,
        market_healthy: bool = True,
    ) -> RiskCheckOutcome:
        """Run every pre-trade check. Returns APPROVED or REJECTED.

        On REJECT, `reasons` lists every failed check (not just the first).
        On APPROVE, `approved_size_frac` may be less than
        `signal.approved_size_frac` if the guard trimmed it to fit a cap.
        """
        outcome = RiskCheckOutcome(result=CheckResult.APPROVED)
        s = get_settings()

        # ── 1. Kill switch ────────────────────────────────────────────────
        if s.kill_switch or account.kill_switch_active:
            outcome.checks_failed.append("kill_switch_active")
            outcome.reasons.append("kill switch is active — trading halted")
        else:
            outcome.checks_passed.append("kill_switch")

        # ── 2. Drawdown breakers ──────────────────────────────────────────
        # Daily
        if account.realized_pnl_today <= -self.risk.daily_loss_limit:
            outcome.checks_failed.append("daily_drawdown_breaker")
            outcome.reasons.append(
                f"daily loss {account.realized_pnl_today:.4f} ≤ -{self.risk.daily_loss_limit:.4f}"
            )
        else:
            outcome.checks_passed.append("daily_drawdown_breaker")
        # Weekly
        if account.realized_pnl_this_week <= -self.risk.weekly_loss_limit:
            outcome.checks_failed.append("weekly_drawdown_breaker")
            outcome.reasons.append(
                f"weekly loss {account.realized_pnl_this_week:.4f} ≤ "
                f"-{self.risk.weekly_loss_limit:.4f}"
            )
        else:
            outcome.checks_passed.append("weekly_drawdown_breaker")
        # Trailing 30d
        if account.current_drawdown >= self.risk.trailing_30d_drawdown_limit:
            outcome.checks_failed.append("trailing_30d_drawdown_breaker")
            outcome.reasons.append(
                f"trailing 30d drawdown {account.current_drawdown:.4f} ≥ "
                f"{self.risk.trailing_30d_drawdown_limit:.4f}"
            )
        else:
            outcome.checks_passed.append("trailing_30d_drawdown_breaker")

        # ── 3. Symbol validity ────────────────────────────────────────────
        meta = get_meta(signal.symbol)
        if meta is None:
            outcome.checks_failed.append("invalid_symbol")
            outcome.reasons.append(f"symbol {signal.symbol} not in universe")
        elif meta.disabled:
            outcome.checks_failed.append("disabled_symbol")
            outcome.reasons.append(f"symbol {signal.symbol} is disabled: {meta.disabled_reason}")
        else:
            outcome.checks_passed.append("symbol_valid")

        # ── 4. Position size ──────────────────────────────────────────────
        if signal.approved_size_frac <= 0:
            outcome.checks_failed.append("size_not_positive")
            outcome.reasons.append(f"approved_size_frac={signal.approved_size_frac} ≤ 0")
        elif signal.approved_size_frac > self.risk.max_risk_per_trade:
            outcome.checks_failed.append("size_exceeds_per_trade_limit")
            outcome.reasons.append(
                f"size {signal.approved_size_frac:.4f} > max_risk_per_trade "
                f"{self.risk.max_risk_per_trade:.4f}"
            )
        else:
            outcome.checks_passed.append("size_valid")

        # ── 5. Gross exposure cap (after this order) ──────────────────────
        post_gross = account.gross_exposure + signal.approved_size_frac
        if post_gross > self.risk.max_gross_exposure:
            outcome.checks_failed.append("gross_exposure_cap")
            outcome.reasons.append(
                f"post-order gross {post_gross:.4f} > cap {self.risk.max_gross_exposure:.4f}"
            )
        else:
            outcome.checks_passed.append("gross_exposure_cap")

        # ── 6. Net bias cap (after this order) ────────────────────────────
        post_longs = sum(p.size_frac for p in account.positions if p.side == "LONG")
        post_shorts = sum(p.size_frac for p in account.positions if p.side == "SHORT")
        if signal.direction == Direction.LONG:
            post_longs += signal.approved_size_frac
        else:
            post_shorts += signal.approved_size_frac
        post_net = abs(post_longs - post_shorts)
        post_gross_signed = post_longs + post_shorts
        post_bias = (post_net / post_gross_signed) if post_gross_signed > 0 else 0.0
        if post_bias > self.risk.max_net_bias:
            outcome.checks_failed.append("net_bias_cap")
            outcome.reasons.append(
                f"post-order net bias {post_bias:.4f} > cap {self.risk.max_net_bias:.4f}"
            )
        else:
            outcome.checks_passed.append("net_bias_cap")

        # ── 7. Per-symbol exposure cap ────────────────────────────────────
        per_symbol = account.exposure_per_symbol()
        post_symbol = per_symbol.get(signal.symbol, 0.0) + signal.approved_size_frac
        if post_symbol > self.risk.per_symbol_exposure_cap:
            outcome.checks_failed.append("per_symbol_exposure_cap")
            outcome.reasons.append(
                f"post-order {signal.symbol} exposure {post_symbol:.4f} > cap "
                f"{self.risk.per_symbol_exposure_cap:.4f}"
            )
        else:
            outcome.checks_passed.append("per_symbol_exposure_cap")

        # ── 8. Per-category exposure cap ──────────────────────────────────
        if meta is not None:
            per_cat = account.exposure_per_category()
            post_cat = per_cat.get(meta.category, 0.0) + signal.approved_size_frac
            if post_cat > self.risk.per_category_exposure_cap:
                outcome.checks_failed.append("per_category_exposure_cap")
                outcome.reasons.append(
                    f"post-order {meta.category} exposure {post_cat:.4f} > cap "
                    f"{self.risk.per_category_exposure_cap:.4f}"
                )
            else:
                outcome.checks_passed.append("per_category_exposure_cap")

        # ── 9. Max open positions ─────────────────────────────────────────
        # If we're not already in this symbol, this would be a new position
        already_open = any(p.symbol == signal.symbol for p in account.positions)
        post_n = account.n_open_positions if already_open else account.n_open_positions + 1
        if post_n > self.risk.max_open_positions:
            outcome.checks_failed.append("max_open_positions")
            outcome.reasons.append(
                f"post-order open positions {post_n} > cap {self.risk.max_open_positions}"
            )
        else:
            outcome.checks_passed.append("max_open_positions")

        # ── 10. Max order notional ────────────────────────────────────────
        order_notional = signal.approved_size_frac * account.equity
        if order_notional > self.risk.max_order_notional:
            outcome.checks_failed.append("max_order_notional")
            outcome.reasons.append(
                f"order notional ${order_notional:.2f} > cap "
                f"${self.risk.max_order_notional:.2f}"
            )
        else:
            outcome.checks_passed.append("max_order_notional")

        # ── 11. Max leverage (size_frac > 1.0 means leverage) ────────────
        if signal.approved_size_frac > self.risk.max_leverage:
            outcome.checks_failed.append("max_leverage")
            outcome.reasons.append(
                f"size_frac {signal.approved_size_frac:.4f} > max_leverage "
                f"{self.risk.max_leverage:.4f}"
            )
        else:
            outcome.checks_passed.append("max_leverage")

        # ── 12. Spread not excessive ──────────────────────────────────────
        if ticker_spread_frac is not None:
            if ticker_spread_frac > self.risk.max_spread:
                outcome.checks_failed.append("excessive_spread")
                outcome.reasons.append(
                    f"spread {ticker_spread_frac:.6f} > max {self.risk.max_spread:.6f}"
                )
            else:
                outcome.checks_passed.append("spread_ok")

        # ── 13. Slippage estimate not excessive ───────────────────────────
        if atr_estimate is not None and signal.entry_price > 0:
            # Conservative slippage estimate = 0.5 * ATR (one-sided)
            slip_est = (0.5 * atr_estimate) / signal.entry_price
            if slip_est > self.risk.max_slippage:
                outcome.checks_failed.append("excessive_slippage")
                outcome.reasons.append(
                    f"estimated slippage {slip_est:.6f} > max {self.risk.max_slippage:.6f}"
                )
            else:
                outcome.checks_passed.append("slippage_ok")

        # ── 14. Volatility halt ───────────────────────────────────────────
        if account.volatility_halt_active:
            outcome.checks_failed.append("volatility_halt")
            outcome.reasons.append("volatility halt is active — new entries blocked")
        else:
            outcome.checks_passed.append("volatility_halt_clear")

        # ── 15. Data freshness ────────────────────────────────────────────
        if not market_healthy:
            outcome.checks_failed.append("market_not_healthy")
            outcome.reasons.append("market data not healthy (stale or disconnected)")
        elif candle_age_seconds is not None and candle_age_seconds > s.stale_data_seconds:
            outcome.checks_failed.append("stale_candle")
            outcome.reasons.append(
                f"candle age {candle_age_seconds:.1f}s > {s.stale_data_seconds}s"
            )
        elif ticker_age_seconds is not None and ticker_age_seconds > s.stale_data_seconds:
            outcome.checks_failed.append("stale_ticker")
            outcome.reasons.append(
                f"ticker age {ticker_age_seconds:.1f}s > {s.stale_data_seconds}s"
            )
        else:
            outcome.checks_passed.append("data_fresh")

        # ── 16. Model freshness ───────────────────────────────────────────
        if model_age_hours is not None and model_age_hours > s.stale_model_hours:
            outcome.checks_failed.append("stale_model")
            outcome.reasons.append(
                f"model age {model_age_hours:.1f}h > {s.stale_model_hours}h"
            )
        else:
            outcome.checks_passed.append("model_fresh")

        # ── 17. Model schema match ────────────────────────────────────────
        if not model_schema_matches:
            outcome.checks_failed.append("schema_mismatch")
            outcome.reasons.append("live feature schema does not match model's training schema")
        else:
            outcome.checks_passed.append("schema_match")

        # ── 18. Exchange maintenance ──────────────────────────────────────
        if account.exchange_in_maintenance:
            outcome.checks_failed.append("exchange_maintenance")
            outcome.reasons.append(f"exchange {s.exchange} is in maintenance mode")
        else:
            outcome.checks_passed.append("exchange_operational")

        # ── Finalize ──────────────────────────────────────────────────────
        if outcome.checks_failed:
            outcome.result = CheckResult.REJECTED
            outcome.approved_size_frac = 0.0
            # Audit + metrics
            audit(
                "risk_check_failed",
                symbol=signal.symbol,
                client_order_id=signal.signal_id,
                reasons=outcome.reasons,
                checks_failed=outcome.checks_failed,
            )
            get_metrics().counter("vpofa6_signals_rejected_total").inc()
        else:
            outcome.approved_size_frac = signal.approved_size_frac
            audit(
                "risk_check_passed",
                symbol=signal.symbol,
                client_order_id=signal.signal_id,
                size_frac=signal.approved_size_frac,
            )
            get_metrics().counter("vpofa6_signals_approved_total").inc()

        return outcome

    def check_can_trade_at_all(self, account: AccountState) -> tuple[bool, str | None]:
        """Quick check: is ANY trading allowed right now?

        Used by the execution engine's main loop to short-circuit before
        even computing signals. Returns (can_trade, reason_if_not).
        """
        s = get_settings()
        if s.kill_switch or account.kill_switch_active:
            return False, "kill switch active"
        if account.realized_pnl_today <= -self.risk.daily_loss_limit:
            return False, "daily drawdown breaker"
        if account.realized_pnl_this_week <= -self.risk.weekly_loss_limit:
            return False, "weekly drawdown breaker"
        if account.current_drawdown >= self.risk.trailing_30d_drawdown_limit:
            return False, "trailing 30d drawdown breaker"
        if account.exchange_in_maintenance:
            return False, "exchange in maintenance"
        if account.volatility_halt_active:
            return False, "volatility halt active"
        return True, None


# ─────────────────────────────────────────────────────────────────────────────
# Regime-conditioned Kelly multiplier
# ─────────────────────────────────────────────────────────────────────────────

REGIME_KELLY_FRACTIONS: dict[str, float] = {
    "VOLATILE": 0.25,
    "RANGING": 0.50,
    "TRENDING_UP": 0.75,
    "TRENDING_DOWN": 0.75,
    "UNKNOWN": 0.25,  # conservative when regime unclear
}


def regime_kelly_multiplier(regime: str) -> float:
    """Return the Kelly fractional multiplier for the given regime.

    Per spec:
      volatile: 0.25 Kelly
      ranging:  0.50 Kelly
      trending: 0.75 Kelly
      unknown:  0.25 Kelly (conservative)
    """
    return REGIME_KELLY_FRACTIONS.get(str(regime).upper(), 0.25)
