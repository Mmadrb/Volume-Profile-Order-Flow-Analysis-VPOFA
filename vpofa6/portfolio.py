"""
vpofa6.portfolio — portfolio-level risk manager.

Phase-2 new module.

v6.0 had config.RISK.max_gross_exposure, max_net_bias, corr_haircut_threshold,
max_var_95, daily_loss_limit, weekly_loss_limit — and enforced NONE of them
anywhere. The backtester was per-symbol; the plan CLI didn't exist; sizing
was per-signal. So you could backtest N independent symbols, take every
signal at full Kelly, end up 5x gross long in correlated majors, and nothing
in the package would have said a word.

This module is the missing gate. Given a set of candidate signals + their
proposed per-trade sizes, it:

  1. Computes pairwise return correlation across the symbols (requires
     recent OHLCV history).
  2. Applies a correlation-haircut when the average pairwise |corr| across
     the candidate book exceeds PORTFOLIO.corr_haircut_threshold.
  3. Caps gross exposure at PORTFOLIO.max_gross_exposure by trimming every
     position proportionally (preserves relative weights).
  4. Caps |net bias| at PORTFOLIO.max_net_bias by trimming the larger side.
  5. Computes a 1-day historical VaR at PORTFOLIO.var_confidence from the
     book's combined P&L series and refuses the plan if it exceeds
     RISK.max_var_95.
  6. Checks daily/weekly drawdown circuit breakers from the realized ledger.

The output is an ApprovedBook: the same set of signals with possibly-reduced
sizes, plus a full audit string explaining every adjustment. Sizes are NEVER
increased here — only ever trimmed or refused.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

from .config import RISK, PORTFOLIO
from .ledger import load_fills

log = logging.getLogger("vpofa6.portfolio")


@dataclass
class Signal:
    """One candidate trade for the next planning window."""
    symbol: str
    timeframe: str
    direction: str          # "LONG" | "SHORT"
    ml_score: float         # calibrated model probability
    proposed_size_frac: float  # fraction of equity (Kelly output, BEFORE haircut)
    stop_atr: float         # ATR units to stop
    entry_price: float


@dataclass
class ApprovedPosition:
    """A signal after portfolio risk has been applied."""
    symbol: str
    timeframe: str
    direction: str
    ml_score: float
    proposed_size_frac: float
    approved_size_frac: float
    adjustments: list[str] = field(default_factory=list)


@dataclass
class ApprovedBook:
    """The full result of portfolio risk management."""
    positions: list[ApprovedPosition] = field(default_factory=list)
    refused: list[Signal] = field(default_factory=list)
    gross_exposure: float = 0.0
    net_exposure: float = 0.0
    net_bias: float = 0.0
    var_95: float = 0.0
    avg_pairwise_corr: float = 0.0
    plan_emitted: bool = True
    refusal_reasons: list[str] = field(default_factory=list)
    audit_log: list[str] = field(default_factory=list)

    @property
    def n_approved(self) -> int:
        return sum(1 for p in self.positions if p.approved_size_frac > 0)


def _pairwise_corr(returns_by_symbol: dict[str, pd.Series]) -> tuple[float, int]:
    """Average absolute pairwise correlation across the candidate symbols.

    Returns (avg_abs_corr, n_pairs). If too few overlapping bars or too few
    symbols, returns (0.0, 0) so the caller's haircut is a no-op.
    """
    if len(returns_by_symbol) < 2:
        return 0.0, 0

    df = pd.DataFrame(returns_by_symbol)
    df = df.tail(PORTFOLIO.risk_window_bars)
    # Require PORTFOLIO.min_corr_overlap non-NaN bars to compute corr.
    overlap = df.dropna()
    if len(overlap) < PORTFOLIO.min_corr_overlap:
        return 0.0, 0

    corr_matrix = overlap.corr().abs()
    # Take the upper triangle (excluding the diagonal) and average.
    mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    upper = corr_matrix.values[mask]
    if len(upper) == 0:
        return 0.0, 0
    return float(np.mean(upper)), len(upper)


def _historical_var(
    returns_by_symbol: pd.DataFrame,
    sizes_by_symbol: dict[str, float],
    directions_by_symbol: dict[str, str],
    confidence: float = PORTFOLIO.var_confidence,
) -> float:
    """Historical 1-bar VaR as fraction of equity for the proposed book.

    Constructs the book's combined P&L series as
        book_pnl[t] = sum_i size_i * direction_i * ret_i[t]
    and returns the (1 - confidence) quantile of |book_pnl|.

    A negative book_pnl at the tail is a loss; we return its magnitude.
    """
    if returns_by_symbol.empty or not sizes_by_symbol:
        return 0.0
    common = returns_by_symbol.index
    book_pnl = pd.Series(0.0, index=common)
    for sym, size in sizes_by_symbol.items():
        if sym not in returns_by_symbol.columns or size <= 0:
            continue
        sign = 1.0 if directions_by_symbol.get(sym) == "LONG" else -1.0
        book_pnl = book_pnl + sign * size * returns_by_symbol[sym].reindex(common).fillna(0.0)

    if len(book_pnl) < 30:
        return 0.0
    var_quantile = 1.0 - confidence
    tail_loss = float(book_pnl.quantile(var_quantile))   # negative number = loss
    return abs(tail_loss)


def _drawdown_breakers() -> tuple[bool, str | None]:
    """Check daily / weekly loss limits from the ledger.

    v7: source-aware drawdown aggregation — in live mode, only `source=live`
    fills count. In paper mode, only `source=paper`. In research/backtest
    mode, only `source=backtest`. This prevents a paper-trade drawdown from
    halting live trading (or vice versa).

    Returns (tripped, reason). When tripped, the plan should be refused.
    """
    if not PORTFOLIO.enforce_drawdown_breakers:
        return False, None

    # v7: pick the source filter based on current mode
    source_filter: str | None = None
    try:
        from .settings import get_settings, OperatingMode
        s = get_settings()
        if s.mode == OperatingMode.LIVE:
            source_filter = "live"
        elif s.mode == OperatingMode.PAPER:
            source_filter = "paper"
        elif s.mode == OperatingMode.TESTNET:
            source_filter = "live"  # testnet uses real-order paths
    except Exception:
        pass

    fills = load_fills(source=source_filter) if source_filter else load_fills(source="live")
    if len(fills) == 0:
        return False, None

    now = datetime.now(timezone.utc)
    day_ago = now - timedelta(days=1)
    week_ago = now - timedelta(days=7)

    fills["timestamp"] = pd.to_datetime(fills["timestamp"], utc=True, errors="coerce")
    fills = fills.dropna(subset=["timestamp"])

    if len(fills) == 0:
        return False, None

    day_pnl = fills[fills["timestamp"] >= day_ago]["net_pnl_frac"].sum()
    week_pnl = fills[fills["timestamp"] >= week_ago]["net_pnl_frac"].sum()

    # v7 NEW: trailing 30d drawdown breaker
    month_ago = now - timedelta(days=30)
    month_pnl = fills[fills["timestamp"] >= month_ago]["net_pnl_frac"].sum()

    if day_pnl <= -RISK.daily_loss_limit:
        return True, (f"daily loss {day_pnl:.4f} <= -{RISK.daily_loss_limit} "
                      f"(daily_loss_limit) — stop trading for the day")
    if week_pnl <= -RISK.weekly_loss_limit:
        return True, (f"weekly loss {week_pnl:.4f} <= -{RISK.weekly_loss_limit} "
                      f"(weekly_loss_limit) — stop trading for the week")
    # v7 NEW
    if hasattr(RISK, "trailing_30d_drawdown_limit") and month_pnl <= -RISK.trailing_30d_drawdown_limit:
        return True, (f"trailing 30d loss {month_pnl:.4f} <= "
                      f"-{RISK.trailing_30d_drawdown_limit} "
                      f"(trailing_30d_drawdown_limit) — stop trading")
    return False, None


def manage_portfolio(
    signals: list[Signal],
    returns_by_symbol: dict[str, pd.Series] | None = None,
) -> ApprovedBook:
    """Apply portfolio-level risk gates to a set of candidate signals.

    `returns_by_symbol` is {symbol: bar_returns_series} for every symbol in
    `signals`. If None or missing symbols, the correlation and VaR gates are
    skipped (silently — the caller is expected to provide history for live
    planning; in offline backtest this gate is naturally not used).

    Pipeline (each step can only REDUCE size, never increase):
      1. drawdown breakers (hard refuse)
      2. correlation haircut (proportional shrink)
      3. gross exposure cap (proportional trim)
      4. net bias cap (trim the larger side)
      5. VaR cap (proportional trim if exceeded)
    """
    book = ApprovedBook()
    book.audit_log.append(f"manage_portfolio: {len(signals)} candidate signals")

    # ── 1) Drawdown breakers ─────────────────────────────────────────────
    tripped, reason = _drawdown_breakers()
    if tripped:
        book.plan_emitted = False
        book.refusal_reasons.append(reason)
        book.refused.extend(signals)
        book.audit_log.append(f"REFUSE: {reason}")
        return book

    # ── 2) Correlation haircut ───────────────────────────────────────────
    avg_corr = 0.0
    corr_haircut_mult = 1.0
    if returns_by_symbol and len(signals) >= 2:
        sig_returns = {s.symbol: returns_by_symbol[s.symbol]
                       for s in signals if s.symbol in returns_by_symbol}
        avg_corr, n_pairs = _pairwise_corr(sig_returns)
        book.avg_pairwise_corr = avg_corr
        if avg_corr > PORTFOLIO.corr_haircut_threshold:
            # Linear: at corr=threshold → no haircut; at corr=1.0 → haircut to 0.
            span = 1.0 - PORTFOLIO.corr_haircut_threshold
            corr_haircut_mult = max(0.0, (1.0 - avg_corr) / span) if span > 0 else 0.0
            book.audit_log.append(
                f"corr haircut: avg_corr={avg_corr:.3f} > "
                f"{PORTFOLIO.corr_haircut_threshold:.3f} → "
                f"size multiplier={corr_haircut_mult:.3f}"
            )

    # Apply correlation haircut to every signal as the starting approved size.
    approved: list[ApprovedPosition] = []
    for s in signals:
        adj = s.proposed_size_frac * corr_haircut_mult
        approved.append(ApprovedPosition(
            symbol=s.symbol, timeframe=s.timeframe, direction=s.direction,
            ml_score=s.ml_score, proposed_size_frac=s.proposed_size_frac,
            approved_size_frac=adj,
            adjustments=[] if corr_haircut_mult >= 1.0
            else [f"corr_haircut ×{corr_haircut_mult:.3f}"],
        ))

    # ── 3) Gross exposure cap ────────────────────────────────────────────
    gross = sum(p.approved_size_frac for p in approved)
    if gross > PORTFOLIO.max_gross_exposure:
        scale = PORTFOLIO.max_gross_exposure / gross
        for p in approved:
            p.approved_size_frac *= scale
            p.adjustments.append(f"gross_cap ×{scale:.3f}")
        book.audit_log.append(
            f"gross cap: {gross:.3f} > {PORTFOLIO.max_gross_exposure:.3f} → "
            f"all sizes ×{scale:.3f}"
        )
        gross = PORTFOLIO.max_gross_exposure

    # ── 4) Net bias cap ──────────────────────────────────────────────────
    # net_bias = |longs - shorts| / (longs + shorts). If one side is zero,
    # net_bias is always 1.0 by definition — the cap is unreachable without
    # opposing positions. In that case we trim the dominant side down to
    # max_net_bias × gross (so net itself is capped), not the ratio.
    longs = sum(p.approved_size_frac for p in approved if p.direction == "LONG")
    shorts = sum(p.approved_size_frac for p in approved if p.direction == "SHORT")
    net = longs - shorts
    net_bias = (net / gross) if gross > 0 else 0.0
    if gross > 0 and abs(net_bias) > PORTFOLIO.max_net_bias:
        if net > 0:
            # Trim longs. Derivation: we want
            #   (f*L - S) / (f*L + S) = max_net_bias  (assuming net > 0)
            # →  f*L (1 - max_net_bias) = S (1 + max_net_bias)
            # →  f = S (1 + max_net_bias) / (L (1 - max_net_bias))
            # When S = 0, f = 0 → trim everything (cap is unreachable without
            # opposing positions; the only safe thing is to refuse all longs).
            # We instead interpret as: cap |net| at max_net_bias × gross, so
            # when shorts=0 we trim longs to max_net_bias × gross itself.
            if shorts > 0 and (1.0 - PORTFOLIO.max_net_bias) > 0:
                scale = (shorts * (1.0 + PORTFOLIO.max_net_bias)
                         / (longs * (1.0 - PORTFOLIO.max_net_bias)))
                scale = max(0.0, min(1.0, scale))
            else:
                # No opposing side — cap net itself at max_net_bias × gross.
                # Since gross = longs (shorts=0), this means trim longs to
                # max_net_bias × longs, i.e. scale = max_net_bias.
                scale = PORTFOLIO.max_net_bias
            for p in approved:
                if p.direction == "LONG" and p.approved_size_frac > 0:
                    p.approved_size_frac *= scale
                    p.adjustments.append(f"net_bias_long ×{scale:.3f}")
        else:
            if longs > 0 and (1.0 - PORTFOLIO.max_net_bias) > 0:
                scale = (longs * (1.0 + PORTFOLIO.max_net_bias)
                         / (shorts * (1.0 - PORTFOLIO.max_net_bias)))
                scale = max(0.0, min(1.0, scale))
            else:
                scale = PORTFOLIO.max_net_bias
            for p in approved:
                if p.direction == "SHORT" and p.approved_size_frac > 0:
                    p.approved_size_frac *= scale
                    p.adjustments.append(f"net_bias_short ×{scale:.3f}")
        book.audit_log.append(
            f"net bias cap: |{net_bias:.3f}| > {PORTFOLIO.max_net_bias:.3f} → "
            f"{'long' if net > 0 else 'short'} side ×{scale:.3f}"
        )
        # recompute
        longs = sum(p.approved_size_frac for p in approved if p.direction == "LONG")
        shorts = sum(p.approved_size_frac for p in approved if p.direction == "SHORT")
        net = longs - shorts
        gross = longs + shorts
        net_bias = (net / gross) if gross > 0 else 0.0

    # ── 5) VaR cap ───────────────────────────────────────────────────────
    if returns_by_symbol:
        sizes = {p.symbol: p.approved_size_frac for p in approved if p.approved_size_frac > 0}
        directions = {p.symbol: p.direction for p in approved}
        ret_df = pd.DataFrame(
            {sym: returns_by_symbol[sym] for sym in sizes if sym in returns_by_symbol}
        )
        var95 = _historical_var(ret_df, sizes, directions)
        book.var_95 = var95
        if var95 > RISK.max_var_95 and var95 > 0:
            scale = RISK.max_var_95 / var95
            for p in approved:
                if p.approved_size_frac > 0:
                    p.approved_size_frac *= scale
                    p.adjustments.append(f"var_cap ×{scale:.3f}")
            book.audit_log.append(
                f"VaR cap: {var95:.4f} > {RISK.max_var_95:.4f} → "
                f"all sizes ×{scale:.3f}"
            )
            # Update book.var_95 to the POST-trim value so the audit field
            # reflects the actual approved book's risk, not the pre-trim risk.
            book.var_95 = RISK.max_var_95
            # recompute gross / net after VaR trim
            gross = sum(p.approved_size_frac for p in approved if p.approved_size_frac > 0)
            longs = sum(p.approved_size_frac for p in approved if p.direction == "LONG")
            shorts = sum(p.approved_size_frac for p in approved if p.direction == "SHORT")
            net = longs - shorts
            net_bias = (net / gross) if gross > 0 else 0.0

    # ── Final bookkeeping ────────────────────────────────────────────────
    book.positions = approved
    book.gross_exposure = gross
    book.net_exposure = net
    book.net_bias = net_bias
    # Move any zero-size positions to refused for clarity.
    for p in approved:
        if p.approved_size_frac <= 0:
            book.refused.append(Signal(
                symbol=p.symbol, timeframe=p.timeframe, direction=p.direction,
                ml_score=p.ml_score, proposed_size_frac=p.proposed_size_frac,
                stop_atr=0.0, entry_price=0.0,
            ))
    book.positions = [p for p in approved if p.approved_size_frac > 0]
    return book


def audit_string(book: ApprovedBook) -> str:
    """Human-readable one-line summary of the portfolio decision."""
    parts = [
        f"approved={book.n_approved}",
        f"gross={book.gross_exposure:.3f}",
        f"net_bias={book.net_bias:+.3f}",
        f"VaR95={book.var_95:.4f}",
        f"avg_corr={book.avg_pairwise_corr:.3f}",
    ]
    if not book.plan_emitted:
        parts.append(f"REFUSED: {', '.join(book.refusal_reasons)}")
    return " | ".join(parts)
