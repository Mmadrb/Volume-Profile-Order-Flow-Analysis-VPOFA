"""
vpofa6.sizing — realized-payoff Kelly sizing.

Phase-1 audit finding #28: vpofa6/__init__.py lists "Realized-payoff Kelly
(no hardcoded 1:1)" as a fixed audit finding, and config.RISK.min_trades_for_kelly
existed as a gate ready for it — but no Kelly function existed anywhere in
the package. This is that function.

It is also a fix for a second, separate finding (#7.1.7 in the legacy-system
audit): the old system fed raw classifier accuracy into Kelly as if it were
"win rate". Accuracy and P(win | trade taken) are not the same number under
class imbalance. This module only ever uses realized fills from vpofa6.ledger
— actual outcomes of actual trades — never model accuracy.
"""

from __future__ import annotations

import logging

from .config import RISK, MODEL
from .ledger import realized_stats

log = logging.getLogger("vpofa6.sizing")


def kelly_fraction(win_rate: float, payoff_ratio: float) -> float:
    """Classic Kelly criterion: f* = p - (1-p)/b.

    p = win rate, b = payoff ratio (avg win / avg loss). Negative or
    undefined edge clips to 0 — Kelly never recommends betting against
    yourself, and a payoff_ratio of 0/NaN means "no losses recorded yet",
    which is not enough information to size on, not a green light to size
    infinitely.
    """
    if payoff_ratio is None or payoff_ratio != payoff_ratio or payoff_ratio <= 0:
        return 0.0
    f = win_rate - (1.0 - win_rate) / payoff_ratio
    return max(0.0, f)


def realized_payoff_kelly_size(
    symbol: str,
    timeframe: str,
    ml_score: float | None = None,
    fractional: float = 0.5,
    source: str | None = None,
    portfolio_haircut: float = 1.0,
) -> dict:
    """The actual sizing decision for a signal on (symbol, timeframe).

    Returns a dict (not just a float) so the caller can see *why* — this is
    a risk-sizing function; silently returning a number invites exactly the
    kind of blind trust the Phase-1 audit flagged as the problem with the
    legacy system's accuracy-as-win-rate shortcut.

    Sequence:
      1. Below RISK.min_trades_for_kelly realized fills -> flat, conservative
         RISK.max_risk_per_trade. This gate existed in config from day one
         and was never actually enforced anywhere either.
      2. Otherwise: half-Kelly (fractional=0.5 by default — full Kelly is
         well known to be too aggressive for real capital) on REALIZED
         win-rate/payoff-ratio, then hard-capped at RISK.max_risk_per_trade
         regardless of what Kelly recommends — the risk config is a ceiling,
         Kelly is never allowed to override it upward.
      3. If ml_score is given, linearly throttle down (never up) as score
         approaches MODEL.min_ml_score, the existing signal-quality floor.
      4. Phase-2 NEW: portfolio_haircut (default 1.0 = no haircut) is applied
         LAST, after every per-signal gate. This is what the portfolio risk
         manager passes in when the candidate book is correlated, over-gross,
         or over-VaR. It is a multiplier in [0, 1] only — the per-signal
         function never lets the portfolio context push a size above the
         per-signal Kelly ceiling.
    """
    stats = realized_stats(symbol, timeframe, source=source)

    if stats is None or stats["n_trades"] < RISK.min_trades_for_kelly:
        n = 0 if stats is None else stats["n_trades"]
        # Portfolio haircut still applies even in flat-default mode.
        size = RISK.max_risk_per_trade * max(0.0, min(1.0, portfolio_haircut))
        return {
            "size_frac": size,
            "method": "flat_default",
            "reason": (f"only {n} realized fills, need {RISK.min_trades_for_kelly} "
                       f"for Kelly"),
            "n_trades": n,
            "portfolio_haircut": portfolio_haircut,
        }

    f_full = kelly_fraction(stats["win_rate"], stats["payoff_ratio"])
    f_frac = f_full * fractional

    confidence_mult = 1.0
    if ml_score is not None:
        lo, hi = MODEL.min_ml_score, 1.0
        confidence_mult = 0.0 if ml_score <= lo else min(1.0, (ml_score - lo) / (hi - lo))

    # Clamp portfolio_haircut to [0, 1] — it can only ever reduce size.
    haircut = max(0.0, min(1.0, portfolio_haircut))
    size = min(f_frac * confidence_mult, RISK.max_risk_per_trade) * haircut
    return {
        "size_frac": size,
        "method": "realized_payoff_kelly",
        "win_rate": stats["win_rate"],
        "payoff_ratio": stats["payoff_ratio"],
        "kelly_full": f_full,
        "kelly_fractional": f_frac,
        "confidence_mult": confidence_mult,
        "portfolio_haircut": haircut,
        "capped_at_risk_limit": size >= RISK.max_risk_per_trade,
        "n_trades": stats["n_trades"],
    }
