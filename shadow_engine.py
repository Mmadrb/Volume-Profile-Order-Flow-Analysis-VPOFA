"""Shadow Mode for VPOFA: Champion and Challenger on the same forward bars.

Shadow Mode runs a second regime model (the challenger) next to the champion
model without sending any order. Each arm (``champion`` and ``challenger``)
keeps its own simulated ledger in SQLite (table ``shadow_trades``).

Rules shared by both arms:
  - the same VP strategy rule, the same risk config and the same capital;
  - the same forward closed bars, stream by stream;
  - signal at the close of bar i, entry at the close of bar i+1 with adverse
    entry slippage (the paper rule). The entry bar is not marked;
  - stop is checked before the target; time exit at the bar close;
  - costs: entry slippage + commission on entry and exit, no exit slippage,
    no funding (the same cost model as the paper Execution Service).

This module only computes numbers. It never sends an order to any service.
The Trading Runner writes the ledger; the Learning Job and the dashboard
read it.
"""

from __future__ import annotations

from typing import Any, Optional

SHADOW_COST_NOTE = (
    "Shadow fills copy the paper rule and cost model: entry at the next bar "
    "close with adverse slippage, commission on entry and exit, no exit "
    "slippage, no funding. Entry bar is not marked; stop is checked before "
    "the target."
)


def entry_fill(close: float, action: str, costs: Any) -> float:
    """Paper-style entry fill: close price plus adverse slippage."""
    slip = float(costs.slippage_per_side)
    px = float(close)
    return px * (1.0 + slip) if str(action).upper() == "LONG" else px * (1.0 - slip)


def entry_fee(qty: float, price: float, costs: Any) -> float:
    return abs(float(qty) * float(price)) * float(costs.commission_per_side)


def close_pnl(trade: dict[str, Any], exit_price: float, exit_reason: str,
              costs: Any) -> dict[str, Any]:
    """Close one shadow trade. ``trade['fees']`` already holds the entry fee."""
    qty = float(trade.get("qty") or 0.0)
    entry = float(trade.get("entry_price") or 0.0)
    px = float(exit_price)
    direction = 1.0 if str(trade.get("action") or "").upper() == "LONG" else -1.0
    gross = (px - entry) * qty * direction
    fees_in = float(trade.get("fees") or 0.0)
    fees_out = entry_fee(qty, px, costs)
    fees = fees_in + fees_out
    net = gross - fees
    risk = float(trade.get("risk_amount") or 0.0)
    return {
        "exit_price": px,
        "exit_reason": str(exit_reason),
        "gross_pnl": round(gross, 8),
        "fees": round(fees, 8),
        "net_pnl": round(net, 8),
        "r_multiple": None if risk <= 0 else round(net / risk, 6),
    }


def summarize(trades: list[dict[str, Any]], initial_capital: float = 10000.0,
              *, include_curve: bool = False) -> dict[str, Any]:
    """Closed-trade summary of one shadow arm, net of costs."""
    initial = float(initial_capital)
    closed = [t for t in trades if str(t.get("status") or "").upper() == "CLOSED"]
    closed.sort(key=lambda t: (str(t.get("exit_ts") or ""), int(t.get("id") or 0)))
    pnls = [float(t.get("net_pnl") or 0.0) for t in closed]
    n = len(closed)
    total = float(sum(pnls))
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x < 0]
    gross_profit = float(sum(wins))
    gross_loss = float(-sum(losses))
    profit_factor: Optional[float] = None
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 4)
    equity = initial
    peak = initial
    max_dd = 0.0
    curve: list[dict[str, Any]] = []
    for t, pnl in zip(closed, pnls):
        equity += pnl
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak * 100.0)
        if include_curve:
            curve.append({
                "time": t.get("exit_ts"), "equity": round(equity, 6),
                "net_pnl": round(pnl, 6), "stream": t.get("stream"),
                "exit_reason": t.get("exit_reason"),
            })
    holds = [float(t.get("holding_bars") or 0.0) for t in closed]
    out: dict[str, Any] = {
        "trades": n,
        "net_pnl": round(total, 6),
        "net_pnl_pct": round(total / initial * 100.0, 4) if initial > 0 else 0.0,
        "expectancy": round(total / n, 6) if n else 0.0,
        "win_rate": round(len(wins) / n, 4) if n else 0.0,
        "profit_factor": profit_factor,
        "gross_profit": round(gross_profit, 6),
        "gross_loss": round(gross_loss, 6),
        "max_drawdown_pct": round(max_dd, 4),
        "initial_capital": initial,
        "final_equity": round(equity, 6),
        "avg_holding_bars": round(sum(holds) / len(holds), 3) if holds else 0.0,
        "first_exit": closed[0].get("exit_ts") if closed else None,
        "last_exit": closed[-1].get("exit_ts") if closed else None,
    }
    if include_curve:
        out["equity_curve"] = curve
    return out


def compare(
    *, model_id: str, champion_id: str,
    challenger_trades: list[dict[str, Any]], champion_trades: list[dict[str, Any]],
    initial_capital: float = 10000.0,
    min_trades: int = 100, min_baseline_trades: int = 30,
) -> dict[str, Any]:
    """Compare the challenger arm with the champion arm after costs.

    ``trade_edge_improved`` is True only when the challenger has at least
    ``min_trades`` closed shadow trades, the champion arm has at least
    ``min_baseline_trades`` closed shadow trades on the same forward bars, and
    the challenger has both higher net PnL and higher expectancy per trade.
    """
    ch = summarize(challenger_trades, initial_capital)
    cp = summarize(champion_trades, initial_capital)
    n = int(ch["trades"])
    n_base = int(cp["trades"])
    delta_net = round(float(ch["net_pnl"]) - float(cp["net_pnl"]), 6)
    delta_exp = round(float(ch["expectancy"]) - float(cp["expectancy"]), 6)
    reasons: list[str] = []
    if n < int(min_trades):
        reasons.append(
            f"Challenger needs at least {int(min_trades)} closed shadow trades (has {n})."
        )
    if n_base < int(min_baseline_trades):
        reasons.append(
            f"Champion arm needs at least {int(min_baseline_trades)} closed shadow trades "
            f"for a fair comparison (has {n_base})."
        )
    if not (delta_net > 0 and delta_exp > 0):
        reasons.append(
            f"Challenger minus champion arm: net PnL {delta_net:+.2f}, expectancy "
            f"{delta_exp:+.2f}. Both must be positive after costs."
        )
    edge = bool(n >= int(min_trades) and n_base >= int(min_baseline_trades)
                and delta_net > 0 and delta_exp > 0)
    return {
        "model_id": str(model_id),
        "champion_model_id": str(champion_id),
        "arm": "challenger",
        "n_trades": n,
        "champion_n_trades": n_base,
        "trade_edge_improved": edge,
        "net_pnl_delta": delta_net,
        "expectancy_delta": delta_exp,
        "min_trades": int(min_trades),
        "min_baseline_trades": int(min_baseline_trades),
        "challenger": ch,
        "champion": cp,
        "reasons": reasons,
        "cost_model": SHADOW_COST_NOTE,
    }
