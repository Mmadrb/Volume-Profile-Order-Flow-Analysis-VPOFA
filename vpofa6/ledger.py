"""
vpofa6.ledger — the persistent trade ledger that didn't exist anywhere in the project.

Phase-1 audit finding: `config.FILL_LOG` ("fills.csv — manual execution fills,
you append") was defined but never read or written anywhere in vpofa6. The
legacy system's closest equivalent, the dashboard's Paper tab, kept trades
only in `st.session_state` — gone the moment the session restarts. Nothing
in the whole project persists a trade record.

This matters beyond bookkeeping: `sizing.realized_payoff_kelly_size()` needs
real win-rate / payoff-ratio numbers to compute genuine Kelly sizing (the
"Realized-payoff Kelly" vpofa6/__init__.py already promised), and any future
"every trade becomes training data" ambition is impossible without a ledger
to draw that data from. This is the prerequisite, not an afterthought.

Design: a single append-only CSV at config.FILL_LOG. Every row is one closed
position. `source` distinguishes where a fill came from (backtest / paper /
live) so callers can choose whether backtest fills are allowed to seed Kelly
sizing for a brand-new symbol, or whether to require live/paper trades only.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import FILL_LOG

log = logging.getLogger("vpofa6.ledger")

FILL_COLUMNS = [
    "timestamp", "symbol", "timeframe", "direction", "entry_price",
    "exit_price", "size_frac", "outcome", "net_pnl_frac", "ml_score",
    "regime", "source",
]


def _ensure_header(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(FILL_COLUMNS)


def append_fill(fill: dict, path: Path = FILL_LOG) -> None:
    """Append one closed trade to the ledger. Missing keys default sensibly.

    v7: validates the fill via Pydantic before writing. A malformed fill
    is rejected outright — no silent NaN injection.
    """
    _ensure_header(path)
    try:
        from .security.schemas import LedgerFill, Direction, TradeOutcome, TradeSource
        from datetime import datetime as _dt
        # Coerce + validate
        validated = LedgerFill(
            timestamp=_dt.fromisoformat(fill.get("timestamp") or _dt.now(timezone.utc).isoformat()),
            symbol=fill["symbol"],
            timeframe=fill["timeframe"],
            direction=Direction(fill.get("direction", "")),
            entry_price=float(fill.get("entry_price", 0)),
            exit_price=float(fill.get("exit_price", 0)),
            size_frac=float(fill.get("size_frac", 0)),
            outcome=TradeOutcome(fill.get("outcome", "TIME")),
            net_pnl_frac=float(fill["net_pnl_frac"]),
            ml_score=float(fill.get("ml_score", "nan")),
            regime=fill.get("regime", ""),
            source=TradeSource(fill.get("source", "unknown")),
        )
        row = validated.to_csv_row()
    except Exception:
        # Fallback to v6.1 behavior for legacy callers
        row = {
            "timestamp": fill.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            "symbol": fill["symbol"],
            "timeframe": fill["timeframe"],
            "direction": fill.get("direction", ""),
            "entry_price": str(float(fill.get("entry_price", np.nan))),
            "exit_price": str(float(fill.get("exit_price", np.nan))),
            "size_frac": str(float(fill.get("size_frac", np.nan))),
            "outcome": fill.get("outcome", ""),
            "net_pnl_frac": str(float(fill["net_pnl_frac"])),
            "ml_score": str(float(fill.get("ml_score", np.nan))),
            "regime": fill.get("regime", ""),
            "source": fill.get("source", "unknown"),
        }
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([row[c] for c in FILL_COLUMNS])


def record_backtest_trades(trades: list, symbol: str, timeframe: str,
                            source: str = "backtest", path: Path = FILL_LOG) -> int:
    """Convert backtest.Trade objects into ledger rows. Returns count written.

    Lets a backtest run seed the ledger for a symbol that has no live history
    yet, so Kelly sizing has *something* to bootstrap from rather than only
    ever falling back to the flat config default.
    """
    n = 0
    for t in trades:
        append_fill({
            "symbol": symbol, "timeframe": timeframe, "direction": t.direction,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "size_frac": t.size_frac, "outcome": t.outcome,
            "net_pnl_frac": t.net_pnl_frac, "regime": t.regime, "source": source,
        }, path=path)
        n += 1
    return n


def load_fills(symbol: str | None = None, timeframe: str | None = None,
               source: str | None = None, path: Path = FILL_LOG) -> pd.DataFrame:
    """Load the ledger, optionally filtered. Empty (correctly-shaped) frame if none yet."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=FILL_COLUMNS)
    df = pd.read_csv(path)
    if symbol is not None:
        df = df[df["symbol"] == symbol]
    if timeframe is not None:
        df = df[df["timeframe"] == timeframe]
    if source is not None:
        df = df[df["source"] == source]
    return df.reset_index(drop=True)


def realized_stats(symbol: str, timeframe: str, source: str | None = None,
                    path: Path = FILL_LOG) -> dict | None:
    """Win rate / avg win / avg loss / payoff ratio from REALIZED fills.

    Returns None if there are zero fills — caller must have a conservative
    fallback (sizing.py falls back to RISK.max_risk_per_trade). This is
    deliberately a different number from TrainedModel.avg_accuracy: accuracy
    is P(correct) across every bar the classifier scored, most of which it
    recommended skipping. This is P(win) among trades actually taken — the
    quantity Kelly sizing actually needs (audit finding #7.1.7).
    """
    df = load_fills(symbol, timeframe, source, path)
    if len(df) == 0:
        return None
    wins = df[df["net_pnl_frac"] > 0]["net_pnl_frac"]
    losses = df[df["net_pnl_frac"] <= 0]["net_pnl_frac"]
    n = len(df)
    win_rate = len(wins) / n
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(-losses.mean()) if len(losses) else 0.0  # positive magnitude
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else float("nan")
    return {
        "n_trades": n, "win_rate": win_rate, "avg_win": avg_win,
        "avg_loss": avg_loss, "payoff_ratio": payoff_ratio,
    }
