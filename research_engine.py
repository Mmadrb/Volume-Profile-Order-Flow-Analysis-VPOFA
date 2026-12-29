"""Research engine: comparable backtests, cost sensitivity and experiments.

Phase 4 arms (same data, periods, costs, slippage, sizing and risk limits):
  A. baseline - existing VPOFA VP strategy, no regime filter.
  B. rule     - VPOFA + rule-based regime filter.
  C. lightgbm - VPOFA + LightGBM regime filter.
  D. hmm      - VPOFA + HMM regime filter.

Every arm uses chronological walk-forward regime predictions (out-of-sample)
and the same strategy rule, cost model and risk model.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from data_layer import DataLayer, frame_hash, prepare_ohlcv, validate_ohlcv, dataset_version
from ml_pipeline import MODEL_VERSION, _vp_arrays_at
from regime_engine import (
    REGIME_FEATURES, REGIMES, RegimeWalkForwardResult, build_regime_features,
    label_regime, walk_forward_regime_predictions,
)
from strategy_engine import (
    CostModel, DEFAULT_REGIME_PERMISSIONS, RiskState, StrategyRiskConfig,
    TradeDecision, decide_trade, strategy_signals,
)

BARS_PER_YEAR = {
    "1m": 525600, "5m": 105120, "15m": 35040, "30m": 17520,
    "1h": 8760, "2h": 4380, "4h": 2190, "6h": 1460, "12h": 730, "1d": 365,
}
FUNDING_EVERY = {"5m": 96, "15m": 32, "30m": 16, "1h": 8, "2h": 4, "4h": 2, "1d": 1}
ARM_MODEL = {"baseline": None, "rule": "rule", "lightgbm": "lightgbm", "hmm": "hmm"}
ARM_LABELS = {
    "baseline": "A. VPOFA without regime filter",
    "rule": "B. VPOFA + rule regime filter",
    "lightgbm": "C. VPOFA + LightGBM regime filter",
    "hmm": "D. VPOFA + HMM regime filter",
}


# ─────────────────────────────────────────────────────────────────────────────
# RESULT AND STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    symbol: str = ""
    timeframe: str = ""
    arm: str = "baseline"
    initial_capital: float = 10000.0
    final_equity: float = 10000.0
    balance: float = 10000.0
    peak_equity: float = 10000.0
    max_drawdown_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    net_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    expectancy_pct: float = 0.0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    payoff_ratio: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    total_trades: int = 0
    long_trades: int = 0
    short_trades: int = 0
    avg_holding_bars: float = 0.0
    exposure_pct: float = 0.0
    turnover: float = 0.0
    fees_total: float = 0.0
    slippage_total: float = 0.0
    funding_total: float = 0.0
    reconciliation_error: float = 0.0
    expectancy_ci_low: Optional[float] = None
    expectancy_ci_high: Optional[float] = None
    win_rate_ci_low: Optional[float] = None
    win_rate_ci_high: Optional[float] = None
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    drawdown_curve: list[dict[str, Any]] = field(default_factory=list)
    monthly_returns_pct: dict[str, float] = field(default_factory=dict)
    trades: list[dict[str, Any]] = field(default_factory=list)
    by_regime: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_symbol: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_timeframe: dict[str, dict[str, Any]] = field(default_factory=dict)
    reject_reasons: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    simplified_margin: bool = True
    flat_funding: bool = True
    costs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_curves: bool = True) -> dict[str, Any]:
        d = asdict(self)
        if not include_curves:
            d.pop("equity_curve", None)
            d.pop("drawdown_curve", None)
            d.pop("trades", None)
        return d


def _block_bootstrap_ci(
    values: list[float] | np.ndarray, stat_fn, block: int = 10,
    n_resamples: int = 1000, seed: int = 42,
) -> tuple[Optional[float], Optional[float]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return None, None
    block = max(1, min(int(block), n))
    n_blocks = int(math.ceil(n / block))
    max_start = max(1, n - block + 1)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(int(n_resamples)):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample = np.concatenate([arr[s:s + block] for s in starts])[:n]
        val = stat_fn(sample)
        if np.isfinite(val):
            boots.append(val)
    if not boots:
        return None, None
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _stats_for_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    pnls = [float(t["net_pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    n = len(pnls)
    gross_win = float(sum(wins))
    gross_loss = float(abs(sum(losses)))
    returns_pct = [
        float(t["net_pnl"]) / float(t["notional"]) * 100.0
        for t in trades if float(t.get("notional") or 0) > 0
    ]
    return {
        "trades": n,
        "net_pnl": float(sum(pnls)),
        "win_rate": float(len(wins) / n) if n else 0.0,
        "avg_win": float(np.mean(wins)) if wins else 0.0,
        "avg_loss": float(np.mean(losses)) if losses else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "expectancy": float(np.mean(pnls)) if n else 0.0,
        "expectancy_pct": float(np.mean(returns_pct)) if returns_pct else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST (single position, shared strategy rule)
# ─────────────────────────────────────────────────────────────────────────────

def run_regime_backtest(
    df: pd.DataFrame,
    regime_pred: Optional[pd.DataFrame] = None,
    *,
    symbol: str = "",
    timeframe: str = "1h",
    costs: Optional[CostModel] = None,
    risk: Optional[StrategyRiskConfig] = None,
    regime_enabled: bool = True,
    arm: str = "baseline",
    initial_capital: float = 10000.0,
    vp_window: int = 200,
    vp_bins: int = 80,
    seed: int = 42,
    regime_permissions: Optional[dict[str, list[str]]] = None,
) -> BacktestResult:
    """Backtest the VPOFA VP strategy with an optional regime filter.

    Entries happen at the CLOSE of the bar after the signal bar. This is the
    same rule as the paper runner. The entry bar is not used to check stop
    or target. A signal needs at least ``vp_window`` closed bars. Stop-loss
    is checked before take-profit inside a bar (conservative). PnL is net of
    entry fee, exit fee, exit slippage and flat funding. One position at a
    time. Signals use a past-only volume profile at the signal bar close.
    """
    costs = costs or CostModel()
    risk = risk or StrategyRiskConfig()
    if df is None or len(df) < 30:
        return BacktestResult(symbol=symbol, timeframe=timeframe, arm=arm,
                              initial_capital=initial_capital, final_equity=initial_capital,
                              balance=initial_capital, peak_equity=initial_capital,
                              costs=costs.to_dict())
    risk_perms = regime_permissions if regime_permissions is not None else risk.regime_permissions
    needed = ("open", "high", "low", "close", "volume")
    if any(c not in df.columns for c in needed):
        df = prepare_ohlcv(df, timeframe)
    else:
        df = df.copy()
    atr_col = "atr_smoothed" if "atr_smoothed" in df.columns else ("atr" if "atr" in df.columns else None)
    if atr_col is None:
        df["atr"] = _atr(df)
        atr_col = "atr"

    reg_map: dict[Any, dict[str, Any]] = {}
    if regime_pred is not None and len(regime_pred) > 0:
        reg_map = {ts: row for ts, row in regime_pred.to_dict(orient="index").items()}

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    atrs = df[atr_col].to_numpy(dtype=float)
    n = len(df)
    rng = np.random.default_rng(seed)
    funding_every = FUNDING_EVERY.get(timeframe, 8)
    bars_per_year = BARS_PER_YEAR.get(timeframe, 8760)

    capital = float(initial_capital)
    state = RiskState(balance=capital, equity=capital, peak_equity=capital,
                      day_start_equity=capital)
    position: Optional[dict[str, Any]] = None
    pending: Optional[TradeDecision] = None
    pending_signal: Optional[dict[str, Any]] = None
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    drawdown_curve: list[dict[str, Any]] = []
    fees_total = slippage_total = funding_total = 0.0
    reject_reasons: dict[str, int] = {}
    bars_in_position = 0

    def _reject(reason: str) -> None:
        text = reason.split(":")[0].strip()[:80]
        reject_reasons[text] = reject_reasons.get(text, 0) + 1

    def _momentum(ts: Any) -> float:
        try:
            loc = df.index.get_loc(ts)
        except KeyError:
            return 0.0
        if not isinstance(loc, (int, np.integer)) or loc < 20:
            return 0.0
        return float(np.tanh((closes[loc] / closes[loc - 20] - 1.0) * 10.0))

    # Initial equity point
    equity_curve.append({"time": df.index[0].isoformat(), "equity": capital, "balance": capital})

    for i in range(n):
        bar_time = df.index[i]
        day = str(pd.Timestamp(bar_time).date())
        state.roll_day(day)

        # 1) Enter a pending decision at this bar's close (same as paper).
        if pending is not None and position is None:
            dec = pending
            pending = None
            c = closes[i]
            if np.isfinite(c) and c > 0:
                slip = abs(rng.normal(0.0, costs.slippage_per_side * c))
                fill = c + slip if dec.action == "LONG" else c - slip
                gap_ok = (dec.stop < fill < dec.take_profit) if dec.action == "LONG" else (
                    dec.take_profit < fill < dec.stop
                )
                if gap_ok and dec.qty > 0:
                    entry_fee = dec.notional * costs.commission_per_side
                    capital -= entry_fee
                    fees_total += entry_fee
                    entry_slip_usd = dec.notional * (slip / fill) if fill > 0 else 0.0
                    slippage_total += entry_slip_usd
                    position = {
                        "direction": dec.action,
                        "entry": float(fill), "stop": float(dec.stop), "tp": float(dec.take_profit),
                        "qty": float(dec.qty), "notional": float(dec.notional),
                        "entry_fee": float(entry_fee), "entry_slip_usd": float(entry_slip_usd),
                        "funding": 0.0, "entry_idx": i, "entry_time": bar_time,
                        "signal_time": pending_signal.get("signal_time") if pending_signal else bar_time,
                        "regime": dec.regime, "regime_confidence": float(dec.regime_confidence),
                        "entry_reason": " | ".join(dec.reasons),
                        "size_fraction": float(dec.size_fraction),
                        "risk_amount": float(dec.risk_amount),
                        "time_exit_bars": int(dec.time_exit_bars),
                    }
                    state.open_positions = 1
                    state.exposure_notional = dec.notional
                    state.open_symbols = {symbol: dec.notional}
            pending_signal = None

        # 2) Manage an open position with this bar's high/low.
        # The entry bar is skipped: the position was filled at its close, so
        # stop/target marking starts on the next bar (same as paper mark).
        if position is not None and i > position["entry_idx"]:
            bars_held = i - position["entry_idx"]
            bars_in_position += 1
            if bars_held > 0 and funding_every > 0 and bars_held % funding_every == 0:
                funding = position["notional"] * costs.funding_rate_per_8h
                capital -= funding
                funding_total += funding
                position["funding"] += funding

            def _close(exit_kind: str, raw_price: float, slip_px: float) -> None:
                nonlocal capital, position, fees_total, slippage_total
                pos = position
                if pos is None:
                    return
                fill = float(raw_price)
                if pos["direction"] == "LONG":
                    gross = (fill - pos["entry"]) * pos["qty"]
                else:
                    gross = (pos["entry"] - fill) * pos["qty"]
                exit_fee = abs(fill * pos["qty"]) * costs.commission_per_side
                capital += gross - exit_fee
                fees_total += exit_fee
                exit_slip_usd = pos["qty"] * abs(slip_px)
                slippage_total += exit_slip_usd
                net = gross - pos["entry_fee"] - exit_fee - pos["funding"]
                trades.append({
                    "symbol": symbol, "timeframe": timeframe,
                    "signal_time": pos["signal_time"].isoformat() if hasattr(pos["signal_time"], "isoformat") else str(pos["signal_time"]),
                    "entry_time": pos["entry_time"].isoformat() if hasattr(pos["entry_time"], "isoformat") else str(pos["entry_time"]),
                    "exit_time": bar_time.isoformat() if hasattr(bar_time, "isoformat") else str(bar_time),
                    "direction": pos["direction"],
                    "entry": round(float(pos["entry"]), 8),
                    "exit": round(float(fill), 8),
                    "stop": round(float(pos["stop"]), 8),
                    "take_profit": round(float(pos["tp"]), 8),
                    "qty": round(float(pos["qty"]), 8),
                    "notional": round(float(pos["notional"]), 4),
                    "size_fraction": round(float(pos["size_fraction"]), 4),
                    "risk_amount": round(float(pos["risk_amount"]), 4),
                    "regime": pos["regime"],
                    "regime_confidence": round(float(pos["regime_confidence"]), 4),
                    "entry_reason": pos["entry_reason"],
                    "exit_reason": exit_kind,
                    "gross_pnl": round(float(gross), 6),
                    "fees": round(float(pos["entry_fee"] + exit_fee), 6),
                    "entry_fee": round(float(pos["entry_fee"]), 6),
                    "exit_fee": round(float(exit_fee), 6),
                    "slippage": round(float(pos["entry_slip_usd"] + exit_slip_usd), 6),
                    "funding": round(float(pos["funding"]), 6),
                    "net_pnl": round(float(net), 6),
                    "holding_bars": int(bars_held),
                    "level": pos["entry_reason"].split(" at ")[0] if pos["entry_reason"] else "",
                })
                position = None
                state.open_positions = 0
                state.exposure_notional = 0.0
                state.open_symbols = {}

            slip_exit = abs(rng.normal(0.0, costs.slippage_per_side * closes[i]))
            closed = False
            if position["direction"] == "LONG":
                if lows[i] <= position["stop"]:
                    _close("STOP_LOSS", position["stop"] - slip_exit, slip_exit)
                    closed = True
                elif highs[i] >= position["tp"]:
                    _close("TAKE_PROFIT", position["tp"] - slip_exit, slip_exit)
                    closed = True
            else:
                if highs[i] >= position["stop"]:
                    _close("STOP_LOSS", position["stop"] + slip_exit, slip_exit)
                    closed = True
                elif lows[i] <= position["tp"]:
                    _close("TAKE_PROFIT", position["tp"] + slip_exit, slip_exit)
                    closed = True
            if not closed and position is not None and bars_held >= int(position["time_exit_bars"]):
                _close("TIME_EXIT", closes[i], slip_exit * 0.0 + abs(rng.normal(0.0, costs.slippage_per_side * closes[i])))

        # 3) Mark equity, drawdown and risk state
        unreal = 0.0
        if position is not None:
            if position["direction"] == "LONG":
                unreal = (closes[i] - position["entry"]) * position["qty"]
            else:
                unreal = (position["entry"] - closes[i]) * position["qty"]
        state.balance = capital
        state.equity = capital + unreal
        state.peak_equity = max(state.peak_equity, state.equity)
        if state.equity < initial_capital * 0.1 and position is not None:
            _close("LIQUIDATION", closes[i], 0.0)
            state.balance = capital
            state.equity = capital
            state.peak_equity = max(state.peak_equity, state.equity)
        if state.drawdown_pct >= float(risk.max_drawdown_pct) and not state.halted:
            state.halted = True
            state.halt_reason = f"Drawdown reached {risk.max_drawdown_pct:.1f}%"
        equity_curve.append({
            "time": bar_time.isoformat(), "equity": round(float(state.equity), 4),
            "balance": round(float(capital), 4),
        })
        drawdown_curve.append({
            "time": bar_time.isoformat(),
            "drawdown_pct": round(float(state.drawdown_pct), 4),
        })

        # 4) Look for a new signal at this bar close (only when flat).
        # Need at least vp_window closed bars, same as the runner (NO_TRADE before).
        if position is None and pending is None and i + 1 < n and i + 1 >= vp_window:
            atr_i = atrs[i]
            if np.isfinite(atr_i) and atr_i > 0 and closes[i] > 0 and np.isfinite(closes[i]):
                vp_i = _vp_arrays_at(highs, lows, vols, i, bins=vp_bins, max_bars=vp_window)
                if vp_i:
                    sigs = strategy_signals(closes[i], vp_i, atr_i, risk)
                    if sigs:
                        best = max(sigs, key=lambda s: s.rr)
                        row = reg_map.get(bar_time)
                        if row is not None:
                            regime_ctx = {
                                "regime": str(row.get("regime", "UNCERTAIN")),
                                "confidence": float(row.get("confidence", 0.0) or 0.0),
                            }
                        else:
                            regime_ctx = {"regime": "UNCERTAIN", "confidence": 0.0}
                        dec = decide_trade(
                            best, regime_ctx, state, risk, costs, symbol=symbol,
                            regime_permissions=risk_perms, regime_enabled=regime_enabled,
                        )
                        if dec.approved and dec.qty > 0:
                            pending = dec
                            pending_signal = {"signal_time": bar_time}
                        else:
                            for r in dec.reasons:
                                if any(k in r for k in (
                                    "does not allow", "UNCERTAIN", "Reward/cost", "Max open",
                                    "Drawdown", "Daily loss", "Exposure", "Kill switch",
                                    "Trading halted",
                                )):
                                    _reject(r)

    # Close any open position at the last close
    if position is not None:
        pos = position
        fill = float(closes[-1])
        gross = ((fill - pos["entry"]) if pos["direction"] == "LONG" else (pos["entry"] - fill)) * pos["qty"]
        exit_fee = abs(fill * pos["qty"]) * costs.commission_per_side
        capital += gross - exit_fee
        fees_total += exit_fee
        net = gross - pos["entry_fee"] - exit_fee - pos["funding"]
        bar_time = df.index[-1]
        bars_held = (n - 1) - pos["entry_idx"]
        trades.append({
            "symbol": symbol, "timeframe": timeframe,
            "signal_time": pos["signal_time"].isoformat() if hasattr(pos["signal_time"], "isoformat") else str(pos["signal_time"]),
            "entry_time": pos["entry_time"].isoformat() if hasattr(pos["entry_time"], "isoformat") else str(pos["entry_time"]),
            "exit_time": bar_time.isoformat() if hasattr(bar_time, "isoformat") else str(bar_time),
            "direction": pos["direction"], "entry": round(float(pos["entry"]), 8),
            "exit": round(fill, 8), "stop": round(float(pos["stop"]), 8),
            "take_profit": round(float(pos["tp"]), 8), "qty": round(float(pos["qty"]), 8),
            "notional": round(float(pos["notional"]), 4),
            "size_fraction": round(float(pos["size_fraction"]), 4),
            "risk_amount": round(float(pos["risk_amount"]), 4),
            "regime": pos["regime"],
            "regime_confidence": round(float(pos["regime_confidence"]), 4),
            "entry_reason": pos["entry_reason"], "exit_reason": "END_OF_DATA",
            "gross_pnl": round(float(gross), 6),
            "fees": round(float(pos["entry_fee"] + exit_fee), 6),
            "entry_fee": round(float(pos["entry_fee"]), 6),
            "exit_fee": round(float(exit_fee), 6),
            "slippage": round(float(pos["entry_slip_usd"]), 6),
            "funding": round(float(pos["funding"]), 6),
            "net_pnl": round(float(net), 6), "holding_bars": int(bars_held),
            "level": "",
        })
        position = None
        state.open_positions = 0
        state.exposure_notional = 0.0
        state.balance = capital
        state.equity = capital
        state.peak_equity = max(state.peak_equity, state.equity)
        if equity_curve:
            equity_curve[-1]["equity"] = round(float(capital), 4)
            equity_curve[-1]["balance"] = round(float(capital), 4)

    # Metrics
    eq = np.array([float(p["equity"]) for p in equity_curve], dtype=float)
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([initial_capital])
    dd = (peak - eq) / np.where(peak > 0, peak, 1.0) * 100.0
    max_dd = float(dd.max()) if len(dd) else 0.0
    current_dd = float(dd[-1]) if len(dd) else 0.0
    bar_ret = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    std = float(bar_ret.std()) if len(bar_ret) > 1 else 0.0
    sharpe = float(bar_ret.mean() / std * math.sqrt(bars_per_year)) if std > 0 else 0.0
    downside = bar_ret[bar_ret < 0]
    dstd = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float(bar_ret.mean() / dstd * math.sqrt(bars_per_year)) if dstd > 0 else 0.0

    stats = _stats_for_trades(trades)
    pnls = [float(t["net_pnl"]) for t in trades]
    block = max(5, int(risk.max_holding_bars))
    exp_lo, exp_hi = _block_bootstrap_ci(pnls, lambda a: float(np.mean(a)), block=block)
    wr_lo, wr_hi = _block_bootstrap_ci(pnls, lambda a: float(np.mean(a > 0)), block=block)
    final_equity = float(state.equity)
    net_pnl_total = final_equity - initial_capital
    recon = net_pnl_total - float(sum(pnls))
    monthly = _monthly_returns(equity_curve)

    by_regime: dict[str, dict[str, Any]] = {}
    for reg in sorted({t["regime"] for t in trades}):
        by_regime[reg] = _stats_for_trades([t for t in trades if t["regime"] == reg])
    by_symbol = {symbol: _stats_for_trades(trades)} if trades else {}
    by_tf = {timeframe: _stats_for_trades(trades)} if trades else {}

    warnings: list[str] = []
    if len(trades) < 30:
        warnings.append(
            f"Only {len(trades)} trades (< 30): small sample. The confidence interval is wide."
        )
    if abs(recon) > 1e-4:
        warnings.append(f"Equity does not reconcile with trade PnL (difference {recon:.6f}).")
    if len(trades) == 0:
        warnings.append("No trades. The filter or risk limits rejected every signal.")

    return BacktestResult(
        symbol=symbol, timeframe=timeframe, arm=arm,
        initial_capital=float(initial_capital), final_equity=final_equity,
        balance=float(capital), peak_equity=float(state.peak_equity),
        max_drawdown_pct=max_dd, current_drawdown_pct=current_dd,
        net_pnl=float(net_pnl_total), total_pnl_pct=float(net_pnl_total / initial_capital * 100.0),
        profit_factor=float(stats["profit_factor"]), expectancy=float(stats["expectancy"]),
        expectancy_pct=float(stats["expectancy_pct"]), win_rate=float(stats["win_rate"]),
        avg_win=float(stats["avg_win"]), avg_loss=float(stats["avg_loss"]),
        payoff_ratio=(abs(stats["avg_win"] / stats["avg_loss"]) if stats["avg_loss"] else 0.0),
        sharpe_ratio=sharpe, sortino_ratio=sortino, total_trades=len(trades),
        long_trades=sum(1 for t in trades if t["direction"] == "LONG"),
        short_trades=sum(1 for t in trades if t["direction"] == "SHORT"),
        avg_holding_bars=float(np.mean([t["holding_bars"] for t in trades])) if trades else 0.0,
        exposure_pct=float(bars_in_position / n * 100.0) if n else 0.0,
        turnover=float(sum(t["notional"] for t in trades) / initial_capital) if initial_capital else 0.0,
        fees_total=fees_total, slippage_total=slippage_total, funding_total=funding_total,
        reconciliation_error=float(recon),
        expectancy_ci_low=exp_lo, expectancy_ci_high=exp_hi,
        win_rate_ci_low=wr_lo, win_rate_ci_high=wr_hi,
        equity_curve=equity_curve, drawdown_curve=drawdown_curve,
        monthly_returns_pct=monthly, trades=trades,
        by_regime=by_regime, by_symbol=by_symbol, by_timeframe=by_tf,
        reject_reasons=reject_reasons, warnings=warnings,
        simplified_margin=True, flat_funding=True, costs=costs.to_dict(),
    )


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"] - df["close"].shift()).abs()
    return pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(period).mean()


def _monthly_returns(equity_curve: list[dict[str, Any]]) -> dict[str, float]:
    if len(equity_curve) < 2:
        return {}
    s = pd.Series(
        [float(p["equity"]) for p in equity_curve],
        index=pd.to_datetime([p["time"] for p in equity_curve], utc=True),
    )
    month_end = s.groupby(s.index.tz_localize(None).to_period("M")).last()
    month_end.index = [str(p) for p in month_end.index]
    prev = month_end.shift(1)
    first = s.iloc[0]
    if len(month_end):
        prev.iloc[0] = first
    out: dict[str, float] = {}
    for period, val in month_end.items():
        base = float(prev.loc[period])
        if base > 0:
            out[str(period)] = float((val - base) / base * 100.0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# DATASET HELPERS, MULTI-TIMEFRAME ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────

def normalize_datasets(datasets: Any) -> list[dict[str, Any]]:
    """Accept a list of {symbol,timeframe,df} dicts or a {(symbol,tf): df} map."""
    out: list[dict[str, Any]] = []
    if isinstance(datasets, dict):
        for key, df in datasets.items():
            if isinstance(key, (tuple, list)) and len(key) == 2:
                symbol, tf = str(key[0]), str(key[1])
            else:
                symbol, tf = str(key), "1h"
            out.append({"symbol": symbol, "timeframe": tf, "df": df})
    else:
        for item in datasets or []:
            out.append({
                "symbol": str(item.get("symbol", "")),
                "timeframe": str(item.get("timeframe", "1h")),
                "df": item["df"],
            })
    return out


def merge_higher_timeframe_regime(
    df_ltf: pd.DataFrame, htf_regime: pd.DataFrame, htf_timeframe: str,
) -> pd.DataFrame:
    """Attach the last CLOSED higher-timeframe regime to each lower-timeframe bar.

    The higher-timeframe bar stamped at time T closes at T + duration. It is
    only visible to a lower-timeframe bar at time t when T + duration <= t.
    """
    from data_layer import timeframe_minutes
    out = pd.DataFrame(index=df_ltf.index, columns=["regime", "confidence"])
    if htf_regime is None or len(htf_regime) == 0:
        out["regime"] = "UNCERTAIN"
        out["confidence"] = 0.0
        return out
    right = htf_regime[["regime", "confidence"]].copy()
    idx = pd.DatetimeIndex(right.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    close_times = idx + pd.Timedelta(minutes=timeframe_minutes(htf_timeframe))
    right.index = close_times
    right = right.sort_index()
    left = pd.DataFrame(index=df_ltf.index)
    lidx = pd.DatetimeIndex(left.index)
    if lidx.tz is None:
        left.index = lidx.tz_localize("UTC")
    else:
        left.index = lidx.tz_convert("UTC")
    left = left.sort_index()
    merged = pd.merge_asof(left, right, left_index=True, right_index=True, direction="backward")
    merged["regime"] = merged["regime"].fillna("UNCERTAIN")
    merged["confidence"] = pd.to_numeric(merged["confidence"], errors="coerce").fillna(0.0)
    return merged


def apply_multi_timeframe_filter(
    ltf_regime: pd.DataFrame, htf_aligned: pd.DataFrame,
    permissions: Optional[dict[str, list[str]]] = None,
) -> pd.DataFrame:
    """Higher-timeframe regime filters lower-timeframe entries.

    A lower-timeframe regime is kept only if the higher-timeframe regime is
    confident and allows the same direction. Otherwise the bar is UNCERTAIN.
    """
    perms = permissions or DEFAULT_REGIME_PERMISSIONS
    out = ltf_regime.copy()
    htf_aligned = htf_aligned.reindex(out.index)
    for i in range(len(out)):
        lreg = str(out["regime"].iloc[i])
        hreg = str(htf_aligned["regime"].iloc[i]) if "regime" in htf_aligned.columns else "UNCERTAIN"
        hconf = float(htf_aligned["confidence"].iloc[i] or 0.0) if "confidence" in htf_aligned.columns else 0.0
        lallow = set(perms.get(lreg, []))
        hallow = set(perms.get(hreg, [])) if hconf > 0 else set()
        if not lallow or not (lallow & hallow) or hreg == "UNCERTAIN":
            out.iloc[i, out.columns.get_loc("regime")] = "UNCERTAIN"
        out.iloc[i, out.columns.get_loc("confidence")] = min(
            float(out["confidence"].iloc[i] or 0.0), hconf
        )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT RUNNER (arms A/B/C/D)
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate_metrics(results: list[BacktestResult], initial_capital: float) -> dict[str, Any]:
    trades = [t for r in results for t in r.trades]
    stats = _stats_for_trades(trades)
    total_net = float(sum(r.net_pnl for r in results))
    total_capital = initial_capital * max(1, len(results))
    pnls = [float(t["net_pnl"]) for t in trades]
    exp_lo, exp_hi = _block_bootstrap_ci(pnls, lambda a: float(np.mean(a)), block=10)
    return {
        "trades": stats["trades"],
        "net_pnl": total_net,
        "net_profit_pct": total_net / total_capital * 100.0 if total_capital else 0.0,
        "profit_factor": stats["profit_factor"],
        "expectancy": stats["expectancy"],
        "expectancy_pct": stats["expectancy_pct"],
        "win_rate": stats["win_rate"],
        "avg_win": stats["avg_win"],
        "avg_loss": stats["avg_loss"],
        "max_drawdown_pct": float(max((r.max_drawdown_pct for r in results), default=0.0)),
        "sharpe_ratio": float(np.mean([r.sharpe_ratio for r in results])) if results else 0.0,
        "sortino_ratio": float(np.mean([r.sortino_ratio for r in results])) if results else 0.0,
        "exposure_pct": float(np.mean([r.exposure_pct for r in results])) if results else 0.0,
        "turnover": float(sum(r.turnover for r in results)),
        "fees_total": float(sum(r.fees_total for r in results)),
        "slippage_total": float(sum(r.slippage_total for r in results)),
        "funding_total": float(sum(r.funding_total for r in results)),
        "avg_holding_bars": float(np.mean([t["holding_bars"] for t in trades])) if trades else 0.0,
        "expectancy_ci_low": exp_lo,
        "expectancy_ci_high": exp_hi,
        "warnings": [w for r in results for w in r.warnings],
    }


def _cost_label(pct: float) -> str:
    return f"{float(pct):.2f}%"


def run_research_experiment(
    datasets: Any,
    *,
    arms: tuple[str, ...] | list[str] = ("baseline", "rule", "lightgbm", "hmm"),
    cost_pct: float = 0.30,
    cost_sensitivity_pct: tuple[float, ...] = (0.0, 0.14, 0.30),
    funding_rate_per_8h: float = 0.0001,
    risk: Optional[StrategyRiskConfig] = None,
    initial_capital: float = 10000.0,
    n_folds: int = 5,
    embargo_bars: int = 10,
    min_train: int = 200,
    min_test: int = 50,
    min_confidence: float = 0.45,
    vp_window: int = 200,
    vp_bins: int = 40,
    include_vp: bool = True,
    holdout_frac: float = 0.0,
    model_kwargs: Optional[dict[str, Any]] = None,
    save: bool = True,
    created_by: str = "agent",
    experiment_id: Optional[str] = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Run arms A/B/C/D on identical data, folds, costs and risk limits.

    Returns a result dict with per-arm pooled metrics, per-dataset details,
    cost sensitivity, regime quality metrics and trade lists. When ``save``
    is true the full record is stored in the experiment registry.
    """
    risk = risk or StrategyRiskConfig()
    model_kwargs = dict(model_kwargs or {})
    dsets = normalize_datasets(datasets)
    if not dsets:
        raise ValueError("No datasets given.")
    exp_id = experiment_id or f"exp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    base_costs = CostModel.from_pct(cost_pct, funding_rate_per_8h)
    risk_perms = risk.regime_permissions
    logs: list[dict[str, Any]] = []

    def _log(msg: str, **extra: Any) -> None:
        logs.append({"time": datetime.now(timezone.utc).isoformat(), "message": msg, **extra})

    prepared: list[dict[str, Any]] = []
    for d in dsets:
        df = d["df"]
        symbol, tf = d["symbol"], d["timeframe"]
        rep = validate_ohlcv(df, tf, symbol)
        if validate and not rep.ok:
            raise ValueError(f"Data validation failed for {symbol} {tf}: {rep.errors}")
        if "atr_smoothed" not in df.columns:
            df = prepare_ohlcv(df, tf)
        prepared.append({
            "symbol": symbol, "timeframe": tf, "df": df,
            "dataset_version": dataset_version(df, tf, symbol),
            "data_hash": frame_hash(df), "rows": int(len(df)),
            "start": df.index[0].isoformat(), "end": df.index[-1].isoformat(),
        })

    dataset_versions = {f"{d['symbol']}|{d['timeframe']}": d["dataset_version"] for d in prepared}
    combined_hash = frame_hash(pd.DataFrame({"versions": pd.Series(dataset_versions)}))
    _log(f"Experiment {exp_id}: {len(prepared)} dataset(s), arms={list(arms)}")

    # Walk-forward regime predictions per dataset and per model arm
    regime_results: dict[str, dict[str, dict[str, Any]]] = {}
    wf_preds: dict[str, dict[str, pd.DataFrame]] = {}
    feature_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.Series]] = {}

    for d in prepared:
        key = f"{d['symbol']}|{d['timeframe']}"
        regime_results[key] = {}
        wf_preds[key] = {}
        df = d["df"]
        for arm in arms:
            mt = ARM_MODEL.get(arm)
            if mt is None:
                continue
            if (key, "feat") not in feature_cache:
                feats = build_regime_features(df, vp_window=vp_window, vp_bins=vp_bins,
                                              include_vp=include_vp)
                labels = label_regime(feats)
                feature_cache[(key, "feat")] = (feats, labels)
            feats, labels = feature_cache[(key, "feat")]
            if holdout_frac > 0:
                cut = int(len(df) * (1.0 - float(holdout_frac)))
                dev_df = df.iloc[:cut]
                feats_dev = feats.loc[dev_df.index]
                labels_dev = labels.loc[dev_df.index]
            else:
                dev_df, feats_dev, labels_dev = df, feats, labels
            try:
                wf = walk_forward_regime_predictions(
                    dev_df, mt, features=feats_dev, labels=labels_dev,
                    n_folds=n_folds, embargo_bars=embargo_bars,
                    min_train=min_train, min_test=min_test,
                    min_confidence=min_confidence, **model_kwargs,
                )
            except ValueError as exc:
                _log(f"{key} arm {arm}: regime walk-forward failed: {exc}", level="error")
                regime_results[key][arm] = {"error": str(exc)}
                continue
            preds = wf.predictions
            if holdout_frac > 0:
                # Final check: fit one model on the development part, predict holdout.
                hold_df = df.iloc[cut:]
                hold_feats = feats.loc[hold_df.index]
                det = _fit_final_detector(mt, feats_dev, labels_dev, min_confidence, model_kwargs)
                try:
                    if mt == "rule":
                        hold_pred = det.predict_series(hold_feats)
                    else:
                        hold_pred = _predict_holdout(mt, det, hold_feats)
                    hold_pred["fold"] = -1
                    preds = pd.concat([preds, hold_pred]).sort_index()
                except Exception as exc:  # keep dev predictions
                    _log(f"{key} arm {arm}: holdout prediction failed: {exc}", level="warning")
            wf_preds[key][arm] = preds
            reg_m = dict(wf.metrics)
            last_model = wf.models.get(max(wf.models)) if wf.models else None
            if mt == "lightgbm" and last_model is not None:
                reg_m["feature_importance"] = dict(getattr(last_model, "feature_importance_", {}))
                reg_m["calibrated"] = bool(getattr(last_model, "calibrated_", False))
                reg_m["model_features"] = list(getattr(last_model, "feature_names_", []))
            if mt == "hmm" and last_model is not None:
                reg_m["state_summary"] = list(getattr(last_model, "state_summary_", []))
                reg_m["state_map"] = {str(k): v for k, v in getattr(last_model, "state_map_", {}).items()}
                tm = getattr(last_model, "transition_matrix_", None)
                if tm is not None:
                    reg_m["transition_matrix"] = np.asarray(tm, dtype=float).round(4).tolist()
            regime_results[key][arm] = reg_m
            _log(f"{key} arm {arm}: regime accuracy={wf.metrics.get('accuracy', 0):.3f}")

    # Backtests: every arm x dataset at base cost, and cost sensitivity
    arm_runs: dict[str, list[BacktestResult]] = {arm: [] for arm in arms}
    arm_cost_runs: dict[str, dict[str, list[BacktestResult]]] = {
        arm: {_cost_label(c): [] for c in cost_sensitivity_pct} for arm in arms
    }
    for d in prepared:
        key = f"{d['symbol']}|{d['timeframe']}"
        df, symbol, tf = d["df"], d["symbol"], d["timeframe"]
        for arm in arms:
            mt = ARM_MODEL.get(arm)
            pred = None
            if mt is not None:
                pred = wf_preds.get(key, {}).get(arm)
            else:
                pred = None
            res = run_regime_backtest(
                df, pred, symbol=symbol, timeframe=tf, costs=base_costs, risk=risk,
                regime_enabled=(mt is not None), arm=arm,
                initial_capital=initial_capital, vp_window=vp_window, vp_bins=80,
                regime_permissions=risk_perms,
            )
            res.regime_metrics = regime_results.get(key, {}).get(arm) if mt else None  # type: ignore[attr-defined]
            arm_runs[arm].append(res)
            for cpct in cost_sensitivity_pct:
                c_costs = CostModel.from_pct(cpct, funding_rate_per_8h)
                c_res = res if abs(cpct - cost_pct) < 1e-12 else run_regime_backtest(
                    df, pred, symbol=symbol, timeframe=tf, costs=c_costs, risk=risk,
                    regime_enabled=(mt is not None), arm=arm,
                    initial_capital=initial_capital, vp_window=vp_window, vp_bins=80,
                    regime_permissions=risk_perms,
                )
                arm_cost_runs[arm][_cost_label(cpct)].append(c_res)
            _log(f"{key} arm {arm}: trades={res.total_trades} net={res.net_pnl:.2f} "
                 f"({res.total_pnl_pct:.2f}%) DD={res.max_drawdown_pct:.1f}%")

    # Pooled results
    arm_summary: dict[str, Any] = {}
    for arm in arms:
        runs = arm_runs[arm]
        agg = _aggregate_metrics(runs, initial_capital)
        agg["label"] = ARM_LABELS.get(arm, arm)
        agg["datasets"] = {
            f"{r.symbol}|{r.timeframe}": {
                "metrics": {k: v for k, v in r.to_dict(include_curves=False).items()
                            if k not in ("trades",)},
                "reject_reasons": r.reject_reasons,
            }
            for r in runs
        }
        agg["by_regime"] = _merge_by_regime(runs)
        agg["cost_sensitivity"] = {
            label: _aggregate_metrics(cruns, initial_capital)
            for label, cruns in arm_cost_runs[arm].items()
        }
        agg["trade_log"] = [t for r in runs for t in r.trades]
        agg["equity_curve"] = runs[0].equity_curve if len(runs) == 1 else [
            {"time": p["time"], "equity": p["equity"], "balance": p["balance"]}
            for r in runs for p in r.equity_curve
        ]
        agg["drawdown_curve"] = runs[0].drawdown_curve if len(runs) == 1 else [
            p for r in runs for p in r.drawdown_curve
        ]
        agg["monthly_returns_pct"] = runs[0].monthly_returns_pct if len(runs) == 1 else {}
        arm_summary[arm] = agg

    # Comparison against baseline (same data, same costs)
    baseline = arm_summary.get("baseline")
    comparison: dict[str, Any] = {}
    for arm in arms:
        a = arm_summary[arm]
        if baseline is not None:
            comparison[arm] = {
                "delta_expectancy": a["expectancy"] - baseline["expectancy"],
                "delta_net_pnl": a["net_pnl"] - baseline["net_pnl"],
                "delta_net_profit_pct": a["net_profit_pct"] - baseline["net_profit_pct"],
                "delta_trades": a["trades"] - baseline["trades"],
                "delta_max_drawdown_pct": a["max_drawdown_pct"] - baseline["max_drawdown_pct"],
            }
        else:
            comparison[arm] = {}

    # Zero-cost gate: a rule must win without fees before it deserves cost tests
    zero_label = _cost_label(cost_sensitivity_pct[0])
    zero_cost = {
        arm: arm_summary[arm]["cost_sensitivity"].get(zero_label, {}).get("net_pnl", 0.0)
        for arm in arms
    }

    holdout_start = None
    if holdout_frac > 0:
        holdout_start = prepared[0]["df"].index[int(len(prepared[0]["df"]) * (1 - holdout_frac))].isoformat()

    # Strip heavy per-trade lists from the saved summary? Keep all (JSON-safe).
    results = {
        "experiment_id": exp_id,
        "arms": arm_summary,
        "comparison": comparison,
        "zero_cost_net_pnl": zero_cost,
        "regime_quality": regime_results,
        "datasets": [{
            "symbol": d["symbol"], "timeframe": d["timeframe"], "rows": d["rows"],
            "start": d["start"], "end": d["end"], "dataset_version": d["dataset_version"],
            "data_hash": d["data_hash"],
        } for d in prepared],
        "config": {
            "arms": list(arms), "cost_pct": cost_pct,
            "cost_sensitivity_pct": list(cost_sensitivity_pct),
            "funding_rate_per_8h": funding_rate_per_8h,
            "n_folds": n_folds, "embargo_bars": embargo_bars,
            "min_train": min_train, "min_test": min_test,
            "min_confidence": min_confidence, "vp_window": vp_window,
            "vp_bins": vp_bins, "include_vp": include_vp,
            "holdout_frac": holdout_frac, "holdout_start": holdout_start,
            "initial_capital": initial_capital, "risk": risk.to_dict(),
            "model_kwargs": model_kwargs,
        },
        "logs": logs,
    }

    if save:
        from storage import save_experiment
        symbols = sorted({d["symbol"] for d in prepared})
        tfs = sorted({d["timeframe"] for d in prepared})
        first = prepared[0]
        last = prepared[-1]
        record = {
            "experiment_id": exp_id,
            "dataset_version": combined_hash[:16],
            "symbols": ",".join(symbols), "timeframes": ",".join(tfs),
            "date_start": min(d["start"] for d in prepared),
            "date_end": max(d["end"] for d in prepared),
            "holdout_start": holdout_start,
            "features_json": json.dumps(REGIME_FEATURES),
            "label_method": "trailing heuristic regime label (ADX, linear-regression R2, ATR rank)",
            "model_type": ",".join(arms),
            "hyperparams_json": json.dumps({"min_confidence": min_confidence, **model_kwargs}),
            "train_period": f"walk-forward expanding, {n_folds} folds",
            "validation_period": "embargo gap of bars between train and test",
            "oos_period": f"{first['start']} .. {last['end']} (out-of-fold bars only)",
            "costs_json": json.dumps({
                "round_trip_pct": list(cost_sensitivity_pct),
                "funding_rate_per_8h": funding_rate_per_8h,
                "funding_flat": True,
            }),
            "status": "completed",
            "results_json": json.dumps(_json_safe(results)),
            "model_version": MODEL_VERSION,
            "logs_json": json.dumps(logs),
            "created_by": created_by,
        }
        try:
            save_experiment(record)
        except Exception as exc:
            _log(f"Could not save experiment record: {exc}", level="warning")
    results["_datasets"] = prepared
    return results


def _fit_final_detector(
    model_type: str, features: pd.DataFrame, labels: pd.Series,
    min_confidence: float, model_kwargs: dict[str, Any],
) -> Any:
    from regime_engine import _make_detector
    det = _make_detector(model_type, min_confidence, **model_kwargs)
    if model_type != "rule":
        valid = labels.notna()
        det.fit(features.loc[valid], labels.loc[valid].astype(str))
    return det


def _predict_holdout(model_type: str, det: Any, features: pd.DataFrame) -> pd.DataFrame:
    from regime_engine import _model_frame
    return _model_frame(model_type, det, features)


def _merge_by_regime(results: list[BacktestResult]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for reg in REGIMES + ["N/A", "UNCERTAIN"]:
        trades = [t for r in results for t in r.trades if t["regime"] == reg]
        if trades:
            out[reg] = _stats_for_trades(trades)
    return out


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def summarize_weaknesses(result: dict[str, Any]) -> list[str]:
    """Find the main weaknesses in an experiment result (plain statements)."""
    weaknesses: list[str] = []
    arms = result.get("arms", {})
    if not arms:
        return ["No arm results."]
    for arm, a in arms.items():
        n = int(a.get("trades", 0) or 0)
        if n == 0:
            weaknesses.append(f"{arm}: no trades. The filter or risk rules are too tight.")
        elif n < 100:
            weaknesses.append(f"{arm}: only {n} trades. This is below the 100-trade bar.")
        lo, hi = a.get("expectancy_ci_low"), a.get("expectancy_ci_high")
        if lo is not None and hi is not None and lo <= 0 <= hi:
            weaknesses.append(
                f"{arm}: the 95% confidence range of expectancy includes zero "
                f"(no measurable edge)."
            )
        if a.get("expectancy_ci_high") is not None and a["expectancy_ci_high"] <= 0:
            weaknesses.append(f"{arm}: expectancy is negative after costs.")
        zero = a.get("cost_sensitivity", {}).get("0.00%", {})
        if zero and zero.get("trades", 0) and zero.get("net_pnl", 0.0) <= 0:
            weaknesses.append(f"{arm}: loses money even at zero cost. Drop this rule variant.")
    base = arms.get("baseline", {})
    for arm, a in arms.items():
        if arm == "baseline":
            continue
        if base and a.get("net_pnl", 0.0) < base.get("net_pnl", 0.0):
            weaknesses.append(
                f"{arm}: net PnL is below the baseline without the regime filter."
            )
    # Regime quality
    for key, per_arm in (result.get("regime_quality") or {}).items():
        for arm, m in per_arm.items():
            if not isinstance(m, dict) or m.get("error"):
                weaknesses.append(f"{key} {arm}: regime model failed ({m.get('error', 'error')}).")
                continue
            acc = m.get("accuracy")
            if acc is not None and acc < 0.45:
                weaknesses.append(f"{key} {arm}: regime accuracy {acc:.2f} is low.")
            if m.get("uncertain_rate", 0) > 0.6:
                weaknesses.append(
                    f"{key} {arm}: {m['uncertain_rate']:.0%} of bars are UNCERTAIN "
                    f"(low confidence)."
                )
    return weaknesses


def recommend_next_experiment(result: dict[str, Any], weaknesses: list[str]) -> list[str]:
    """Concrete next steps based on the result. No profit promises."""
    recs: list[str] = []
    arms = result.get("arms", {})
    base = arms.get("baseline", {})
    zero = result.get("zero_cost_net_pnl", {})
    if base and int(base.get("trades", 0) or 0) == 0:
        recs.append(
            "The base VP strategy made no trades on this sample. Check signal count and "
            "cost/reward thresholds before testing regime models."
        )
        return recs
    if base and float(zero.get("baseline", 0.0) or 0.0) <= 0:
        recs.append(
            "Baseline loses at zero cost. Test new entry rules (for example trend pullback, "
            "breakout or level-only) at zero cost before adding regime filters."
        )
    best_arm, best_pnl = None, -float("inf")
    for arm, a in arms.items():
        p = float(a.get("net_pnl", 0.0) or 0.0)
        if p > best_pnl:
            best_arm, best_pnl = arm, p
    if best_arm and best_arm != "baseline":
        recs.append(
            f"Best net PnL arm is {best_arm}. Re-test it on a longer sample and on the "
            f"untouched holdout before any claim."
        )
    else:
        recs.append(
            "No regime-filter arm beat the baseline on net PnL. Keep the regime layer off "
            "until a new hypothesis beats the baseline."
        )
    if any("confidence range" in w and "zero" in w for w in weaknesses):
        recs.append("Collect more out-of-sample trades (more data or more symbols) to shrink the confidence range.")
    if any("even at zero cost" in w for w in weaknesses):
        recs.append("Drop rule variants that lose at zero cost. Do not tune them with costs.")
    recs.append("Keep the last year of data as a final holdout and run it only once.")
    recs.append("Test 15m, 1h and 4h separately; do not assume multi-timeframe confirmation helps.")
    return recs
