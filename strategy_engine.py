"""Strategy rules, regime permissions, risk limits and sizing (VPOFA v4.4).

Strategy logic and ML logic are separate:
  - The strategy module defines the entry signal, entry, stop-loss,
    take-profit, time exit and risk-based position size.
  - The regime model gives context and permission only. It never changes the
    stop, target or entry price.
  - The decision engine combines signal + regime + risk + costs and returns
    LONG, SHORT or NO_TRADE with a reason for every check.

Position size comes from validated risk rules only. A higher model
confidence never increases size.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

from engine_contracts import (
    POLICY_VERSION, RISK_CONFIG_VERSION, RULES_VERSION, iso_utc,
)
from ml_pipeline import generate_vp_signals

# Default regime permissions (a research hypothesis, not a proven rule).
DEFAULT_REGIME_PERMISSIONS: dict[str, list[str]] = {
    "TRENDING_UP": ["LONG"],
    "TRENDING_DOWN": ["SHORT"],
    "RANGING": ["LONG", "SHORT"],
    "HIGH_VOLATILITY": [],
    "UNCERTAIN": [],
}


# ─────────────────────────────────────────────────────────────────────────────
# COSTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CostModel:
    commission_per_side: float = 0.001      # 0.10% per side
    slippage_bps: float = 5.0               # per side
    funding_rate_per_8h: float = 0.0001     # flat funding, not real history
    funding_flat: bool = True

    @property
    def slippage_per_side(self) -> float:
        return float(self.slippage_bps) / 10000.0

    @property
    def round_trip(self) -> float:
        """Round-trip cost as a fraction of price (fees + slippage both legs)."""
        return 2.0 * float(self.commission_per_side) + 2.0 * self.slippage_per_side

    @property
    def round_trip_pct(self) -> float:
        return self.round_trip * 100.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["round_trip_pct"] = self.round_trip_pct
        return d

    @classmethod
    def from_pct(cls, round_trip_pct: float, funding_rate_per_8h: float = 0.0001) -> "CostModel":
        """Build a cost model whose round trip cost equals ``round_trip_pct`` %.

        Fees and slippage are split like the default model: 2/3 fees, 1/3
        slippage (0.10% per side fee + 5 bps per side).
        """
        rt = float(round_trip_pct) / 100.0
        comm = rt / 3.0          # two sides = 2/3 of round trip
        slip = rt / 6.0 * 10000.0  # two sides = 1/3 of round trip
        return cls(commission_per_side=comm, slippage_bps=slip,
                   funding_rate_per_8h=funding_rate_per_8h)


# ─────────────────────────────────────────────────────────────────────────────
# RISK CONFIG AND STATE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StrategyRiskConfig:
    risk_per_trade_pct: float = 1.0          # % of equity risked to the stop
    max_account_positions: int = 1           # ONE account-wide cap, all streams
    max_account_risk_pct: float = 2.0        # total open risk (to stop) / capital
    max_daily_loss_pct: float = 3.0          # stop opening new trades for the day
    max_drawdown_pct: float = 20.0           # stop trading after this drawdown
    max_exposure_pct: float = 100.0          # total notional / equity
    max_symbol_exposure_pct: float = 100.0
    correlation_limit: float = 0.8           # |corr| above this counts as same risk
    min_reward_cost_ratio: float = 3.0       # reward must cover costs by this factor
    max_holding_bars: int = 10               # time-based exit
    stop_loss_mode: str = "structure"        # "structure" | "atr"
    atr_stop_mult: float = 1.5
    min_rr: float = 1.5
    max_rr: float = 8.0
    regime_permissions: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_REGIME_PERMISSIONS.items()}
    )
    kill_switch: bool = False

    @property
    def max_open_positions(self) -> int:
        """Compatibility alias. There is only one position cap: the account cap."""
        return int(self.max_account_positions)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_open_positions"] = int(self.max_account_positions)
        return d


@dataclass
class RiskState:
    """Running account state used by the decision engine and backtester."""
    balance: float = 10000.0                  # cash + realized PnL
    equity: float = 10000.0                   # balance + unrealized PnL
    peak_equity: float = 10000.0
    day_start_equity: float = 10000.0
    day: Optional[str] = None
    open_positions: int = 0
    exposure_notional: float = 0.0
    open_risk_amount: float = 0.0             # sum of open risk to stop (account)
    open_symbols: dict[str, float] = field(default_factory=dict)   # symbol -> notional
    halted: bool = False
    halt_reason: str = ""
    kill_switch: bool = False

    @property
    def drawdown_pct(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - self.equity) / self.peak_equity * 100.0)

    @property
    def daily_pnl_pct(self) -> float:
        if self.day_start_equity <= 0:
            return 0.0
        return (self.equity - self.day_start_equity) / self.day_start_equity * 100.0

    def roll_day(self, day: str) -> None:
        if self.day != day:
            self.day = day
            self.day_start_equity = self.equity


def check_risk_limits(
    state: RiskState, risk: StrategyRiskConfig, symbol: str = "",
) -> tuple[bool, list[str]]:
    """Return (ok, reasons). All limits are checked before a new entry."""
    reasons: list[str] = []
    if risk.kill_switch or state.kill_switch:
        reasons.append("Kill switch is on")
    if state.halted:
        reasons.append(f"Trading halted: {state.halt_reason or 'risk limit'}")
    if state.drawdown_pct >= float(risk.max_drawdown_pct):
        reasons.append(
            f"Drawdown {state.drawdown_pct:.2f}% reached the {risk.max_drawdown_pct:.2f}% limit"
        )
    if state.daily_pnl_pct <= -float(risk.max_daily_loss_pct):
        reasons.append(
            f"Daily loss {state.daily_pnl_pct:.2f}% reached the "
            f"-{risk.max_daily_loss_pct:.2f}% limit"
        )
    if state.open_positions >= int(risk.max_account_positions):
        reasons.append(
            f"Max open positions reached ({state.open_positions}/{risk.max_account_positions})"
        )
    if state.equity > 0 and state.exposure_notional / state.equity * 100.0 >= float(risk.max_exposure_pct):
        reasons.append(
            f"Exposure {state.exposure_notional / state.equity * 100.0:.1f}% reached the "
            f"{risk.max_exposure_pct:.1f}% limit"
        )
    if symbol and state.equity > 0:
        sym_exp = state.open_symbols.get(symbol, 0.0)
        if sym_exp / state.equity * 100.0 >= float(risk.max_symbol_exposure_pct):
            reasons.append(f"Symbol exposure limit reached for {symbol}")
    return len(reasons) == 0, reasons


def correlation_exposure(
    open_symbols: dict[str, float], returns: dict[str, "pd.Series"], limit: float = 0.8
) -> dict[str, Any]:
    """Summary of correlated exposure between open symbols."""
    symbols = list(open_symbols)
    pairs: list[dict[str, Any]] = []
    for i, a in enumerate(symbols):
        for b in symbols[i + 1:]:
            sa, sb = returns.get(a), returns.get(b)
            if sa is None or sb is None:
                continue
            aligned = sa.align(sb, join="inner")[0]
            ra = sa.reindex(aligned.index).pct_change()
            rb = sb.reindex(aligned.index).pct_change()
            corr = ra.corr(rb)
            if np.isfinite(corr):
                pairs.append({"a": a, "b": b, "corr": float(corr),
                              "over_limit": bool(abs(corr) >= limit)})
    return {
        "notional": float(sum(open_symbols.values())),
        "pairs": pairs,
        "correlated_exposure": bool(any(p["over_limit"] for p in pairs)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY SIGNAL (explicit VPOFA VP-level rule)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StrategySignal:
    direction: str                 # LONG | SHORT
    entry: float
    stop: float
    tp: float
    rr: float
    level_name: str
    level_price: float
    reason: str
    time_exit_bars: int = 10


def strategy_signals(
    price: float, vp: dict, atr: float, rules: Optional[StrategyRiskConfig] = None,
) -> list[StrategySignal]:
    """Run the VPOFA VP-level entry rule and return explicit signals.

    LONG : price is within 1 ATR of VAL, POC (price above POC) or HVN from above.
    SHORT: price is within 1 ATR of VAH, POC (price below POC) or HVN from below.
    Stop : beyond the level by 1 ATR (or 1.5 ATR from price), widened if needed.
    Target: nearest of POC / opposite value-area edge / 2.5 ATR.
    Filter: R:R in [1.5, 8.0], risk >= 0.5 ATR, reward >= 1.0 ATR.
    """
    rules = rules or StrategyRiskConfig()
    raw = generate_vp_signals(price, vp, atr)
    out: list[StrategySignal] = []
    for s in raw:
        rr = float(s.get("rr", 0.0) or 0.0)
        if rr < float(rules.min_rr) or rr > float(rules.max_rr):
            continue
        out.append(StrategySignal(
            direction=str(s["dir"]).upper(),
            entry=float(s["entry"]),
            stop=float(s["stop"]),
            tp=float(s["tp1"]),
            rr=rr,
            level_name=str(s.get("level_name", "")),
            level_price=float(s.get("zone_price", 0.0) or 0.0),
            reason=(
                f"{s['dir']} at {s.get('level_name', 'level')} "
                f"{float(s.get('zone_price', 0.0) or 0.0):.6g}: "
                f"stop {float(s['stop']):.6g}, target {float(s['tp1']):.6g}, R:R {rr:.2f}"
            ),
            time_exit_bars=int(rules.max_holding_bars),
        ))
    return out


def atr_stop_signal(
    direction: str, price: float, atr: float, rules: StrategyRiskConfig,
) -> Optional[StrategySignal]:
    """Alternative rule: stop at 1.5 ATR, target at 2.5 ATR, R:R = 1.67."""
    if not np.isfinite(atr) or atr <= 0 or price <= 0:
        return None
    sl = float(rules.atr_stop_mult) * atr
    tp = 2.5 * atr
    if direction == "LONG":
        stop, target = price - sl, price + tp
    else:
        stop, target = price + sl, price - tp
    return StrategySignal(
        direction=direction, entry=float(price), stop=float(stop), tp=float(target),
        rr=round(tp / sl, 2), level_name="ATR", level_price=float(price),
        reason=f"{direction} ATR rule: stop {sl / atr:.1f} ATR, target {tp / atr:.1f} ATR",
        time_exit_bars=int(rules.max_holding_bars),
    )


# ─────────────────────────────────────────────────────────────────────────────
# POSITION SIZING AND FINAL DECISION
# ─────────────────────────────────────────────────────────────────────────────

def position_size(
    equity: float, entry: float, stop: float, risk_pct: float,
    max_exposure_pct: float = 100.0,
) -> dict[str, float]:
    """Fixed-fractional risk sizing. Does not take model confidence."""
    equity = float(equity)
    risk_per_unit = abs(float(entry) - float(stop))
    if equity <= 0 or entry <= 0 or risk_per_unit <= 0:
        return {"qty": 0.0, "notional": 0.0, "risk_amount": 0.0, "risk_pct": 0.0}
    risk_amount = equity * float(risk_pct) / 100.0
    qty = risk_amount / risk_per_unit
    notional = qty * float(entry)
    max_notional = equity * float(max_exposure_pct) / 100.0
    if notional > max_notional and notional > 0:
        scale = max_notional / notional
        qty *= scale
        notional *= scale
        risk_amount *= scale
    return {
        "qty": float(qty),
        "notional": float(notional),
        "risk_amount": float(risk_amount),
        "risk_pct": float(risk_amount / equity * 100.0) if equity > 0 else 0.0,
    }


@dataclass
class TradeDecision:
    action: str = "NO_TRADE"
    entry: float = 0.0
    stop: float = 0.0
    take_profit: float = 0.0
    qty: float = 0.0
    notional: float = 0.0
    risk_amount: float = 0.0
    size_fraction: float = 0.0
    regime: str = "UNCERTAIN"
    regime_confidence: float = 0.0
    time_exit_bars: int = 10
    reasons: list[str] = field(default_factory=list)
    # v4.5 contract fields (DATA_API_CONTRACTS.md)
    decision_id: str = ""
    bar_open_ts: Optional[str] = None
    stream: str = ""
    symbol: str = ""
    regime_id: str = ""
    policy_version: str = POLICY_VERSION
    rules_version: str = RULES_VERSION
    risk_config_version: str = RISK_CONFIG_VERSION
    cost_model: dict[str, Any] = field(default_factory=dict)
    account: dict[str, Any] = field(default_factory=dict)

    @property
    def approved(self) -> bool:
        return self.action in ("LONG", "SHORT")

    def to_contract_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["approved"] = self.approved
        return d

    def to_order_body(self, price: Optional[float] = None,
                      reference_price: Optional[float] = None,
                      source: str = "") -> dict[str, Any]:
        """Execution Service order body. Only for an approved decision."""
        if not self.approved:
            raise ValueError("A NO_TRADE decision has no order body.")
        px = float(self.entry if price is None else price)
        ref = float(px if reference_price is None else reference_price)
        side = "BUY" if self.action == "LONG" else "SELL"
        return {
            "symbol": self.symbol, "side": side, "price": px, "reference_price": ref,
            "stop": float(self.stop), "take_profit": float(self.take_profit),
            "qty": float(self.qty), "client_order_id": self.decision_id,
            "stream": self.stream, "source": source or f"trading_runner:{self.stream}",
        }


def decide_trade(
    signal: Optional[StrategySignal],
    regime: Optional[Any],
    state: RiskState,
    risk: StrategyRiskConfig,
    costs: CostModel,
    *,
    symbol: str = "",
    regime_permissions: Optional[dict[str, list[str]]] = None,
    regime_enabled: bool = True,
    decision_id: str = "",
    bar_open_ts: Optional[str] = None,
    stream: str = "",
    regime_id: str = "",
    policy_version: str = POLICY_VERSION,
    rules_version: str = RULES_VERSION,
    risk_config_version: str = RISK_CONFIG_VERSION,
    account: Optional[dict[str, Any]] = None,
) -> TradeDecision:
    """Combine one strategy signal with regime, costs and risk limits.

    ``regime`` is a RegimeResult (or dict with ``regime``/``confidence``).
    When ``regime_enabled`` is False (arm A), the regime check is skipped.
    """
    reasons: list[str] = []
    reg_name = "N/A"
    reg_conf = 0.0
    if regime is not None:
        if isinstance(regime, dict):
            reg_name = str(regime.get("regime", "UNCERTAIN"))
            reg_conf = float(regime.get("confidence", 0.0) or 0.0)
            if not regime_id:
                regime_id = str(regime.get("regime_id") or "")
        else:
            reg_name = str(getattr(regime, "regime", "UNCERTAIN"))
            reg_conf = float(getattr(regime, "confidence", 0.0) or 0.0)
            if not regime_id:
                regime_id = str(getattr(regime, "regime_id", "") or "")
    meta = dict(
        decision_id=str(decision_id or ""),
        bar_open_ts=bar_open_ts if bar_open_ts is None else iso_utc(bar_open_ts),
        stream=str(stream or ""), symbol=str(symbol or ""), regime_id=str(regime_id or ""),
        policy_version=str(policy_version), rules_version=str(rules_version),
        risk_config_version=str(risk_config_version), cost_model=costs.to_dict(),
        account=dict(account or {}),
    )

    def _no(reason: str) -> TradeDecision:
        return TradeDecision(action="NO_TRADE", regime=reg_name,
                             regime_confidence=reg_conf, reasons=reasons + [reason], **meta)

    if signal is None:
        return _no("No strategy signal")
    if signal.direction not in ("LONG", "SHORT"):
        return _no("Signal direction is invalid")
    entry, stop, tp = float(signal.entry), float(signal.stop), float(signal.tp)
    if signal.direction == "LONG" and not (stop < entry < tp):
        return _no("LONG levels are invalid (need stop < entry < target)")
    if signal.direction == "SHORT" and not (tp < entry < stop):
        return _no("SHORT levels are invalid (need target < entry < stop)")
    reasons.append(signal.reason)

    # Cost check: reward must clear the round-trip cost by a safety factor.
    reward_pct = abs(tp - entry) / entry * 100.0
    cost_pct = costs.round_trip_pct
    ratio = reward_pct / cost_pct if cost_pct > 0 else float("inf")
    reasons.append(f"Target {reward_pct:.2f}% vs round-trip cost {cost_pct:.2f}% (x{ratio:.1f})")
    if ratio < float(risk.min_reward_cost_ratio):
        return _no(
            f"Reward/cost ratio {ratio:.1f} is below the {risk.min_reward_cost_ratio:.1f} minimum"
        )

    # Regime permission
    perms = regime_permissions if regime_permissions is not None else risk.regime_permissions
    if regime_enabled:
        if regime is None:
            return _no("No regime context available")
        allowed = [str(x).upper() for x in perms.get(reg_name, [])]
        if reg_name == "UNCERTAIN" or reg_conf == 0.0 and regime is None:
            return _no("Regime is UNCERTAIN: no trade")
        if signal.direction not in allowed:
            return _no(
                f"Regime {reg_name} does not allow {signal.direction} "
                f"(allowed: {', '.join(allowed) if allowed else 'none'})"
            )
        reasons.append(
            f"Regime {reg_name} allows {signal.direction} (confidence {reg_conf:.2f})"
        )
    else:
        reasons.append("Regime filter is off (baseline arm)")

    # Risk limits
    ok, risk_reasons = check_risk_limits(state, risk, symbol=symbol)
    if not ok:
        reasons.extend(risk_reasons)
        return TradeDecision(action="NO_TRADE", regime=reg_name,
                             regime_confidence=reg_conf, reasons=reasons, **meta)

    # Position size from fixed-fractional risk only.
    sizing = position_size(state.equity, entry, stop, risk.risk_per_trade_pct,
                           max_exposure_pct=risk.max_exposure_pct)
    if sizing["qty"] <= 0 or sizing["notional"] <= 0:
        return _no("Position size is zero (risk limit or invalid levels)")
    # Account-level dollar risk cap across all streams.
    existing_risk = float(getattr(state, "open_risk_amount", 0.0) or 0.0)
    account_cap = state.equity * float(risk.max_account_risk_pct) / 100.0
    if state.equity > 0 and existing_risk + sizing["risk_amount"] > account_cap + 1e-9:
        return _no(
            f"Account risk {existing_risk + sizing['risk_amount']:.2f} would exceed the "
            f"{risk.max_account_risk_pct:.2f}% account limit ({account_cap:.2f})"
        )
    reasons.append(
        f"Size: risk {sizing['risk_pct']:.2f}% of equity, notional {sizing['notional']:.2f}"
    )
    size_fraction = sizing["notional"] / state.equity if state.equity > 0 else 0.0
    reasons.append("Entry, stop and target are set by the strategy rule (regime only permits)")
    return TradeDecision(
        action=signal.direction, entry=entry, stop=stop, take_profit=tp,
        qty=sizing["qty"], notional=sizing["notional"],
        risk_amount=sizing["risk_amount"], size_fraction=float(size_fraction),
        regime=reg_name, regime_confidence=reg_conf,
        time_exit_bars=int(signal.time_exit_bars), reasons=reasons, **meta,
    )
