"""VPOFA decision layer (v4.3) — LONG, SHORT and NO-TRADE decisions.

Takes the existing VP-level signal rule and optional LightGBM score, then
returns explicit decisions:

    action = "LONG" | "SHORT" | "NO_TRADE"

A decision is approved only when every enabled check passes. Rejected
candidates stay in the list as NO_TRADE with human-readable reasons, so
the dashboard can explain why nothing was traded.

Sizing: approved size is the minimum of the ML size, signal size,
correlation reduction, and portfolio-risk scaling, clipped to [0, 1].

Automatic execution: ``send_decision_to_execution`` posts an approved
decision to the existing execution service (paper or testnet only, never
live). It is off unless ``VPOFA_AUTO_EXECUTE=YES`` and both
``VPOFA_EXEC_URL`` and ``VPOFA_EXEC_TOKEN`` are set.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_pipeline import (
    ML_CFG, MLConfig, apply_ml_filter, ml_score_to_size_mult, round_trip_cost_pct,
)

log = logging.getLogger("vpofa.decision")


# ─────────────────────────────────────────────────────────────────────────────
# SHARED DECISION FUNCTION (v4.3.1) — one rule for live labels and backtest
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Decision:
    action: str = "NO_TRADE"              # LONG | SHORT | NO_TRADE
    stop: float = 0.0
    tp: float = 0.0
    size_factor: float = 0.0              # final size in [0, 1]; 0 when rejected
    reasons: list[str] = field(default_factory=list)
    level: str = ""
    rr: float = 0.0


def decide_bar(
    signal: Optional[dict[str, Any]],
    ml_score: float,
    atr_pct: float,
    cfg: MLConfig = ML_CFG,
    model_valid: bool = True,
    base_size: Optional[float] = None,
) -> Decision:
    """The single trading decision for one bar and one candidate signal.

    Both ``build_decisions`` (live) and ``run_backtest`` call this function
    with the same inputs: VP signal, ML score, and ATR%. Returns action,
    stop, take-profit and the size factor.

    ``model_valid=False`` keeps the old live rule when no trained model
    exists: the ML score is 0.5 and does not filter, and the size comes from
    the signal's gate size.
    """
    if not signal:
        return Decision(reasons=["No VP-level signal at current price"])
    direction = str(signal.get("dir", "")).upper()
    if direction not in ("LONG", "SHORT"):
        return Decision(reasons=["Signal direction is not LONG or SHORT"])

    stop = float(signal.get("stop", 0.0) or 0.0)
    tp = float(signal.get("tp1", signal.get("tp", 0.0)) or 0.0)
    rr = float(signal.get("rr", 0.0) or 0.0)
    level = str(signal.get("level", ""))
    gate_size = float(signal.get("size_mult", 1.0) or 0.0)
    reasons: list[str] = []
    approved = True

    if model_valid:
        score = float(ml_score) if ml_score is not None else float("nan")
        if not np.isfinite(score) or score < float(cfg.min_ml_score):
            approved = False
            reasons.append(
                f"ML score {score:.2f} is below the {cfg.min_ml_score:.2f} minimum"
            )
            base = 0.0
        else:
            base = min(float(ml_score_to_size_mult(score, cfg)), gate_size)
    else:
        base = gate_size
    if base_size is not None:
        base = float(base_size)

    if not approved:
        return Decision(action="NO_TRADE", stop=0.0, tp=0.0, size_factor=0.0,
                        reasons=reasons, level=level, rr=rr)
    size = round(float(np.clip(base, 0.0, 1.0)), 3)
    if size <= 0.0:
        return Decision(action="NO_TRADE", stop=0.0, tp=0.0, size_factor=0.0,
                        reasons=["Position size is zero"], level=level, rr=rr)
    note = "ML score check passed" if model_valid else "VP signal accepted (no model)"
    return Decision(action=direction, stop=stop, tp=tp, size_factor=size,
                    reasons=[note], level=level, rr=rr)


# ─────────────────────────────────────────────────────────────────────────────
def _finite(v: Any) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def build_decisions(
    signals: list[dict],
    df: pd.DataFrame,
    vp: dict,
    trained_model: Any,
    cfg: MLConfig = ML_CFG,
    symbol: str = "",
    timeframe: str = "",
    lob_feed: Any = None,
    multi_tf_data: Any = None,
    price_data: Optional[dict[str, pd.Series]] = None,
) -> list[dict]:
    """Return decision dicts: one per candidate signal plus NO_TRADE rows.

    A candidate is approved when its ML score is at least
    ``cfg.min_ml_score`` (or when no valid model exists).
    """
    signal_time = pd.Timestamp(df.index[-1]).isoformat() if df is not None and len(df) else ""

    price = float(pd.to_numeric(df["close"], errors="coerce").iloc[-1]) if df is not None and len(df) else 0.0
    atr = 0.0
    if df is not None and len(df):
        col = "atr_smoothed" if (cfg.use_smoothed_atr and "atr_smoothed" in df.columns) else "atr"
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce").iloc[-1]
            atr = float(v) if _finite(v) else 0.0

    enriched, pr = apply_ml_filter(
        list(signals or []), df, vp, trained_model, cfg,
        lob_feed=lob_feed, multi_tf_data=multi_tf_data, price_data=price_data,
    )
    risk_breached = bool(getattr(pr, "max_risk_breached", False)) if pr is not None else False
    total_risk_pct = float(getattr(pr, "total_risk_pct", 0.0)) if pr is not None else 0.0
    model_valid = trained_model is not None and bool(getattr(trained_model, "is_valid", False))
    atr_pct = (atr / price * 100.0) if (atr > 0 and price > 0) else 0.0

    def _base(**kw: Any) -> dict:
        d = {
            "symbol": symbol,
            "timeframe": timeframe,
            "signal_time": signal_time,
            "action": "NO_TRADE",
            "candidate_direction": None,
            "approved": False,
            "entry": None, "stop": None, "tp1": None, "rr": None,
            "level": "", "tier": "", "ml_score": None, "size_mult": 0.0,
            "reasons": [],
            "portfolio_risk_breached": risk_breached,
            "total_risk_pct": total_risk_pct,
        }
        d.update(kw)
        return d

    if not enriched:
        reasons = ["No VP-level signal at current price"]
        return [_base(reasons=reasons)]

    decisions: list[dict] = []
    for sig in enriched:
        direction = str(sig.get("dir", "")).upper()
        if direction not in ("LONG", "SHORT"):
            continue
        ml_score = round(float(sig.get("ml_score", 0.5)), 4)
        base_size = float(sig.get("ml_size_mult", sig.get("size_mult", 1.0)))
        dec = decide_bar(
            sig, ml_score, atr_pct, cfg,
            model_valid=model_valid, base_size=base_size,
        )
        approved = dec.action in ("LONG", "SHORT")
        decisions.append(_base(
            action=dec.action,
            candidate_direction=direction,
            approved=approved,
            entry=float(sig.get("entry", price)),
            stop=float(dec.stop if dec.stop else sig.get("stop", 0.0)),
            tp1=float(dec.tp if dec.tp else sig.get("tp1", 0.0)),
            rr=float(sig.get("rr", 0.0)),
            level=str(sig.get("level", "")),
            tier=str(sig.get("tier", "B")),
            ml_score=ml_score,
            size_mult=dec.size_factor,
            reasons=list(dec.reasons),
        ))

    if not decisions:
        return [_base(reasons=["No VP-level signal at current price"])]

    # Resolve opposite-direction conflicts: only the higher-ranked side wins.
    approved_long = [d for d in decisions if d["approved"] and d["action"] == "LONG"]
    approved_short = [d for d in decisions if d["approved"] and d["action"] == "SHORT"]
    if approved_long and approved_short:
        def _rank(d: dict) -> tuple[float, float]:
            edge = 0.0
            return (edge, float(d.get("ml_score") or 0.0))

        best_side = "LONG" if max(map(_rank, approved_long)) >= max(map(_rank, approved_short)) else "SHORT"
        for d in decisions:
            if d["approved"] and d["action"] != best_side:
                d["approved"] = False
                d["action"] = "NO_TRADE"
                d["size_mult"] = 0.0
                d["reasons"].append(
                    "Conflicting LONG and SHORT signals; the higher-ranked side wins"
                )

    decisions.sort(
        key=lambda d: (
            bool(d["approved"]),
            float(d.get("ml_score") or 0.0),
            0.0,
        ),
        reverse=True,
    )
    return decisions


def decision_key(d: dict) -> str:
    """Stable key for deduplicating automatic execution of one decision."""
    return "|".join([
        str(d.get("symbol", "")),
        str(d.get("timeframe", "")),
        str(d.get("signal_time", "")),
        str(d.get("action", "")),
        str(d.get("level", "")),
    ])


def decision_metrics(decisions: list[dict]) -> dict[str, Any]:
    """Count decisions, actions and reject reasons (M7 real metrics)."""
    out: dict[str, Any] = {
        "total": len(decisions or []),
        "approved": 0,
        "long": 0,
        "short": 0,
        "no_trade": 0,
        "reject_reasons": {},
    }
    for d in decisions or []:
        action = str(d.get("action", "NO_TRADE")).upper()
        if d.get("approved") and action in ("LONG", "SHORT"):
            out["approved"] += 1
            out["long" if action == "LONG" else "short"] += 1
        else:
            out["no_trade"] += 1
            for r in (d.get("reasons") or []):
                text = str(r)
                if text in ("ML score check passed",
                            "VP signal accepted (no model)"):
                    continue
                out["reject_reasons"][text] = out["reject_reasons"].get(text, 0) + 1
    return out


# ─────────────────────────────────────────────────────────────────────────────
# AUTOMATIC EXECUTION (paper / testnet only)
# ─────────────────────────────────────────────────────────────────────────────

def execution_target() -> tuple[str, str]:
    url = (os.environ.get("VPOFA_EXEC_URL") or "").strip().rstrip("/")
    token = (os.environ.get("VPOFA_EXEC_TOKEN") or "").strip()
    return url, token


def auto_execute_enabled() -> bool:
    """Automatic execution needs an explicit opt-in plus a service target."""
    if (os.environ.get("VPOFA_AUTO_EXECUTE") or "").strip().upper() != "YES":
        return False
    url, token = execution_target()
    return bool(url and token)


def send_decision_to_execution(
    decision: dict,
    url: Optional[str] = None,
    token: Optional[str] = None,
    reference_price: Optional[float] = None,
    client_order_id: Optional[str] = None,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Post an approved decision to the execution service.

    The service is paper/testnet only and enforces its own hard risk
    limits. ``risk_fraction`` carries the decision size (0..1] so the
    service scales its configured max risk per trade. ``client_order_id``
    (default: ``decision_key(decision)``) is a persistent idempotency key:
    the service stores it in SQLite and never opens a second order for the
    same key, even after a restart or from another session.
    """
    if not decision or not decision.get("approved"):
        return False, "Decision is not approved; nothing sent."
    action = str(decision.get("action", "")).upper()
    if action not in ("LONG", "SHORT"):
        return False, "NO_TRADE decisions are never sent."
    size = float(decision.get("size_mult") or 0.0)
    if size <= 0:
        return False, "Decision size is zero."
    url = url or execution_target()[0]
    token = token or execution_target()[1]
    if not url or not token:
        return False, "VPOFA_EXEC_URL and VPOFA_EXEC_TOKEN are not set."

    entry = float(decision["entry"])
    stop = float(decision["stop"])
    tp = float(decision["tp1"])
    ref = float(reference_price) if reference_price is not None else entry
    source = (
        f"vpofa:{decision.get('level', '')} [{decision.get('timeframe', '')}] "
        f"ml={float(decision.get('ml_score') or 0.0):.3f}"
    )
    order_key = (client_order_id or decision_key(decision)).strip()[:200]
    payload = {
        "symbol": decision.get("symbol", ""),
        "side": "BUY" if action == "LONG" else "SELL",
        "price": entry,
        "stop": stop,
        "take_profit": tp,
        "reference_price": ref,
        "risk_fraction": round(size, 4),
        "client_order_id": order_key,
        "source": source[:200],
    }
    try:
        req = urllib.request.Request(
            url + "/orders", data=json.dumps(payload).encode("utf-8"), method="POST",
        )
        req.add_header("Content-Type", "application/json")
        req.add_header("X-Auth-Token", token)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ok = bool(body.get("ok"))
        if ok:
            trade = body.get("trade") or {}
            if body.get("duplicate"):
                return True, (
                    f"Order already sent earlier (id={trade.get('id')}); duplicate ignored."
                )
            return True, (
                f"Order accepted by execution service "
                f"(id={trade.get('id')}, qty={trade.get('qty')}, size={size:.0%})."
            )
        return False, str(body.get("reason", "rejected"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            reason = body.get("reason", str(exc))
        except Exception:
            reason = str(exc)
        return False, f"Rejected: {reason}"
    except Exception as exc:
        return False, f"Execution service error: {exc}"
