"""VPOFA Trading Runner (separate process, v4.5).

One cycle per closed bar and stream:
  Data Engine -> ML Engine (RegimeContext) -> Trading rules (TradeDecision)
  -> Execution Service (paper/testnet only) -> TradeOutcome feedback.

It never places a live order. It never changes trading rules or the model.
Contract: DATA_API_CONTRACTS.md section 5; ADR-002, ADR-003, ADR-006.

Run:
  .venv/bin/python "VPOFA v4.0/trading_runner.py" --once --source auto
  .venv/bin/python "VPOFA v4.0/trading_runner.py" --loop --source ccxt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

import storage
import shadow_engine as se
from engine_contracts import (
    DEFAULT_FROZEN_DIR, DEFAULT_PROCESSED_DIR, DEFAULT_RULE_MODEL, PAPER_STREAMS,
    POLICY_VERSION, RISK_CONFIG_VERSION, RULES_VERSION, MarketSnapshot, RegimeContext,
    DecisionRecord, fetch_market_snapshot, iso_utc, make_snapshot_fetcher,
    normalize_symbol, outcome_from_execution_trade, parse_utc, stream_of,
    uncertain_regime_context, utc_now,
)
from ml_engine import detect_regime, load_champion, load_model
from ml_pipeline import _vp_arrays_at
from strategy_engine import (
    CostModel, RiskState, StrategyRiskConfig, StrategySignal, decide_trade,
    strategy_signals,
)

log = logging.getLogger("vpofa.trading_runner")
PROJECT_DIR = Path(__file__).resolve().parent


class ExecutionError(RuntimeError):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# EXECUTION CLIENT (HTTP)
# ─────────────────────────────────────────────────────────────────────────────

class HttpExecutionClient:
    """Small HTTP client for execution_service.py (same endpoints as tests)."""

    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None,
                 timeout: float = 15.0) -> None:
        self.base = (base_url or os.environ.get("VPOFA_EXEC_URL")
                     or "http://127.0.0.1:8787").rstrip("/")
        tok = token if token is not None else os.environ.get("VPOFA_EXEC_TOKEN", "")
        if not tok:
            tok_file = PROJECT_DIR / "data" / "execution_token.txt"
            if tok_file.exists():
                tok = tok_file.read_text().strip()
        self.token = tok
        self.timeout = float(timeout)

    def _call(self, method: str, path: str, body: Optional[dict[str, Any]] = None
              ) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("X-Auth-Token", self.token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as err:
            try:
                payload = json.loads(err.read().decode("utf-8") or "{}")
            except Exception:
                payload = {"ok": False, "reason": str(err)}
            return int(err.code), payload
        except Exception as exc:
            return 0, {"ok": False, "reason": f"Execution service unavailable: {exc}"}

    def get_state(self) -> dict[str, Any]:
        code, payload = self._call("GET", "/state")
        if code != 200:
            raise ExecutionError(str(payload.get("reason") or f"/state failed (HTTP {code})"))
        return payload

    def get_trades(self) -> list[dict[str, Any]]:
        code, payload = self._call("GET", "/trades")
        if code != 200:
            raise ExecutionError(str(payload.get("reason") or f"/trades failed (HTTP {code})"))
        return list(payload.get("trades") or [])

    def place_order(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._call("POST", "/orders", body)

    def mark(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._call("POST", "/mark", body)

    def close(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._call("POST", "/close", body)


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def _sid(entry: Any) -> str:
    if isinstance(entry, str):
        return entry
    if "stream" in entry and entry["stream"]:
        return str(entry["stream"])
    return stream_of(entry["symbol"], entry["timeframe"])


def parse_streams(spec: Optional[str]) -> list[dict[str, str]]:
    """'BTC/USDT:1h,BTC/USDT:4h' -> stream entries."""
    if not spec:
        return [dict(s) for s in PAPER_STREAMS]
    out: list[dict[str, str]] = []
    for part in str(spec).split(","):
        text = part.strip()
        if not text:
            continue
        if ":" not in text:
            raise ValueError(f"Stream must look like SYMBOL:TIMEFRAME, got {text!r}")
        symbol, tf = text.rsplit(":", 1)
        symbol = normalize_symbol(symbol)
        out.append({"stream": f"{symbol}:{tf}", "symbol": symbol, "timeframe": tf})
    if not out:
        raise ValueError("No streams given.")
    return out


class TradingRunner:
    def __init__(
        self,
        *,
        streams: Optional[list[Any]] = None,
        snapshot_fetcher: Optional[Callable[[str, str], MarketSnapshot]] = None,
        source: str = "auto",
        execution_client: Optional[Any] = None,
        detector: Optional[Any] = None,
        model_meta: Optional[dict[str, Any]] = None,
        min_confidence: float = 0.45,
        costs: Optional[CostModel] = None,
        risk: Optional[StrategyRiskConfig] = None,
        total_capital: float = 10000.0,
        enforce_freshness: Optional[bool] = None,
        now_fn: Optional[Callable[[], pd.Timestamp]] = None,
        source_label: str = "paper",
        vp_window: int = 200,
        vp_bins: int = 80,
        freshness_grace_seconds: float = 60.0,
        shadow_detector: Optional[Any] = None,
        shadow_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        raw_streams = streams if streams is not None else PAPER_STREAMS
        self.streams: list[dict[str, str]] = []
        for entry in raw_streams:
            if isinstance(entry, str):
                self.streams.extend(parse_streams(entry))
            else:
                sym = normalize_symbol(entry["symbol"])
                tf = str(entry["timeframe"])
                self.streams.append({"stream": str(entry.get("stream") or f"{sym}:{tf}"),
                                     "symbol": sym, "timeframe": tf})
        self.stream_by_id = {s["stream"]: s for s in self.streams}
        self.snapshot_fetcher = snapshot_fetcher or make_snapshot_fetcher(source)
        self.source = source
        self.exec_client = execution_client or HttpExecutionClient()
        if detector is None and model_meta is None:
            detector, model_meta = load_champion()
        self.detector = detector
        self.model_meta = model_meta
        self.min_confidence = float(min_confidence)
        self.costs = costs or CostModel()
        self.risk = risk or StrategyRiskConfig()
        self.total_capital = float(total_capital)
        self.capital_per_stream = self.total_capital / max(1, len(self.streams))
        self.enforce_freshness = bool(enforce_freshness) if enforce_freshness is not None else False
        self.now_fn = now_fn or (lambda: pd.Timestamp(datetime.now(timezone.utc)))
        self.source_label = source_label or "paper"
        self.vp_window = int(vp_window)
        self.vp_bins = int(vp_bins)
        self._uses_registry_champion = detector is None and model_meta is None
        self._champion_id = str((self.model_meta or {}).get("model_id") or "")
        self.freshness_grace_seconds = float(freshness_grace_seconds)
        self._last_as_of: dict[str, Any] = {}
        # Shadow Mode: the challenger evaluates the same bars, without orders.
        # It is used when a model with status 'shadow' exists in the registry,
        # or when a test passes shadow_detector/shadow_meta directly.
        self._shadow_from_registry = shadow_detector is None and shadow_meta is None
        self.shadow_detector = shadow_detector
        self.shadow_meta = shadow_meta
        self._shadow_id = str((shadow_meta or {}).get("model_id") or "")
        storage.init_db()

    # ── helpers ──────────────────────────────────────────────────────────
    def _decision_id(self, stream: str, symbol: str, timeframe: str, as_of: Any) -> str:
        raw = f"{stream}|{symbol}|{timeframe}|{iso_utc(as_of)}|{RULES_VERSION}|{POLICY_VERSION}"
        return "dec_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _signals(self, snap: MarketSnapshot) -> list[StrategySignal]:
        bars = snap.bars
        min_bars = max(30, int(self.vp_window))
        if bars is None or len(bars) < min_bars:
            return []
        # The VP window must be full (default 200 closed bars), same as the
        # backtest. Before enough valid history the rule gives NO_TRADE.
        needed = ["high", "low", "close", "volume"]
        if any(c not in bars.columns for c in needed):
            return []
        recent = bars.iloc[-int(self.vp_window):]
        vals = recent[needed].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals[:, 3] < 0).any():
            return []
        if (vals[:, 0] < vals[:, 1]).any():
            return []
        close = float(bars["close"].iloc[-1])
        atr_col = "atr_smoothed" if "atr_smoothed" in bars.columns else ("atr" if "atr" in bars.columns else None)
        if atr_col is None:
            return []
        atr = float(bars[atr_col].iloc[-1]) if np.isfinite(bars[atr_col].iloc[-1]) else float("nan")
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(close) and close > 0):
            return []
        highs = bars["high"].to_numpy(dtype=float)
        lows = bars["low"].to_numpy(dtype=float)
        vols = bars["volume"].to_numpy(dtype=float)
        vp = _vp_arrays_at(highs, lows, vols, len(bars) - 1,
                           bins=self.vp_bins, max_bars=self.vp_window)
        if not vp:
            return []
        return strategy_signals(close, vp, atr, self.risk)

    def _risk_state(
        self, now_ts: pd.Timestamp, halted: bool,
        prices: Optional[dict[str, float]] = None,
        trades: Optional[list[dict[str, Any]]] = None,
    ) -> RiskState:
        """Account risk state across ALL streams.

        Equity = total capital + all closed net PnL + unrealized PnL. Open
        positions, exposure, open risk and symbols cover every stream, so
        BTC and ETH share one risk picture.
        """
        allocation = float(self.total_capital)
        outcomes = storage.list_trade_outcomes(limit=100000)
        realized = 0.0
        peak = allocation
        day = str(now_ts.date())
        before_today = 0.0
        for o in outcomes:
            pnl = float(o.get("net_pnl") or 0.0)
            et = parse_utc(o.get("exit_ts"))
            if et is None or str(et.date()) < day:
                before_today += pnl
            realized += pnl
            peak = max(peak, allocation + realized)
        unrealized = 0.0
        exposure = 0.0
        open_risk = 0.0
        open_symbols: dict[str, float] = {}
        open_count = 0
        price_map = prices or {}
        for t in trades or []:
            tstatus = str(t.get("status") or "").upper()
            if tstatus not in ("OPEN", "PENDING", "UNKNOWN"):
                continue
            open_count += 1
            qty = float(t.get("qty") or 0.0)
            entry = float(t.get("entry") or t.get("planned_price") or 0.0)
            stop = float(t.get("stop") or 0.0)
            notional = qty * entry if entry > 0 and qty > 0 else 0.0
            sym = normalize_symbol(t.get("symbol") or "")
            open_symbols[sym] = open_symbols.get(sym, 0.0) + notional
            exposure += notional
            if qty > 0 and entry > 0 and stop > 0:
                open_risk += qty * abs(entry - stop)
            last_px = price_map.get(sym)
            if tstatus == "OPEN" and last_px is not None and entry > 0 and qty > 0:
                direction = 1.0 if str(t.get("side") or "").upper() == "BUY" else -1.0
                unrealized += (float(last_px) - entry) * qty * direction
        equity = allocation + realized + unrealized
        state = RiskState(
            balance=allocation + realized, equity=equity,
            peak_equity=max(peak, equity), day_start_equity=allocation + before_today,
            day=day, open_positions=open_count, exposure_notional=exposure,
            open_risk_amount=open_risk, open_symbols=open_symbols,
        )
        if halted:
            state.halted = True
            state.halt_reason = "Execution service kill switch is active"
        return state

    def _submit_pending(self, po: dict[str, Any], snap: MarketSnapshot,
                        trades: list[dict[str, Any]], summary: dict[str, Any],
                        opened_ids: Optional[set[int]] = None) -> Optional[int]:
        decision_id = str(po.get("decision_id") or "")
        payload = po.get("payload") or {}
        dec = payload.get("decision") or {}
        order = dict(payload.get("order") or {})
        sid = str(po.get("stream") or "")
        if not dec or not order:
            storage.update_pending_order(decision_id, "cancelled", note="empty pending payload")
            storage.update_decision_execution(decision_id, "CANCELLED_GAP")
            return None
        active = [t for t in trades
                  if (t.get("stream") or "") == sid
                  and str(t.get("status") or "").upper() in ("OPEN", "PENDING", "UNKNOWN")]
        if active:
            storage.update_pending_order(decision_id, "cancelled",
                                         note="position already open for stream")
            storage.update_decision_execution(decision_id, "CANCELLED_POSITION")
            summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
            return None
        # Account-level cap across ALL streams. For the first paper run the
        # default is one open position for the whole account, so BTC and ETH
        # cannot create shared risk at the same time.
        active_all = [t for t in trades
                      if str(t.get("status") or "").upper() in ("OPEN", "PENDING", "UNKNOWN")]
        max_account = int(getattr(self.risk, "max_account_positions", 1) or 1)
        if len(active_all) >= max_account:
            storage.update_pending_order(
                decision_id, "cancelled",
                note=f"account position cap reached ({len(active_all)}/{max_account})",
            )
            storage.update_decision_execution(decision_id, "CANCELLED_POSITION")
            summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
            return None
        # Portfolio risk: the same symbol in another stream (BTC 1h and BTC 4h)
        # is fully correlated. Do not hold two such positions at the same time.
        sym = normalize_symbol(str(dec.get("symbol") or po.get("symbol") or ""))
        corr_limit = float(getattr(self.risk, "correlation_limit", 0.8) or 0.8)
        if sym and corr_limit < 1.0:
            corr_active = [
                t for t in trades
                if str(t.get("status") or "").upper() in ("OPEN", "PENDING", "UNKNOWN")
                and normalize_symbol(t.get("symbol") or "") == sym
                and (t.get("stream") or "") != sid
            ]
            if corr_active:
                storage.update_pending_order(
                    decision_id, "cancelled",
                    note=f"correlated exposure: {sym} is already open in another stream",
                )
                storage.update_decision_execution(decision_id, "CANCELLED_POSITION")
                summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
                return None
        # The pending order is valid only for the bar right after the signal bar.
        sig_ts = parse_utc(po.get("signal_bar_ts"))
        if sig_ts is not None and snap.as_of is not None:
            bar_seconds = int(snap.bar_seconds or 3600)
            if (snap.as_of - sig_ts).total_seconds() > 1.5 * bar_seconds:
                storage.update_pending_order(
                    decision_id, "cancelled", note="signal is stale: next bar was missed",
                )
                storage.update_decision_execution(decision_id, "CANCELLED_GAP")
                summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
                return None
        # Forward fill: the runner sends the order when the cycle runs, after
        # the bar closes. It can only fill at the current price (this bar's
        # close). It never fills at the open of a bar after seeing its high/low.
        fill_px = float(snap.bars["close"].iloc[-1])
        stop = float(dec["stop"])
        tp = float(dec["take_profit"])
        action = str(dec.get("action") or "")
        gap_ok = (stop < fill_px < tp) if action == "LONG" else (tp < fill_px < stop)
        if not (gap_ok and np.isfinite(fill_px) and fill_px > 0):
            storage.update_pending_order(
                decision_id, "cancelled",
                note=f"fill price {fill_px} is outside stop/target ({stop} / {tp})",
            )
            storage.update_decision_execution(decision_id, "CANCELLED_GAP")
            summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
            return None
        # Account-level dollar risk cap across ALL streams (risk to stop).
        open_risk = 0.0
        for t in active_all:
            q = float(t.get("qty") or 0.0)
            e = float(t.get("entry") or t.get("planned_price") or 0.0)
            s = float(t.get("stop") or 0.0)
            if q > 0 and e > 0 and s > 0:
                open_risk += q * abs(e - s)
        new_risk = float(order.get("qty") or 0.0) * abs(fill_px - stop)
        risk_cap = (self.total_capital
                    * float(getattr(self.risk, "max_account_risk_pct", 2.0) or 2.0) / 100.0)
        if new_risk > 0 and open_risk + new_risk > risk_cap + 1e-9:
            storage.update_pending_order(
                decision_id, "cancelled",
                note=(f"account risk {open_risk + new_risk:.2f} would exceed the "
                      f"{risk_cap:.2f} account limit"),
            )
            storage.update_decision_execution(decision_id, "CANCELLED_POSITION")
            summary["pending_cancelled"] = summary.get("pending_cancelled", 0) + 1
            return None
        order["price"] = fill_px
        order["reference_price"] = fill_px
        order["source"] = f"trading_runner:{sid}"
        code, resp = self.exec_client.place_order(order)
        if code == 200 and resp.get("ok"):
            trade = resp.get("trade") or {}
            tid = trade.get("id")
            note = "duplicate request (same decision_id)" if resp.get("duplicate") else ""
            storage.update_pending_order(decision_id, "submitted", trade_id=tid, note=note)
            tstatus = str(trade.get("status") or "").upper()
            status = "CLOSED" if tstatus == "CLOSED" else ("UNKNOWN" if resp.get("unknown") else "OPEN")
            storage.update_decision_execution(decision_id, status, trade_id=tid)
            summary["orders_submitted"] = summary.get("orders_submitted", 0) + 1
            if opened_ids is not None and tid is not None and tstatus != "CLOSED":
                opened_ids.add(int(tid))
            return None if tid is None else int(tid)
        reason = str(resp.get("reason") or f"HTTP {code}")
        storage.update_pending_order(decision_id, "rejected", note=reason)
        storage.update_decision_execution(decision_id, "REJECTED")
        summary["orders_rejected"] = summary.get("orders_rejected", 0) + 1
        summary["errors"].append(f"{sid}: execution rejected the order: {reason}")
        return None

    # ── shadow mode (no orders) and equity history ─────────────────────
    def _refresh_shadow_model(self, summary: dict[str, Any]) -> None:
        """Load or drop the shadow model when the registry changes."""
        try:
            row = storage.get_shadow_model()
            new_id = str(row.get("model_id")) if row else ""
            if new_id == self._shadow_id:
                return
            self._shadow_id = new_id
            if not row:
                self.shadow_detector, self.shadow_meta = None, None
                summary["shadow_model"] = None
                return
            detector, meta = load_model(row)
            self.shadow_detector, self.shadow_meta = detector, meta
            if detector is None:
                summary["shadow_model"] = None
                summary["warnings"].append(f"Shadow model unavailable: {meta.get('error')}")
            else:
                summary["shadow_model"] = new_id
        except Exception as exc:
            self.shadow_detector, self.shadow_meta, self._shadow_id = None, None, ""
            summary["warnings"].append(f"Shadow model reload failed: {exc}")

    def _shadow_arms(self) -> list[tuple[str, Any, dict[str, Any]]]:
        """(arm, detector, meta) for the champion arm and the challenger arm."""
        arms: list[tuple[str, Any, dict[str, Any]]] = []
        if self.detector is not None:
            meta = dict(self.model_meta) if self.model_meta else dict(DEFAULT_RULE_MODEL)
            if self.model_meta is None:
                meta["model_id"] = f"regime-{getattr(self.detector, 'name', 'rule')}-custom"
            if not meta.get("error"):
                arms.append(("champion", self.detector, meta))
        if self.shadow_detector is not None and self.shadow_meta and not self.shadow_meta.get("error"):
            sid = str(self.shadow_meta.get("model_id") or "")
            champ_id = str((arms[0][2] if arms else {}).get("model_id") or "")
            if sid and sid != champ_id:
                arms.append(("challenger", self.shadow_detector, self.shadow_meta))
        return arms

    def _shadow_decision_id(self, arm: str, model_id: str, stream: str, as_of: Any) -> str:
        raw = f"shadow|{arm}|{model_id}|{stream}|{iso_utc(as_of)}|{RULES_VERSION}"
        return "shd_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _shadow_risk_state(self, arm: str, model_id: str,
                           prices: dict[str, float], now_ts: pd.Timestamp) -> RiskState:
        """Risk state of ONE shadow arm. It never touches the paper account."""
        allocation = float(self.total_capital)
        rows = storage.list_shadow_trades(model_id=model_id, arm=arm, limit=100000)
        realized = 0.0
        peak = allocation
        day = str(now_ts.date())
        before_today = 0.0
        unrealized = 0.0
        exposure = 0.0
        open_risk = 0.0
        open_symbols: dict[str, float] = {}
        open_count = 0
        for r in rows:
            status = str(r.get("status") or "").upper()
            if status == "CLOSED":
                pnl = float(r.get("net_pnl") or 0.0)
                et = parse_utc(r.get("exit_ts"))
                if et is None or str(et.date()) < day:
                    before_today += pnl
                realized += pnl
                peak = max(peak, allocation + realized)
            elif status in ("OPEN", "PENDING"):
                open_count += 1
                qty = float(r.get("qty") or 0.0)
                entry = float(r.get("entry_price") or r.get("entry") or 0.0)
                stop = float(r.get("stop") or 0.0)
                notional = qty * entry if qty > 0 and entry > 0 else 0.0
                sym = normalize_symbol(r.get("symbol") or "")
                open_symbols[sym] = open_symbols.get(sym, 0.0) + notional
                exposure += notional
                if qty > 0 and entry > 0 and stop > 0:
                    open_risk += qty * abs(entry - stop)
                last = prices.get(sym)
                if status == "OPEN" and last is not None and entry > 0 and qty > 0:
                    direction = 1.0 if str(r.get("action") or "").upper() == "LONG" else -1.0
                    unrealized += (float(last) - entry) * qty * direction
        equity = allocation + realized + unrealized
        return RiskState(
            balance=allocation + realized, equity=equity,
            peak_equity=max(peak, equity), day_start_equity=allocation + before_today,
            day=day, open_positions=open_count, exposure_notional=exposure,
            open_risk_amount=open_risk, open_symbols=open_symbols,
        )

    def _shadow_cancel(self, decision_id: str, note: str, summary: dict[str, Any]) -> None:
        storage.update_shadow_trade(decision_id, status="CANCELLED", note=note[:500])
        summary["shadow_cancelled"] = summary.get("shadow_cancelled", 0) + 1

    def _shadow_open_pending(self, po: dict[str, Any], snap: MarketSnapshot, close: float,
                             bar_seconds: int, summary: dict[str, Any]) -> None:
        """Fill one pending shadow entry at the close of the next bar (no order)."""
        did = str(po["decision_id"])
        arm, model_id, sid = str(po["arm"]), str(po["model_id"]), str(po["stream"])
        action = str(po.get("action") or "").upper()
        stop, tp = float(po.get("stop") or 0.0), float(po.get("take_profit") or 0.0)
        qty = float(po.get("qty") or 0.0)
        sig_ts = parse_utc(po.get("signal_bar_ts"))
        if sig_ts is not None and snap.as_of is not None:
            if (snap.as_of - sig_ts).total_seconds() > 1.5 * bar_seconds:
                self._shadow_cancel(did, "signal is stale: next bar was missed", summary)
                return
        rows = storage.list_shadow_trades(model_id=model_id, arm=arm, limit=100000)
        active = [r for r in rows
                  if str(r.get("status") or "").upper() in ("OPEN", "PENDING")
                  and r.get("decision_id") != did]
        max_account = int(getattr(self.risk, "max_account_positions", 1) or 1)
        if len(active) >= max_account:
            self._shadow_cancel(did, f"account position cap reached ({len(active)}/{max_account})", summary)
            return
        if any(r.get("stream") == sid for r in active):
            self._shadow_cancel(did, "position already open for stream", summary)
            return
        sym = normalize_symbol(str(po.get("symbol") or ""))
        corr_limit = float(getattr(self.risk, "correlation_limit", 0.8) or 0.8)
        if corr_limit < 1.0 and any(
            normalize_symbol(str(r.get("symbol") or "")) == sym for r in active
        ):
            self._shadow_cancel(did, f"correlated exposure: {sym} is already open in another stream", summary)
            return
        gap_ok = (stop < close < tp) if action == "LONG" else (tp < close < stop)
        if not (gap_ok and np.isfinite(close) and close > 0 and qty > 0):
            self._shadow_cancel(did, f"fill price {close} is outside stop/target ({stop} / {tp})", summary)
            return
        fill = se.entry_fill(close, action, self.costs)
        fee = se.entry_fee(qty, fill, self.costs)
        storage.update_shadow_trade(
            did, status="OPEN", entry_ts=iso_utc(snap.as_of), entry_price=fill,
            fees=round(fee, 8), slippage_cost=round(abs(fill - close) * qty, 8), note="",
        )
        summary["shadow_opened"] = summary.get("shadow_opened", 0) + 1

    def _shadow_close(self, trade: dict[str, Any], exit_price: float, reason: str,
                      bar_iso: str, bar_seconds: int, summary: dict[str, Any]) -> None:
        res = se.close_pnl(trade, exit_price, reason, self.costs)
        entry_ts = parse_utc(trade.get("entry_ts"))
        exit_ts = parse_utc(bar_iso)
        holding = 0
        if entry_ts is not None and exit_ts is not None and bar_seconds > 0:
            holding = max(0, int((exit_ts - entry_ts).total_seconds() // bar_seconds))
        storage.update_shadow_trade(
            str(trade["decision_id"]), status="CLOSED", exit_ts=bar_iso,
            exit_price=res["exit_price"], exit_reason=res["exit_reason"],
            fees=res["fees"], gross_pnl=res["gross_pnl"], net_pnl=res["net_pnl"],
            r_multiple=res["r_multiple"], holding_bars=holding,
        )
        summary["shadow_closed"] = summary.get("shadow_closed", 0) + 1

    def _shadow_step(self, snap: MarketSnapshot, snapshots: dict[str, MarketSnapshot],
                     info: dict[str, Any], now_ts: pd.Timestamp,
                     summary: dict[str, Any]) -> None:
        """Run the champion arm and the challenger arm on this closed bar.

        No order is sent. Each arm fills pending entries at this bar's close,
        makes a new decision for the next bar, marks open positions and
        applies the time exit. Results go to the shadow_trades table.
        """
        arms = self._shadow_arms()
        if not arms or snap.as_of is None or snap.bars is None or len(snap.bars) == 0:
            return
        sid = stream_of(snap.symbol, snap.timeframe)
        bar_seconds = int(snap.bar_seconds or 3600)
        bar_iso = iso_utc(snap.as_of)
        close = float(snap.bars["close"].iloc[-1])
        hi = float(snap.bars["high"].iloc[-1])
        lo = float(snap.bars["low"].iloc[-1])
        price_map: dict[str, float] = {}
        for other in list(snapshots.values()) + [snap]:
            if other is not None and other.ok and other.bars is not None and len(other.bars) > 0:
                price_map[normalize_symbol(other.symbol)] = float(other.bars["close"].iloc[-1])
        signals = self._signals(snap)
        best = max(signals, key=lambda x: x.rr) if signals else None
        result: dict[str, Any] = {}
        for arm, detector, meta in arms:
            model_id = str(meta.get("model_id") or "")
            if not model_id:
                continue
            arm_info: dict[str, Any] = {"model_id": model_id}
            # (a) Pending entries from earlier signal bars -> fill at this close.
            for po in storage.list_shadow_trades(model_id=model_id, arm=arm, stream=sid, status="PENDING"):
                p_sig = parse_utc(po.get("signal_bar_ts"))
                if p_sig is None or snap.as_of <= p_sig:
                    continue
                self._shadow_open_pending(po, snap, close, bar_seconds, summary)
            # (b) New decision at this bar close, for the next bar.
            if best is not None:
                ctx = detect_regime(
                    snap, detector, meta, min_confidence=self.min_confidence,
                    vp_window=self.vp_window, vp_bins=self.vp_bins, now=now_ts,
                )
                did = self._shadow_decision_id(arm, model_id, sid, snap.as_of)
                if storage.get_shadow_trade(did) is None:
                    state = self._shadow_risk_state(arm, model_id, price_map, now_ts)
                    dec = decide_trade(
                        best, ctx, state, self.risk, self.costs, symbol=snap.symbol,
                        decision_id=did, bar_open_ts=snap.as_of, stream=sid,
                        regime_id=ctx.regime_id, policy_version=POLICY_VERSION,
                        rules_version=RULES_VERSION, risk_config_version=RISK_CONFIG_VERSION,
                        account={"equity": round(state.equity, 4),
                                 "balance": round(state.balance, 4),
                                 "open_positions": state.open_positions, "shadow": True},
                    )
                    if dec.approved and dec.qty > 0:
                        storage.save_shadow_trade({
                            "arm": arm, "model_id": model_id, "decision_id": did,
                            "stream": sid, "symbol": snap.symbol, "timeframe": snap.timeframe,
                            "signal_bar_ts": bar_iso, "status": "PENDING",
                            "action": dec.action, "entry": dec.entry, "stop": dec.stop,
                            "take_profit": dec.take_profit, "qty": dec.qty,
                            "notional": dec.notional, "risk_amount": dec.risk_amount,
                            "time_exit_bars": int(dec.time_exit_bars),
                            "regime": ctx.regime, "regime_confidence": float(ctx.confidence),
                            "payload": {"reasons": list(dec.reasons)},
                        })
                        arm_info["decision"] = {"action": dec.action, "status": "PENDING"}
            # (c) Mark open positions with this bar's high/low (entry bar skipped).
            for t in storage.list_shadow_trades(model_id=model_id, arm=arm, stream=sid, status="OPEN"):
                if str(t.get("entry_ts") or "") == bar_iso:
                    continue
                action = str(t.get("action") or "").upper()
                stop, tp = float(t.get("stop") or 0.0), float(t.get("take_profit") or 0.0)
                reason = exit_px = None
                if action == "LONG":
                    if lo <= stop:
                        reason, exit_px = "SL", stop
                    elif hi >= tp:
                        reason, exit_px = "TP", tp
                else:
                    if hi >= stop:
                        reason, exit_px = "SL", stop
                    elif lo <= tp:
                        reason, exit_px = "TP", tp
                if reason is not None and exit_px is not None:
                    self._shadow_close(t, float(exit_px), reason, bar_iso, bar_seconds, summary)
            # (d) Time exit at this bar close (same rule as the paper runner).
            for t in storage.list_shadow_trades(model_id=model_id, arm=arm, stream=sid, status="OPEN"):
                if str(t.get("entry_ts") or "") == bar_iso:
                    continue
                p_sig = parse_utc(t.get("signal_bar_ts"))
                te = int(t.get("time_exit_bars") or self.risk.max_holding_bars)
                if p_sig is not None and snap.as_of >= p_sig + pd.Timedelta(seconds=(1 + te) * bar_seconds):
                    self._shadow_close(t, close, "TIME_EXIT", bar_iso, bar_seconds, summary)
            arm_info["open"] = len(storage.list_shadow_trades(
                model_id=model_id, arm=arm, stream=sid, status="OPEN"))
            result[arm] = arm_info
        if result:
            info["shadow"] = result

    def _record_equity(self, now_ts: pd.Timestamp, snapshots: dict[str, MarketSnapshot],
                       trades: list[dict[str, Any]], exec_state: dict[str, Any],
                       summary: dict[str, Any]) -> None:
        """Store one paper equity snapshot for the continuous equity chart."""
        price_map: dict[str, float] = {}
        for snap in snapshots.values():
            if snap is not None and snap.ok and snap.bars is not None and len(snap.bars) > 0:
                price_map[normalize_symbol(snap.symbol)] = float(snap.bars["close"].iloc[-1])
        rs = self._risk_state(now_ts, bool(exec_state.get("halted")), prices=price_map, trades=trades)
        model_id = (self._champion_id or str((self.model_meta or {}).get("model_id") or "")
                    or str(DEFAULT_RULE_MODEL.get("model_id") or "regime-rule-v1"))
        storage.save_equity_snapshot({
            "as_of": iso_utc(now_ts), "mode": self.source_label,
            "equity": round(rs.equity, 6), "balance": round(rs.balance, 6),
            "realized_pnl": round(rs.balance - self.total_capital, 6),
            "unrealized_pnl": round(rs.equity - rs.balance, 6),
            "open_positions": rs.open_positions,
            "open_risk_amount": round(rs.open_risk_amount, 6),
            "model_id": model_id,
            "payload": {"execution_equity": exec_state.get("equity"),
                        "total_capital": self.total_capital, "source": self.source_label},
        })
        summary["equity_snapshot"] = round(rs.equity, 4)

    # ── one cycle ────────────────────────────────────────────────────────
    def run_cycle(self, now: Optional[pd.Timestamp] = None,
                  force: bool = False) -> dict[str, Any]:
        now_ts = parse_utc(now) if now is not None else self.now_fn()
        summary: dict[str, Any] = {
            "time": iso_utc(now_ts), "mode": self.source_label, "streams": {},
            "marked_closed": 0, "time_exits": 0, "outcomes_new": 0,
            "pending_submitted": 0, "pending_cancelled": 0,
            "orders_submitted": 0, "orders_rejected": 0,
            "shadow_opened": 0, "shadow_closed": 0, "shadow_cancelled": 0,
            "warnings": [], "errors": [], "fatal": False,
        }
        # Reload the champion if an admin promoted a new model while the
        # runner is running 24/7. This checks the registry on every cycle.
        if self._uses_registry_champion:
            try:
                row = storage.get_champion_model()
                new_id = str(row.get("model_id")) if row else "regime-rule-v1"
                if new_id != self._champion_id:
                    self.detector, self.model_meta = load_champion()
                    self._champion_id = str((self.model_meta or {}).get("model_id") or "")
                    summary["model_reloaded"] = self._champion_id
            except Exception as exc:
                summary["warnings"].append(f"Champion reload check failed: {exc}")
        if self._shadow_from_registry:
            self._refresh_shadow_model(summary)
        try:
            exec_state = self.exec_client.get_state()
            trades = self.exec_client.get_trades()
        except Exception as exc:
            summary["fatal"] = True
            summary["errors"].append(f"Execution service unavailable: {exc}")
            return summary

        limits = exec_state.get("limits") or {}
        try:
            max_account = int(getattr(self.risk, "max_account_positions", 1) or 1)
            if int(limits.get("max_open_positions") or 0) < max_account:
                summary["warnings"].append(
                    f"Execution max_open_positions={limits.get('max_open_positions')} is lower "
                    f"than the account position cap {max_account}. Raise VPOFA_EXEC_MAX_OPEN_POSITIONS."
                )
            if float(limits.get("max_position_usd") or 0.0) < self.total_capital:
                summary["warnings"].append(
                    f"Execution max_position_usd={limits.get('max_position_usd')} is below the "
                    f"total capital {self.total_capital:.2f}. Large orders can be rejected. "
                    f"Raise VPOFA_EXEC_MAX_POSITION_USD."
                )
            per_trade_risk = (self.total_capital
                              * float(getattr(self.risk, "risk_per_trade_pct", 1.0)) / 100.0)
            if float(limits.get("max_risk_usd") or 0.0) < per_trade_risk:
                summary["warnings"].append(
                    f"Execution max_risk_usd={limits.get('max_risk_usd')} is below the per-trade "
                    f"risk {per_trade_risk:.2f}. Orders can be rejected. "
                    f"Raise VPOFA_EXEC_MAX_RISK_USD."
                )
        except (TypeError, ValueError):
            pass
        halted = bool(exec_state.get("halted"))

        snapshots: dict[str, MarketSnapshot] = {}
        opened_ids: set[int] = set()
        for s in self.streams:
            sid = s["stream"]
            info: dict[str, Any] = {"symbol": s["symbol"], "timeframe": s["timeframe"]}
            summary["streams"][sid] = info
            try:
                snap = self.snapshot_fetcher(s["symbol"], s["timeframe"])
            except Exception as exc:
                summary["errors"].append(f"{sid}: snapshot failed: {exc}")
                info["error"] = str(exc)
                continue
            snapshots[sid] = snap
            info["as_of"] = iso_utc(snap.as_of)
            info["data_version"] = snap.data_version
            info["source"] = snap.source
            live_source = str(snap.source).startswith("ccxt")
            fresh_ok = True
            stale_reason = ""
            if (self.enforce_freshness or live_source) and snap.ok and \
                    snap.is_stale(now=now_ts, grace_seconds=self.freshness_grace_seconds):
                fresh_ok = False
                stale_reason = f"Market data is stale (last closed bar {iso_utc(snap.as_of)})."
            process_new = bool(force or (snap.as_of is not None and snap.as_of != self._last_as_of.get(sid)))
            if snap.as_of is not None:
                self._last_as_of[sid] = snap.as_of
            if not process_new:
                info["skipped"] = "no new closed bar"
                continue

            # 1) RegimeContext (ML Engine) -- fail closed
            try:
                if not snap.ok:
                    ctx = uncertain_regime_context(
                        snap, ["Market data is not valid"] + list(snap.errors)[:3],
                        model_meta=self.model_meta, min_confidence=self.min_confidence, now=now_ts,
                    )
                elif not fresh_ok:
                    ctx = uncertain_regime_context(
                        snap, [stale_reason], model_meta=self.model_meta,
                        min_confidence=self.min_confidence, now=now_ts,
                    )
                else:
                    ctx = detect_regime(
                        snap, self.detector, self.model_meta,
                        min_confidence=self.min_confidence, now=now_ts,
                        vp_window=self.vp_window, vp_bins=self.vp_bins,
                    )
            except Exception as exc:  # never raise into an order
                ctx = uncertain_regime_context(
                    snap, [f"Regime detection failed: {exc}"], model_meta=self.model_meta,
                    min_confidence=self.min_confidence, now=now_ts,
                )
            try:
                storage.save_regime_snapshot(ctx)
            except Exception as exc:
                summary["errors"].append(f"{sid}: could not save regime snapshot: {exc}")
            info["regime"] = ctx.regime
            info["confidence"] = round(float(ctx.confidence), 4)
            if not snap.ok:
                info["data_ok"] = False
                info["data_errors"] = list(snap.errors)[:3]
            elif not fresh_ok:
                info["data_ok"] = False
                info["data_error"] = stale_reason

            # 2) Pending orders from an earlier signal bar -> this bar open
            if snap.ok and fresh_ok:
                try:
                    for po in storage.list_pending_orders(stream=sid, status="pending"):
                        sig_ts = parse_utc(po.get("signal_bar_ts"))
                        if sig_ts is None or snap.as_of is None or snap.as_of <= sig_ts:
                            continue
                        self._submit_pending(po, snap, trades, summary, opened_ids)
                    trades = self.exec_client.get_trades()
                    exec_state = self.exec_client.get_state()
                    halted = bool(exec_state.get("halted"))
                except Exception as exc:
                    summary["errors"].append(f"{sid}: pending order step failed: {exc}")

            # 3) Rule signal at this bar close -> decision for the next bar
            if snap.ok and fresh_ok and not halted:
                try:
                    signals = self._signals(snap)
                except Exception as exc:
                    signals = []
                    summary["errors"].append(f"{sid}: signal step failed: {exc}")
                if signals:
                    best = max(signals, key=lambda x: x.rr)
                    # Account-wide count and risk state (all streams).
                    open_count = sum(
                        1 for t in trades
                        if str(t.get("status") or "").upper() in ("OPEN", "PENDING", "UNKNOWN")
                    )
                    price_map = {s["symbol"]: float(snap.bars["close"].iloc[-1])}
                    for other in snapshots.values():
                        if (other is not None and other.ok and other.bars is not None
                                and len(other.bars) > 0):
                            price_map[normalize_symbol(other.symbol)] = float(
                                other.bars["close"].iloc[-1]
                            )
                    risk_state = self._risk_state(now_ts, halted, prices=price_map, trades=trades)
                    decision_id = self._decision_id(sid, s["symbol"], s["timeframe"], snap.as_of)
                    existing = storage.get_decision_record(decision_id)
                    if existing is not None:
                        # Idempotent re-run of the same bar: do not create a second decision.
                        info["decision"] = {
                            "action": existing.get("action"),
                            "execution_status": existing.get("execution_status"),
                            "note": "decision already recorded for this bar",
                        }
                        continue
                    account = {
                        "account_mode": "paper", "capital_allocation": self.total_capital,
                        "equity": round(risk_state.equity, 4), "balance": round(risk_state.balance, 4),
                        "peak_equity": round(risk_state.peak_equity, 4),
                        "open_positions": open_count, "halted": bool(risk_state.halted),
                    }
                    dec = decide_trade(
                        best, ctx, risk_state, self.risk, self.costs,
                        symbol=s["symbol"], decision_id=decision_id, bar_open_ts=snap.as_of,
                        stream=sid, regime_id=ctx.regime_id, policy_version=POLICY_VERSION,
                        rules_version=RULES_VERSION, risk_config_version=RISK_CONFIG_VERSION,
                        account=account,
                    )
                    dec_payload = dec.to_contract_dict()
                    dec_payload.update({
                        "timeframe": s["timeframe"], "snapshot_id": snap.snapshot_id,
                        "data_version": snap.data_version, "model_id": ctx.model_id,
                        "model_version": ctx.model_version,
                        "decision_bar_ts": iso_utc(snap.as_of),
                    })
                    rec = DecisionRecord(
                        decision_id=decision_id, stream=sid, symbol=s["symbol"],
                        timeframe=s["timeframe"], bar_open_ts=iso_utc(snap.as_of),
                        action=dec.action, execution_status="NO_TRADE",
                        trade_id=None, entry=dec.entry, stop=dec.stop,
                        take_profit=dec.take_profit, qty=dec.qty, notional=dec.notional,
                        risk_amount=dec.risk_amount, time_exit_bars=int(dec.time_exit_bars),
                        regime_id=ctx.regime_id, regime=ctx.regime,
                        regime_confidence=float(ctx.confidence), model_id=ctx.model_id,
                        model_version=ctx.model_version, snapshot_id=snap.snapshot_id,
                        data_version=snap.data_version, rules_version=RULES_VERSION,
                        policy_version=POLICY_VERSION, reasons=list(dec.reasons),
                        payload=dec_payload, created_at=iso_utc(now_ts),
                    )
                    if dec.approved and dec.qty > 0:
                        order = dec.to_order_body(source=f"trading_runner:{sid}")
                        storage.save_pending_order({
                            "decision_id": decision_id, "stream": sid,
                            "symbol": s["symbol"], "timeframe": s["timeframe"],
                            "signal_bar_ts": iso_utc(snap.as_of), "status": "pending",
                            "payload": {
                                "decision": dec_payload, "order": order,
                                "time_exit_bars": int(dec.time_exit_bars),
                            },
                        })
                        rec.execution_status = "PENDING_NEXT_BAR"
                    storage.save_decision_record(rec)
                    info["decision"] = {
                        "action": dec.action, "execution_status": rec.execution_status,
                        "qty": round(float(dec.qty), 8), "entry": dec.entry,
                        "stop": dec.stop, "take_profit": dec.take_profit,
                        "regime": ctx.regime, "rejected_checks": [
                            r for r in dec.reasons if "does not allow" in r or "UNCERTAIN" in r
                            or "Reward/cost" in r or "Max open" in r or "below" in r
                        ][:3],
                    }
                elif not halted:
                    info["decision"] = None
            elif halted:
                info["decision"] = {"action": "NO_TRADE", "execution_status": "HALTED",
                                    "reason": "Execution service kill switch is active"}

            # 3b) Shadow Mode: champion arm and challenger arm evaluate the
            # same bar. No order is sent to the Execution Service.
            if snap.ok and fresh_ok:
                try:
                    self._shadow_step(snap, snapshots, info, now_ts, summary)
                except Exception as exc:
                    summary["errors"].append(f"{sid}: shadow step failed: {exc}")

        # 4) Mark open positions with this bar's high/low/close (stop first)
        prices: dict[str, float] = {}
        bars_map: dict[str, dict[str, float]] = {}
        for sid, snap in snapshots.items():
            if snap is None or not snap.ok or snap.bars is None or len(snap.bars) == 0:
                continue
            last = snap.bars.iloc[-1]
            prices[snap.symbol] = float(last["close"])
            bars_map[sid] = {
                "high": float(last["high"]), "low": float(last["low"]),
                "close": float(last["close"]),
            }
        if bars_map:
            try:
                code, resp = self.exec_client.mark({
                    "prices": prices, "bars": bars_map, "exclude_ids": sorted(opened_ids),
                })
                if code == 200 and resp.get("ok"):
                    summary["marked_closed"] += len(resp.get("closed") or [])
                else:
                    summary["errors"].append(f"mark failed: {resp.get('reason') or code}")
            except Exception as exc:
                summary["errors"].append(f"mark failed: {exc}")

        # 5) Time exits for positions older than max_holding_bars
        try:
            state_after = self.exec_client.get_state()
            for t in state_after.get("open_positions") or []:
                if str(t.get("status") or "").upper() != "OPEN":
                    continue
                sid = str(t.get("stream") or "")
                snap = snapshots.get(sid)
                if snap is None or not snap.ok or snap.as_of is None or snap.bars is None or len(snap.bars) == 0:
                    continue
                if not (str(snap.source).startswith("ccxt") or self.enforce_freshness or force):
                    pass  # replay/frozen data also uses bar-time logic below
                dec = storage.get_decision_record(str(t.get("client_order_id") or ""))
                if not dec:
                    continue
                sig_ts = parse_utc(dec.get("bar_open_ts"))
                te = int((dec.get("payload") or {}).get("time_exit_bars") or dec.get("time_exit_bars") or 10)
                if sig_ts is not None and snap.as_of >= sig_ts + pd.Timedelta(seconds=(1 + te) * snap.bar_seconds):
                    last = snap.bars.iloc[-1]
                    code, resp = self.exec_client.close({
                        "trade_id": t["id"], "price": float(last["close"]), "reason": "TIME_EXIT",
                    })
                    if code == 200 and resp.get("ok"):
                        summary["time_exits"] += 1
                    else:
                        summary["errors"].append(f"{sid}: time exit failed: {resp.get('reason') or code}")
        except Exception as exc:
            summary["errors"].append(f"time exit step failed: {exc}")

        # 6) Outcomes sync (closed trades -> TradeOutcome; append-only)
        try:
            all_trades = self.exec_client.get_trades()
            for t in all_trades:
                status = str(t.get("status") or "").upper()
                cid = str(t.get("client_order_id") or "")
                tid = int(t.get("id") or 0)
                if status == "CLOSED":
                    if storage.get_trade_outcome_by_trade(tid) is None:
                        dec = storage.get_decision_record(cid) if cid else None
                        if dec is None and cid:
                            summary["warnings"].append(f"closed trade {tid} has no decision record")
                        outcome = outcome_from_execution_trade(t, dec, mode=self.source_label)
                        if storage.save_trade_outcome(outcome):
                            summary["outcomes_new"] += 1
                    if cid:
                        dec = storage.get_decision_record(cid)
                        if dec is not None and dec.get("execution_status") != "CLOSED":
                            storage.update_decision_execution(cid, "CLOSED", trade_id=tid)
                elif cid and status in ("OPEN", "UNKNOWN"):
                    dec = storage.get_decision_record(cid)
                    if dec is not None and dec.get("execution_status") not in ("CLOSED", status):
                        storage.update_decision_execution(cid, status, trade_id=tid)
        except Exception as exc:
            summary["errors"].append(f"outcome sync failed: {exc}")

        # 7) Equity snapshot for the continuous Paper Equity chart.
        try:
            state_end = self.exec_client.get_state()
            trades_end = self.exec_client.get_trades()
            self._record_equity(now_ts, snapshots, trades_end, state_end, summary)
        except Exception as exc:
            summary["warnings"].append(f"Equity snapshot skipped: {exc}")

        return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _sleep_seconds(runner: TradingRunner) -> float:
    now = runner.now_fn()
    waits: list[float] = []
    for s in runner.streams:
        try:
            snap = runner.snapshot_fetcher(s["symbol"], s["timeframe"])
            if snap.as_of is not None:
                nxt = snap.as_of + pd.Timedelta(seconds=2 * snap.bar_seconds) + pd.Timedelta(seconds=5)
                waits.append(max(1.0, (nxt - now).total_seconds()))
        except Exception:
            continue
    if not waits:
        return 30.0
    return float(min(60.0, max(1.0, min(waits))))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VPOFA Trading Runner (paper/testnet only, no live orders)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run one cycle and exit (default).")
    mode.add_argument("--loop", action="store_true", help="Run continuously on bar closes.")
    ap.add_argument("--source", choices=["auto", "ccxt", "frozen", "processed"], default="auto")
    ap.add_argument("--streams", default=None, help="CSV of SYMBOL:TIMEFRAME, e.g. BTC/USDT:1h,ETH/USDT:4h")
    ap.add_argument("--frozen-dir", default=str(DEFAULT_FROZEN_DIR))
    ap.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    ap.add_argument("--exec-url", default=None)
    ap.add_argument("--exec-token", default=None)
    ap.add_argument("--min-confidence", type=float, default=0.45)
    ap.add_argument("--risk-pct", type=float, default=None, help="Risk per trade (%% of stream capital)")
    ap.add_argument("--capital", type=float, default=10000.0, help="Total paper capital across streams")
    ap.add_argument("--min-reward-cost-ratio", type=float, default=None)
    ap.add_argument("--vp-window", type=int, default=200)
    ap.add_argument("--vp-bins", type=int, default=80)
    ap.add_argument("--freshness-grace", type=float, default=60.0)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    streams = parse_streams(args.streams)
    fetcher = make_snapshot_fetcher(
        args.source, limit=1000, frozen_dir=args.frozen_dir, processed_dir=args.processed_dir,
    )
    risk = StrategyRiskConfig()
    if args.risk_pct is not None:
        risk.risk_per_trade_pct = float(args.risk_pct)
    if args.min_reward_cost_ratio is not None:
        risk.min_reward_cost_ratio = float(args.min_reward_cost_ratio)
    client = HttpExecutionClient(base_url=args.exec_url, token=args.exec_token)
    runner = TradingRunner(
        streams=streams, snapshot_fetcher=fetcher, source=args.source,
        execution_client=client, min_confidence=args.min_confidence, risk=risk,
        total_capital=args.capital, vp_window=args.vp_window, vp_bins=args.vp_bins,
        freshness_grace_seconds=args.freshness_grace,
    )

    if not args.loop:
        summary = runner.run_cycle(force=True)
        print(json.dumps(summary, indent=2, default=str))
        return 1 if summary.get("fatal") else 0
    log.info("Trading Runner loop started for %d stream(s). Ctrl+C to stop.", len(runner.streams))
    try:
        while True:
            try:
                summary = runner.run_cycle()
                print(json.dumps(summary, default=str), flush=True)
                if summary.get("fatal"):
                    log.warning("Cycle skipped: %s", "; ".join(summary.get("errors") or []))
            except Exception:
                log.exception("Cycle failed; no order was sent")
            time.sleep(_sleep_seconds(runner))
    except KeyboardInterrupt:
        log.info("Trading Runner stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
