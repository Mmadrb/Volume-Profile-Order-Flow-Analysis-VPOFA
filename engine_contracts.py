"""Engine data contracts for VPOFA (v4.5).

This module holds the agreed message shapes between the Data Engine, the
ML Engine, the Trading Engine, the Execution Service and the Learning
Engine. See ENGINE_CONTRACT.md, ARCHITECTURE_DECISIONS.md and
DATA_API_CONTRACTS.md.

Only envelopes and pure builders live here. No order is placed here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

import data_layer as dl
from data_layer import (
    OHLCV_COLUMNS, DataQualityReport, dataset_version, prepare_ohlcv,
    timeframe_minutes, validate_ohlcv,
)

SCHEMA_VERSION = "1.0"
RULES_VERSION = "vp-rules-v1"
POLICY_VERSION = "regime-permissions-v1"
RISK_CONFIG_VERSION = "risk-v1"
FEATURE_SET_VERSION = "regime-features-v1"

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_FROZEN_DIR = PROJECT_DIR / "data" / "binance" / "frozen" / "um"
DEFAULT_PROCESSED_DIR = PROJECT_DIR / "data" / "processed" / "binance"

DEFAULT_RULE_MODEL: dict[str, Any] = {
    "model_id": "regime-rule-v1",
    "model_type": "rule",
    "model_version": "1.0",
    "artifact_sha256": "",
    "trained_until": None,
    "feature_set_version": FEATURE_SET_VERSION,
}

# First paper run: four streams (ADR-006).
PAPER_STREAMS: list[dict[str, str]] = [
    {"stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h"},
    {"stream": "BTC/USDT:4h", "symbol": "BTC/USDT", "timeframe": "4h"},
    {"stream": "ETH/USDT:1h", "symbol": "ETH/USDT", "timeframe": "1h"},
    {"stream": "ETH/USDT:4h", "symbol": "ETH/USDT", "timeframe": "4h"},
]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def iso_utc(ts: Any) -> Optional[str]:
    """ISO-8601 UTC string for a timestamp, or None."""
    if ts is None:
        return None
    if isinstance(ts, str):
        t = pd.Timestamp(ts)
    else:
        t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.isoformat()


def parse_utc(value: Any) -> Optional[pd.Timestamp]:
    if value is None or value == "":
        return None
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def is_admin_role(role: str) -> bool:
    """Admin rights for approvals: owner account or role 'admin' (ADR-005)."""
    return str(role or "").strip().lower() in ("admin", "owner")


def stream_of(symbol: str, timeframe: str) -> str:
    return f"{normalize_symbol(symbol)}:{timeframe}"


def normalize_symbol(symbol: str) -> str:
    """'BTCUSDT' or 'BTC/USDT:USDT' -> 'BTC/USDT'."""
    s = str(symbol or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[0]
    if "/" not in s and s.endswith("USDT") and len(s) > 4:
        s = s[:-4] + "/USDT"
    return s


def safe_symbol(symbol: str) -> str:
    return normalize_symbol(symbol).replace("/", "").replace(":", "").upper()


DEFAULT_MARKET_TYPE = "swap"  # Binance USDT-M perpetual, same market as the frozen data


def ccxt_symbol(symbol: str, market_type: str = DEFAULT_MARKET_TYPE) -> str:
    """Canonical 'BTC/USDT' -> CCXT symbol for the chosen market.

    USDT-M perpetual (swap/future) is 'BTC/USDT:USDT'. Spot is 'BTC/USDT'.
    """
    sym = normalize_symbol(symbol)
    mt = str(market_type or DEFAULT_MARKET_TYPE).strip().lower()
    if mt in ("swap", "future", "perp", "perpetual") and "/" in sym:
        base, quote = sym.split("/", 1)
        if base and quote:
            return f"{base}/{quote}:{quote}"
    return sym


def json_safe(obj: Any) -> Any:
    """Convert numpy / pandas values to JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return iso_utc(obj)
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return json_safe(obj.item())
        except Exception:
            pass
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_event(outcome: dict[str, Any], event: str, detail: str = "") -> None:
    """Append to the outcome timeline (append-only audit)."""
    outcome.setdefault("timeline", []).append({
        "event": event, "detail": detail, "at": iso_utc(utc_now()),
    })


# ─────────────────────────────────────────────────────────────────────────────
# MESSAGE 1: MARKET SNAPSHOT (Data Engine -> ML + Trading)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MarketSnapshot:
    snapshot_id: str
    symbol: str
    timeframe: str
    exchange: str
    source: str
    as_of: Optional[pd.Timestamp]
    fetched_at: str
    bars: pd.DataFrame
    data_version: str
    quality: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)
    bar_seconds: int = 3600
    schema_version: str = SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return bool(self.quality.get("ok", False)) and self.bars is not None and len(self.bars) > 0

    @property
    def bar_close(self) -> Optional[pd.Timestamp]:
        return None if self.as_of is None else self.as_of + pd.Timedelta(seconds=self.bar_seconds)

    @property
    def errors(self) -> list[str]:
        return list(self.quality.get("errors") or [])

    def is_stale(self, now: Optional[pd.Timestamp] = None,
                 grace_seconds: float = 60.0) -> bool:
        """True when the last closed bar is too old for a live cycle."""
        if self.as_of is None:
            return True
        t = parse_utc(now) if now is not None else utc_now()
        deadline = self.as_of + pd.Timedelta(seconds=2 * self.bar_seconds + grace_seconds)
        return bool(t > deadline)

    def age_seconds(self, now: Optional[pd.Timestamp] = None) -> float:
        if self.as_of is None:
            return float("inf")
        t = parse_utc(now) if now is not None else utc_now()
        return float((t - self.as_of).total_seconds())

    def to_dict(self, include_bars: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "exchange": self.exchange,
            "source": self.source,
            "as_of": iso_utc(self.as_of),
            "fetched_at": self.fetched_at,
            "data_version": self.data_version,
            "quality": json_safe(self.quality),
            "provenance": dict(self.provenance),
            "bar_seconds": int(self.bar_seconds),
            "ok": self.ok,
            "rows": int(len(self.bars)) if self.bars is not None else 0,
        }
        if include_bars and self.bars is not None:
            d["bars"] = json_safe(self.bars.reset_index().to_dict(orient="records"))
        return d


def _read_frozen_raw(path: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    """Read a frozen Binance CSV (<SYMBOL>-<tf>.csv) without transforming it."""
    df = pd.read_csv(path)
    if "open_time" in df.columns:
        ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    elif "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True)
    else:
        ts = pd.to_datetime(df.iloc[:, 0], utc=True)
    df = df.drop(columns=[c for c in ("open_time", "close_time", "timestamp") if c in df.columns])
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    keep = [c for c in (*OHLCV_COLUMNS, "taker_buy_volume") if c in df.columns]
    return df[keep]


def _read_processed_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    keep = [c for c in (*OHLCV_COLUMNS, "taker_buy_volume") if c in df.columns]
    return df[keep]


def fetch_market_snapshot(
    symbol: str,
    timeframe: str,
    *,
    source: str = "auto",
    limit: int = 600,
    frozen_dir: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    gateway: Any = None,
    now: Optional[pd.Timestamp] = None,
) -> MarketSnapshot:
    """Build one MarketSnapshot from processed, frozen or CCXT data.

    No silent repair: invalid data returns a snapshot with ok == False.
    """
    sym = normalize_symbol(symbol)
    now_ts = parse_utc(now) if now is not None else utc_now()
    fdir = Path(frozen_dir) if frozen_dir is not None else DEFAULT_FROZEN_DIR
    pdir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    frozen_path = fdir / f"{safe_symbol(sym)}-{timeframe}.csv"
    processed_path = pdir / f"{safe_symbol(sym)}-{timeframe}.csv"
    bar_seconds = int(timeframe_minutes(timeframe) * 60)

    src = str(source or "auto").lower()
    if src == "auto":
        src = "processed" if processed_path.exists() else ("frozen" if frozen_path.exists() else "ccxt")
    if src not in ("processed", "frozen", "ccxt"):
        raise ValueError(f"Unknown snapshot source: {source!r}")

    source_label = ""
    raw: Optional[pd.DataFrame] = None
    errors: list[str] = []
    if src in ("processed", "frozen"):
        path = processed_path if src == "processed" else frozen_path
        if not path.exists():
            errors.append(f"No {src} data file at {path}")
        else:
            source_label = f"{src}:{path.name}"
            try:
                raw = _read_processed_raw(path) if src == "processed" else _read_frozen_raw(path, sym, timeframe)
            except Exception as exc:
                errors.append(f"Could not read {path}: {exc}")
    else:
        source_label = f"ccxt:{getattr(gateway, 'exchange_name', 'binance') if gateway is not None else 'binance'}"
        try:
            if gateway is None:
                from exchange_gateway import ExchangeGateway
                gateway = ExchangeGateway(stage="read_only")
            raw = gateway.fetch_ohlcv(sym, timeframe, limit=int(limit))
        except Exception as exc:
            errors.append(f"Exchange fetch failed: {exc}")

    empty_bars = pd.DataFrame(columns=list(OHLCV_COLUMNS))
    if raw is None or len(raw) == 0:
        rep = DataQualityReport(symbol=sym, timeframe=timeframe, rows=0, errors=errors or ["Data is empty."], ok=False)
        quality = rep.to_dict()
        quality["prepared_rows"] = 0
        return MarketSnapshot(
            snapshot_id=f"{sym}:{timeframe}:na:none", symbol=sym, timeframe=timeframe,
            exchange="binance", source=source_label, as_of=None,
            fetched_at=iso_utc(now_ts), bars=empty_bars, data_version="",
            quality=quality, provenance={}, bar_seconds=bar_seconds,
        )

    rep = validate_ohlcv(raw, timeframe, sym, now=now_ts)
    if errors:
        rep.errors.extend(errors)
        rep.ok = False
    closed_raw = raw
    if rep.checks.get("incomplete_last_bar"):
        closed_raw = raw.iloc[:-1]
    prepared = prepare_ohlcv(closed_raw, timeframe)
    quality = rep.to_dict()
    quality["prepared_rows"] = int(len(prepared))
    as_of = prepared.index[-1] if len(prepared) else None
    data_version = dataset_version(prepared, timeframe, sym) if len(prepared) else ""
    short = data_version.rsplit("-", 1)[-1][:12] if data_version else "none"
    snapshot_id = f"{sym}:{timeframe}:{iso_utc(as_of) if as_of is not None else 'na'}:{short}"
    return MarketSnapshot(
        snapshot_id=snapshot_id, symbol=sym, timeframe=timeframe,
        exchange="binance", source=source_label, as_of=as_of,
        fetched_at=iso_utc(now_ts), bars=prepared, data_version=data_version,
        quality=quality, provenance=dict(prepared.attrs.get("provenance", {})),
        bar_seconds=bar_seconds,
    )


def make_snapshot_fetcher(
    source: str = "auto",
    *,
    limit: int = 600,
    frozen_dir: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    gateway: Any = None,
    now_fn: Optional[Callable[[], pd.Timestamp]] = None,
) -> Callable[[str, str], MarketSnapshot]:
    def _fetch(symbol: str, timeframe: str) -> MarketSnapshot:
        now = now_fn() if now_fn is not None else None
        return fetch_market_snapshot(
            symbol, timeframe, source=source, limit=limit, frozen_dir=frozen_dir,
            processed_dir=processed_dir, gateway=gateway, now=now,
        )
    return _fetch


# ─────────────────────────────────────────────────────────────────────────────
# MESSAGE 2: REGIME CONTEXT (ML Engine -> Trading Engine)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeContext:
    regime_id: str
    symbol: str
    timeframe: str
    as_of: str
    valid_until: str
    regime: str
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    uncertain: bool = False
    reasons: list[str] = field(default_factory=list)
    previous_regime: Optional[str] = None
    transition: bool = False
    model_id: str = "regime-rule-v1"
    model_type: str = "rule"
    model_version: str = "1.0"
    artifact_sha256: str = ""
    trained_until: Optional[str] = None
    feature_set_version: str = FEATURE_SET_VERSION
    snapshot_id: str = ""
    data_version: str = ""
    schema_version: str = SCHEMA_VERSION

    def is_expired(self, now: Optional[pd.Timestamp] = None) -> bool:
        t = parse_utc(now) if now is not None else utc_now()
        vu = parse_utc(self.valid_until)
        return bool(vu is not None and t > vu)

    def is_valid(self, now: Optional[pd.Timestamp] = None) -> bool:
        if self.uncertain or self.regime == "UNCERTAIN":
            return False
        return not self.is_expired(now)

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RegimeContext":
        names = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_storage_row(self) -> dict[str, Any]:
        return {
            "regime_id": self.regime_id,
            "stream": stream_of(self.symbol, self.timeframe),
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "as_of": self.as_of,
            "regime": self.regime,
            "confidence": float(self.confidence),
            "uncertain": 1 if self.uncertain else 0,
            "model_id": self.model_id,
            "model_type": self.model_type,
            "model_version": self.model_version,
            "data_version": self.data_version,
            "context_json": json.dumps(self.to_dict()),
        }


def build_regime_context(
    *,
    symbol: str,
    timeframe: str,
    as_of: pd.Timestamp,
    bar_seconds: int,
    regime: str,
    probabilities: dict[str, float],
    confidence: float,
    uncertain: bool,
    reasons: list[str],
    previous_regime: Optional[str] = None,
    transition: bool = False,
    model_meta: Optional[dict[str, Any]] = None,
    snapshot_id: str = "",
    data_version: str = "",
) -> RegimeContext:
    meta = dict(DEFAULT_RULE_MODEL)
    if model_meta:
        meta.update({k: v for k, v in model_meta.items() if v is not None})
    as_of_iso = iso_utc(as_of)
    valid_until = iso_utc(pd.Timestamp(as_of) + pd.Timedelta(seconds=2 * int(bar_seconds)))
    stream = stream_of(symbol, timeframe)
    compact = pd.Timestamp(as_of).strftime("%Y%m%dT%H%M%SZ")
    rid = "reg_" + hashlib.sha256(
        f"{stream}|{as_of_iso}|{meta.get('model_id')}|{meta.get('model_version')}|{snapshot_id}".encode()
    ).hexdigest()[:8]
    regime_id = f"{rid}_{stream.replace('/', '-').replace(':', '_')}_{compact}"
    return RegimeContext(
        regime_id=regime_id, symbol=normalize_symbol(symbol), timeframe=timeframe,
        as_of=as_of_iso, valid_until=valid_until, regime=regime,
        probabilities={k: float(v) for k, v in probabilities.items()},
        confidence=float(confidence), uncertain=bool(uncertain), reasons=list(reasons),
        previous_regime=previous_regime, transition=bool(transition),
        model_id=str(meta.get("model_id") or "regime-rule-v1"),
        model_type=str(meta.get("model_type") or "rule"),
        model_version=str(meta.get("model_version") or "1.0"),
        artifact_sha256=str(meta.get("artifact_sha256") or ""),
        trained_until=meta.get("trained_until"),
        feature_set_version=str(meta.get("feature_set_version") or FEATURE_SET_VERSION),
        snapshot_id=snapshot_id, data_version=data_version,
    )


def uncertain_regime_context(
    snapshot: Optional[MarketSnapshot],
    reasons: list[str],
    *,
    symbol: str = "",
    timeframe: str = "",
    now: Optional[pd.Timestamp] = None,
    model_meta: Optional[dict[str, Any]] = None,
    min_confidence: float = 0.45,
) -> RegimeContext:
    """Fail-closed context: UNCERTAIN, all probability mass on UNCERTAIN."""
    sym = snapshot.symbol if snapshot is not None else normalize_symbol(symbol)
    tf = snapshot.timeframe if snapshot is not None else timeframe
    as_of = snapshot.as_of if snapshot is not None and snapshot.as_of is not None else (
        parse_utc(now) if now is not None else utc_now()
    )
    bar_seconds = snapshot.bar_seconds if snapshot is not None else int(timeframe_minutes(tf) * 60)
    probs = {r: 0.0 for r in (
        "TRENDING_UP", "TRENDING_DOWN", "RANGING", "HIGH_VOLATILITY", "UNCERTAIN",
    )}
    probs["UNCERTAIN"] = 1.0
    rs = list(reasons) + [f"No valid regime: uncertain. Minimum confidence is {min_confidence:.2f}."]
    return build_regime_context(
        symbol=sym, timeframe=tf, as_of=as_of, bar_seconds=bar_seconds,
        regime="UNCERTAIN", probabilities=probs, confidence=1.0, uncertain=True,
        reasons=rs, previous_regime=None, transition=False, model_meta=model_meta,
        snapshot_id=snapshot.snapshot_id if snapshot is not None else "",
        data_version=snapshot.data_version if snapshot is not None else "",
    )


# ─────────────────────────────────────────────────────────────────────────────
# MESSAGE 3/4: DECISION RECORD AND TRADE OUTCOME
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DecisionRecord:
    decision_id: str
    stream: str
    symbol: str
    timeframe: str
    bar_open_ts: str
    action: str                          # LONG | SHORT | NO_TRADE (Trading action)
    execution_status: str = "NO_TRADE"   # NO_TRADE | PENDING_NEXT_BAR | FILLED | OPEN | CLOSED | REJECTED | CANCELLED_GAP | CANCELLED_POSITION
    trade_id: Optional[int] = None
    entry: float = 0.0
    stop: float = 0.0
    take_profit: float = 0.0
    qty: float = 0.0
    notional: float = 0.0
    risk_amount: float = 0.0
    time_exit_bars: int = 10
    regime_id: str = ""
    regime: str = "UNCERTAIN"
    regime_confidence: float = 0.0
    model_id: str = ""
    model_version: str = ""
    snapshot_id: str = ""
    data_version: str = ""
    rules_version: str = RULES_VERSION
    policy_version: str = POLICY_VERSION
    reasons: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    def to_storage_row(self) -> dict[str, Any]:
        d = self.to_dict()
        return {
            "decision_id": self.decision_id,
            "created_at": self.created_at or iso_utc(utc_now()),
            "stream": self.stream,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_open_ts": self.bar_open_ts,
            "action": self.action,
            "execution_status": self.execution_status,
            "trade_id": self.trade_id,
            "entry": float(self.entry),
            "stop": float(self.stop),
            "take_profit": float(self.take_profit),
            "qty": float(self.qty),
            "notional": float(self.notional),
            "risk_amount": float(self.risk_amount),
            "regime_id": self.regime_id,
            "regime": self.regime,
            "regime_confidence": float(self.regime_confidence),
            "reasons_json": json.dumps(d.get("reasons") or []),
            "payload_json": json.dumps(d),
        }


@dataclass
class TradeOutcome:
    outcome_id: str
    trade_id: int
    decision_id: str
    stream: str
    symbol: str
    timeframe: str
    side: str
    qty: float
    entry_ts: str
    entry_price: float
    exit_ts: str
    exit_price: float
    exit_reason: str
    gross_pnl: float
    fees: float
    slippage_cost: float
    funding: float
    net_pnl: float
    r_multiple: Optional[float]
    holding_bars: int
    regime_id: str = ""
    regime: str = ""
    regime_confidence: float = 0.0
    model_id: str = ""
    model_version: str = ""
    snapshot_id: str = ""
    data_version: str = ""
    rules_version: str = ""
    mode: str = "paper"
    created_at: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    def to_storage_row(self) -> dict[str, Any]:
        d = self.to_dict()
        return {
            "outcome_id": self.outcome_id,
            "created_at": self.created_at or iso_utc(utc_now()),
            "trade_id": int(self.trade_id),
            "decision_id": self.decision_id,
            "stream": self.stream,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "side": self.side,
            "qty": float(self.qty),
            "entry_ts": self.entry_ts,
            "entry_price": float(self.entry_price),
            "exit_ts": self.exit_ts,
            "exit_price": float(self.exit_price),
            "exit_reason": self.exit_reason,
            "gross_pnl": float(self.gross_pnl),
            "fees": float(self.fees),
            "slippage_cost": float(self.slippage_cost),
            "funding": float(self.funding),
            "net_pnl": float(self.net_pnl),
            "r_multiple": self.r_multiple,
            "holding_bars": int(self.holding_bars),
            "regime_id": self.regime_id,
            "regime": self.regime,
            "regime_confidence": float(self.regime_confidence),
            "model_id": self.model_id,
            "model_version": self.model_version,
            "snapshot_id": self.snapshot_id,
            "data_version": self.data_version,
            "rules_version": self.rules_version,
            "mode": self.mode,
            "payload_json": json.dumps(d),
        }


_EXIT_REASON_MAP = {
    "SL": "stop", "STOP_LOSS": "stop",
    "TP": "take_profit", "TAKE_PROFIT": "take_profit",
    "TIME_EXIT": "time_exit",
    "MANUAL": "manual",
    "KILL": "kill_switch", "KILL_SWITCH": "kill_switch",
    "RISK_HALT": "risk_halt",
    "SIGNAL_EXIT": "signal_exit",
}


def _parse_exec_time(value: Any) -> Optional[pd.Timestamp]:
    """Execution Service timestamps look like '2026-12-27 10:00:00 UTC'."""
    if value is None or value == "":
        return None
    text = str(value).replace(" UTC", "+00:00")
    try:
        t = pd.Timestamp(text)
    except Exception:
        return None
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def outcome_from_execution_trade(
    trade: dict[str, Any],
    decision: Optional[dict[str, Any]],
    *,
    mode: str = "paper",
    created_at: Optional[str] = None,
    decision_bar_ts: Optional[str] = None,
) -> TradeOutcome:
    """Map one CLOSED Execution Service trade to a TradeOutcome.

    ``decision`` is a decision_records row (with parsed payload) or None for
    a manual trade without a recorded decision.
    """
    dec_payload = {}
    if decision:
        try:
            raw = decision.get("payload_json")
            dec_payload = json.loads(raw) if isinstance(raw, str) and raw else \
                (decision.get("payload") if isinstance(decision.get("payload"), dict) else {})
        except (TypeError, json.JSONDecodeError):
            dec_payload = {}
    symbol = normalize_symbol(trade.get("symbol", ""))
    stream = str(trade.get("stream") or (decision or {}).get("stream") or "")
    timeframe = str((decision or {}).get("timeframe") or dec_payload.get("timeframe") or "")
    if not timeframe and ":" in stream:
        timeframe = stream.rsplit(":", 1)[-1]
    if not stream:
        stream = stream_of(symbol, timeframe) if timeframe else symbol

    qty = float(trade.get("qty") or trade.get("fill_qty") or 0.0)
    entry = float(trade.get("entry") or 0.0)
    exit_price = float(trade.get("exit_price") or 0.0)
    net = float(trade.get("pnl") or 0.0)
    fees = float(trade.get("fee") or 0.0)
    gross = net + fees
    planned = trade.get("planned_price")
    slippage_cost = abs(entry - float(planned)) * qty if planned is not None else 0.0
    risk_amount = float((decision or {}).get("risk_amount") or dec_payload.get("risk_amount") or 0.0)
    r_multiple = (net / risk_amount) if risk_amount > 0 else None
    entry_t = _parse_exec_time(trade.get("opened_at"))
    exit_t = _parse_exec_time(trade.get("closed_at"))
    holding = 0
    if entry_t is not None and exit_t is not None and timeframe:
        try:
            step = timeframe_minutes(timeframe) * 60
            holding = max(0, int((exit_t - entry_t).total_seconds() // step))
        except Exception:
            holding = 0
    raw_reason = str(trade.get("exit_reason") or "").upper()
    exit_reason = _EXIT_REASON_MAP.get(raw_reason, raw_reason.lower() or "unknown")
    side_raw = str(trade.get("side") or "").upper()
    side = (dec_payload.get("action") or ("LONG" if side_raw == "BUY" else "SHORT"))
    if side not in ("LONG", "SHORT"):
        side = "LONG" if side_raw == "BUY" else "SHORT"
    trade_id = int(trade.get("id") or 0)
    outcome_id = "out_" + hashlib.sha256(f"{trade_id}|{mode}|{stream}".encode()).hexdigest()[:16]
    decision_id = str(trade.get("client_order_id") or (decision or {}).get("decision_id") or "")
    created = created_at or iso_utc(utc_now())
    payload = {
        "schema_version": SCHEMA_VERSION,
        "trade": json_safe(trade),
        "decision": json_safe(dec_payload) if dec_payload else None,
        "entry_plan_vs_fill": {
            "planned_entry": None if planned is None else float(planned),
            "fill_entry": entry,
            "slippage_cost": round(float(slippage_cost), 8),
        },
        "exit_fee_note": "Paper service charges entry and exit fees; no exit slippage; no funding.",
        "decision_bar_ts": decision_bar_ts or (decision or {}).get("bar_open_ts"),
        "timeline": [{"event": "outcome_recorded", "detail": f"exit={exit_reason} net={net:.6f}", "at": created}],
    }
    return TradeOutcome(
        outcome_id=outcome_id, trade_id=trade_id, decision_id=decision_id,
        stream=stream, symbol=symbol, timeframe=timeframe, side=side, qty=qty,
        entry_ts=iso_utc(entry_t) or str(trade.get("opened_at") or ""),
        entry_price=entry,
        exit_ts=iso_utc(exit_t) or str(trade.get("closed_at") or ""),
        exit_price=exit_price, exit_reason=exit_reason,
        gross_pnl=round(float(gross), 8), fees=round(float(fees), 8),
        slippage_cost=round(float(slippage_cost), 8), funding=0.0,
        net_pnl=round(float(net), 8),
        r_multiple=None if r_multiple is None else round(float(r_multiple), 6),
        holding_bars=int(holding),
        regime_id=str((decision or {}).get("regime_id") or ""),
        regime=str((decision or {}).get("regime") or ""),
        regime_confidence=float((decision or {}).get("regime_confidence") or 0.0),
        model_id=str(dec_payload.get("model_id") or ""),
        model_version=str(dec_payload.get("model_version") or ""),
        snapshot_id=str(dec_payload.get("snapshot_id") or ""),
        data_version=str(dec_payload.get("data_version") or ""),
        rules_version=str(dec_payload.get("rules_version") or (decision or {}).get("rules_version") or ""),
        mode=mode, created_at=created, payload=payload,
    )
