"""VPOFA execution service (v4.3.2) — paper and testnet only.

A separate process with its own SQLite database. The dashboard never places
orders directly; it can call this service over HTTP.

Safety rules:
  - There is NO live-money mode. Modes: "paper" (default) and "testnet".
  - Testnet needs VPOFA_EXEC_APPROVE_TESTNET=YES and sandbox API keys.
  - Every order must have a stop-loss on the correct side of the entry.
  - Hard limits (env vars, safe defaults):
      VPOFA_EXEC_MAX_RISK_USD         max loss if stop is hit   (50)
      VPOFA_EXEC_MAX_POSITION_USD     max notional per position (500)
      VPOFA_EXEC_MAX_OPEN_POSITIONS   max open positions        (1)
      VPOFA_EXEC_MAX_DAILY_LOSS_USD   stop opening after loss   (100)
      VPOFA_EXEC_MAX_DEVIATION_PCT    price vs reference check  (1.0)
      VPOFA_EXEC_MAX_ORDERS_PER_MIN   order rate limit          (6)
      VPOFA_EXEC_SYMBOLS              allowed symbols (BTC/USDT,ETH/USDT)
      VPOFA_EXEC_START_EQUITY         starting equity           (10000)
      VPOFA_EXEC_FEE_PCT              fee per side              (0.001)
  - Kill switch: POST /kill stops all new orders. POST /unlock needs
    VPOFA_EXEC_ADMIN_TOKEN.
  - v4.3.1 order states: PENDING -> OPEN -> CLOSED; PENDING -> FAILED /
    CANCELLED / UNKNOWN. A PENDING row is inserted with BEGIN IMMEDIATE
    before the exchange call. PENDING and UNKNOWN rows hold the slot.
  - Testnet entries place a reduce-only STOP_MARKET and a reduce-only
    TAKE_PROFIT_MARKET order (Binance USDⓈ-M testnet parameters:
    newClientOrderId, stopPrice, reduceOnly). If the stop fails, the
    position is closed at once and the kill switch is set.
  - Paper fills use reference price +/- VPOFA_EXEC_SLIPPAGE_BPS (default 5).
    Risk and size checks use the estimated fill, not the requested price.
  - GET/POST /reconcile compares PENDING/OPEN rows with the exchange; it
    runs at service start and, on testnet, every VPOFA_EXEC_RECONCILE_SEC
    seconds (30). GET /metrics gives order, reject, duplicate and reconcile
    counts.
  - v4.3.2 testnet exits: /close and /kill close_all close the position on the
    exchange first. If that is not confirmed, the trade stays OPEN, its stop
    stays in place and the reply has ok=false.
  - Auth: header X-Auth-Token = VPOFA_EXEC_TOKEN. If the env var is not set,
    a random token is created in data/execution_token.txt (mode 600).

Run:
  .venv/bin/python "VPOFA v4.0/execution_service.py"
  (listens on 127.0.0.1:8787 by default; set VPOFA_EXEC_HOST / VPOFA_EXEC_PORT)

HTTP API (JSON):
  GET  /health
  GET  /state
  GET  /trades
  GET  /audit
  POST /orders   {symbol, side: BUY|SELL, price, stop, take_profit?, reference_price?, source?,
                  qty?, risk_fraction?, client_order_id?}
                 risk_fraction in (0, 1] scales max risk per trade.
                 client_order_id is a persistent idempotency key: a repeat
                 request with the same key returns the existing trade and
                 does not open a new order (survives restarts).
  POST /mark     {prices: {"BTC/USDT": 101.2}}   paper: checks SL/TP; testnet: reconcile
  POST /close    {trade_id, price}   price is for paper mode only
  POST /kill     {close_all?: true}   ok=false: a position may still be open, see errors
  POST /unlock   header X-Admin-Token
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("vpofa.execution")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TS_FORMAT = "%Y-%m-%d %H:%M:%S UTC"

# v4.3.2: exchange reply handling
DEAD_STATUSES = ("canceled", "cancelled", "rejected", "expired")
FILL_POLLS = 3
FILL_POLL_SECONDS = 0.3
NOT_FOUND_GRACE_SECONDS = 60.0
CLOSE_FAILED_TEXT = "EMERGENCY CLOSE FAILED: check the exchange now. Kill switch set."


# ── CONFIG ───────────────────────────────────────────────────────────────────

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class Config:
    def __init__(self) -> None:
        mode = (os.environ.get("VPOFA_EXEC_MODE") or "paper").strip().lower()
        if mode not in ("paper", "testnet"):
            raise SystemExit("VPOFA_EXEC_MODE must be 'paper' or 'testnet'. Live trading is not supported.")
        self.mode = mode
        self.host = os.environ.get("VPOFA_EXEC_HOST", "127.0.0.1")
        self.port = _env_int("VPOFA_EXEC_PORT", 8787)
        self.db_path = os.environ.get("VPOFA_EXEC_DB") or str(DATA_DIR / "execution.db")
        self.token = os.environ.get("VPOFA_EXEC_TOKEN") or ""
        self.admin_token = os.environ.get("VPOFA_EXEC_ADMIN_TOKEN") or ""
        self.max_risk_usd = _env_float("VPOFA_EXEC_MAX_RISK_USD", 50.0)
        self.max_position_usd = _env_float("VPOFA_EXEC_MAX_POSITION_USD", 500.0)
        self.max_open_positions = _env_int("VPOFA_EXEC_MAX_OPEN_POSITIONS", 1)
        self.max_daily_loss_usd = _env_float("VPOFA_EXEC_MAX_DAILY_LOSS_USD", 100.0)
        self.max_deviation_pct = _env_float("VPOFA_EXEC_MAX_DEVIATION_PCT", 1.0)
        self.max_orders_per_min = _env_int("VPOFA_EXEC_MAX_ORDERS_PER_MIN", 6)
        symbols = os.environ.get("VPOFA_EXEC_SYMBOLS", "BTC/USDT,ETH/USDT")
        self.symbols = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        self.start_equity = _env_float("VPOFA_EXEC_START_EQUITY", 10000.0)
        self.fee_pct = _env_float("VPOFA_EXEC_FEE_PCT", 0.001)
        # v4.3.1 (C5): slippage estimate per side for paper fill and sizing buffer.
        self.slippage_bps = _env_float("VPOFA_EXEC_SLIPPAGE_BPS", 5.0)
        self.exchange_name = os.environ.get("VPOFA_EXCHANGE", "binanceusdm")
        # v4.3.2: testnet reconcile interval in seconds (0 = only at start and on request)
        self.reconcile_sec = _env_float("VPOFA_EXEC_RECONCILE_SEC", 30.0)
        self.api_key = os.environ.get("VPOFA_API_KEY", "")
        self.api_secret = os.environ.get("VPOFA_API_SECRET", "")
        self.testnet_approved = os.environ.get("VPOFA_EXEC_APPROVE_TESTNET", "") == "YES"

    def ensure_token(self) -> str:
        if self.token:
            return self.token
        token_file = DATA_DIR / "execution_token.txt"
        token_file.parent.mkdir(parents=True, exist_ok=True)
        if token_file.exists():
            self.token = token_file.read_text().strip()
        else:
            self.token = secrets.token_hex(32)
            token_file.write_text(self.token)
            try:
                token_file.chmod(0o600)
            except OSError:
                pass
        return self.token

    def limits(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "max_risk_usd": self.max_risk_usd,
            "max_position_usd": self.max_position_usd,
            "max_open_positions": self.max_open_positions,
            "max_daily_loss_usd": self.max_daily_loss_usd,
            "max_deviation_pct": self.max_deviation_pct,
            "max_orders_per_min": self.max_orders_per_min,
            "symbols": self.symbols,
            "fee_pct": self.fee_pct,
            "slippage_bps": self.slippage_bps,
        }


# ── STORE ────────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id     INTEGER PRIMARY KEY CHECK (id = 1),
    equity REAL NOT NULL,
    halted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    opened_at       TEXT NOT NULL,
    closed_at       TEXT,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    qty             REAL NOT NULL,
    entry           REAL,
    planned_price   REAL,
    stop            REAL NOT NULL,
    tp              REAL,
    status          TEXT NOT NULL DEFAULT 'PENDING',
    exit_price      REAL,
    exit_reason     TEXT,
    pnl             REAL,
    fee             REAL NOT NULL DEFAULT 0,
    source          TEXT,
    client_order_id TEXT,
    mode            TEXT NOT NULL,
    fill_qty        REAL,
    exchange_order_id TEXT,
    stop_order_id   TEXT,
    tp_order_id     TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    action   TEXT NOT NULL,
    detail   TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).strftime(TS_FORMAT)


def _age_seconds(ts: str) -> float:
    then = datetime.strptime(ts, TS_FORMAT).replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then).total_seconds()


class Store:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        Path(cfg.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            self._migrate_trades(conn)
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_client_order_id "
                "ON trades(client_order_id) "
                "WHERE client_order_id IS NOT NULL AND client_order_id != ''"
            )
            row = conn.execute("SELECT id FROM account WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO account (id, equity, halted) VALUES (1, ?, 0)",
                    (cfg.start_equity,),
                )

    def _migrate_trades(self, conn: sqlite3.Connection) -> None:
        """Add v4.3/v4.3.1 columns to old databases. Rebuild when entry is NOT NULL."""
        info = conn.execute("PRAGMA table_info(trades)").fetchall()
        cols = {r["name"]: r for r in info}
        new_cols = ("planned_price", "fill_qty", "exchange_order_id", "stop_order_id", "tp_order_id")
        entry_notnull = bool(cols.get("entry") and cols["entry"]["notnull"])
        missing = [c for c in new_cols if c not in cols]
        if not missing and not entry_notnull and "client_order_id" in cols:
            return
        old_cols = [
            "id", "opened_at", "closed_at", "symbol", "side", "qty", "entry", "stop", "tp",
            "status", "exit_price", "exit_reason", "pnl", "fee", "source", "client_order_id", "mode",
        ]
        conn.execute("DROP TABLE IF EXISTS trades_v431")
        conn.execute(
            "CREATE TABLE trades_v431 ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, opened_at TEXT NOT NULL, closed_at TEXT, "
            "symbol TEXT NOT NULL, side TEXT NOT NULL, qty REAL NOT NULL, entry REAL, "
            "planned_price REAL, stop REAL NOT NULL, tp REAL, "
            "status TEXT NOT NULL DEFAULT 'PENDING', exit_price REAL, exit_reason TEXT, "
            "pnl REAL, fee REAL NOT NULL DEFAULT 0, source TEXT, client_order_id TEXT, "
            "mode TEXT NOT NULL, fill_qty REAL, exchange_order_id TEXT, "
            "stop_order_id TEXT, tp_order_id TEXT)"
        )
        have = [c for c in old_cols if c in cols]
        if have:
            conn.execute(
                f"INSERT INTO trades_v431 ({', '.join(have)}) SELECT {', '.join(have)} FROM trades"
            )
        conn.execute("DROP TABLE trades")
        conn.execute("ALTER TABLE trades_v431 RENAME TO trades")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cfg.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _conn_immediate(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cfg.db_path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def audit(self, action: str, detail: str = "") -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, action, detail) VALUES (?, ?, ?)",
                (_now(), action, str(detail)[:1000]),
            )

    def account(self) -> dict[str, Any]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT equity, halted FROM account WHERE id = 1").fetchone()
        return {"equity": float(row["equity"]), "halted": bool(row["halted"])}

    def set_halted(self, halted: bool) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE account SET halted = ? WHERE id = 1", (1 if halted else 0,))

    def open_trades(self) -> list[dict[str, Any]]:
        """Rows that hold a slot: OPEN, PENDING and UNKNOWN."""
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status IN ('OPEN', 'PENDING', 'UNKNOWN') ORDER BY id"
            ).fetchall()
        return [dict(r) for r in rows]

    def trades_with_status(self, *statuses: str) -> list[dict[str, Any]]:
        if not statuses:
            return []
        marks = ", ".join("?" for _ in statuses)
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM trades WHERE status IN ({marks}) ORDER BY id", statuses,
            ).fetchall()
        return [dict(r) for r in rows]

    def trade_by_id(self, trade_id: int) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM trades WHERE id = ?", (int(trade_id),)).fetchone()
        return dict(row) if row is not None else None

    def all_trades(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def audit_rows(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def daily_realized_pnl(self) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT pnl FROM trades WHERE status = 'CLOSED' AND closed_at LIKE ?",
                (today + "%",),
            ).fetchall()
        return float(sum(r["pnl"] or 0.0 for r in rows))

    def insert_trade(self, trade: dict[str, Any]) -> int:
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO trades (opened_at, symbol, side, qty, entry, planned_price, stop, tp, "
                "status, fee, source, client_order_id, mode, fill_qty) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?)",
                (_now(), trade["symbol"], trade["side"], trade["qty"], trade["entry"],
                 trade.get("planned_price"), trade["stop"], trade.get("tp"),
                 trade.get("fee", 0.0), trade.get("source", ""),
                 trade.get("client_order_id") or None, self.cfg.mode, trade.get("fill_qty")),
            )
            return int(cur.lastrowid)

    def reserve_order(self, trade: dict[str, Any], max_open: int, max_daily_loss_usd: float) -> int:
        """v4.3.1 (C6, C7): atomic reserve of a position slot.

        One ``BEGIN IMMEDIATE`` transaction: duplicate key check, open-position
        count (PENDING + OPEN + UNKNOWN), one position per symbol, daily loss
        limit, then insert the row with status PENDING. The exchange call
        happens only after this commit, so two requests cannot pass the cap
        at the same time and a crash leaves a PENDING row to reconcile.
        """
        cid = trade.get("client_order_id") or None
        symbol = trade["symbol"]
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            conn = self._conn_immediate()
            try:
                conn.execute("BEGIN IMMEDIATE")
                if cid:
                    row = conn.execute(
                        "SELECT * FROM trades WHERE client_order_id = ? LIMIT 1", (cid,),
                    ).fetchone()
                    if row is not None:
                        conn.execute("ROLLBACK")
                        raise DuplicateOrder(dict(row))
                rows = conn.execute(
                    "SELECT symbol FROM trades WHERE status IN ('OPEN', 'PENDING', 'UNKNOWN')"
                ).fetchall()
                if any(r["symbol"] == symbol for r in rows):
                    raise RiskError(f"An open position already exists for {symbol}.")
                if len(rows) >= max_open:
                    raise RiskError(f"Max open positions reached ({max_open}).")
                closed_today = conn.execute(
                    "SELECT pnl FROM trades WHERE status = 'CLOSED' AND closed_at LIKE ?",
                    (today + "%",),
                ).fetchall()
                daily = float(sum(r["pnl"] or 0.0 for r in closed_today))
                if daily <= -abs(max_daily_loss_usd):
                    raise RiskError(
                        f"Daily loss limit reached (realized ${daily:.2f}, "
                        f"limit ${max_daily_loss_usd:.2f})."
                    )
                cur = conn.execute(
                    "INSERT INTO trades (opened_at, symbol, side, qty, entry, planned_price, stop, tp, "
                    "status, fee, source, client_order_id, mode) "
                    "VALUES (?, ?, ?, ?, NULL, ?, ?, ?, 'PENDING', 0, ?, ?, ?)",
                    (_now(), symbol, trade["side"], float(trade["qty"]),
                     trade.get("planned_price"), float(trade["stop"]), trade.get("tp"),
                     trade.get("source", ""), cid, self.cfg.mode),
                )
                trade_id = int(cur.lastrowid)
                conn.execute("COMMIT")
                return trade_id
            except DuplicateOrder:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def mark_filled(
        self, trade_id: int, fill_price: float, fill_qty: float, fee: float,
        exchange_order_id: Optional[str] = None,
        stop_order_id: Optional[str] = None, tp_order_id: Optional[str] = None,
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE trades SET entry = ?, qty = ?, fill_qty = ?, fee = ?, status = 'OPEN', "
                "exchange_order_id = ?, stop_order_id = COALESCE(?, stop_order_id), "
                "tp_order_id = COALESCE(?, tp_order_id) WHERE id = ?",
                (float(fill_price), float(fill_qty), float(fill_qty), float(fee),
                 exchange_order_id, stop_order_id, tp_order_id, int(trade_id)),
            )

    def mark_status(self, trade_id: int, status: str, detail: str = "") -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE trades SET status = ? WHERE id = ?", (status, int(trade_id)))
            conn.execute(
                "INSERT INTO audit_log (ts, action, detail) VALUES (?, ?, ?)",
                (_now(), f"order_{status.lower()}", f"id={trade_id} {detail}"[:1000]),
            )

    def metrics(self) -> dict[str, Any]:
        """v4.3.1 (M7): order counts and audit-based rejects/duplicates/mismatches."""
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM trades GROUP BY status").fetchall()
            by_status = {r["status"]: int(r["n"]) for r in rows}
            acts = ["order_rejected", "order_duplicate", "reconcile_mismatch", "order_failed",
                    "order_error", "order_unknown"]
            audit = {a: 0 for a in acts}
            for a in acts:
                r = conn.execute("SELECT COUNT(*) AS n FROM audit_log WHERE action = ?", (a,)).fetchone()
                audit[a] = int(r["n"])
        return {
            "trades_total": sum(by_status.values()),
            "by_status": by_status,
            "orders": sum(by_status.values()),
            "rejects": audit["order_rejected"],
            "duplicates": audit["order_duplicate"],
            "reconcile_mismatches": audit["reconcile_mismatch"],
            "errors": audit["order_failed"] + audit["order_error"] + audit["order_unknown"],
        }

    def trade_by_client_order_id(self, client_order_id: str) -> Optional[dict[str, Any]]:
        """Return the trade stored for an idempotency key, or None."""
        if not client_order_id:
            return None
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM trades WHERE client_order_id = ? LIMIT 1",
                (client_order_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def close_trade(self, trade_id: int, exit_price: float, reason: str) -> dict[str, Any]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM trades WHERE id = ? AND status = 'OPEN'", (trade_id,)).fetchone()
            if row is None:
                raise ValueError("Open trade not found.")
            t = dict(row)
            if t["entry"] is None:
                raise ValueError("Trade has no fill price yet.")
            direction = 1.0 if t["side"] == "BUY" else -1.0
            gross = (exit_price - t["entry"]) * t["qty"] * direction
            exit_fee = exit_price * t["qty"] * self.cfg.fee_pct
            fee = float(t["fee"]) + exit_fee
            pnl = gross - fee
            conn.execute(
                "UPDATE trades SET status = 'CLOSED', closed_at = ?, exit_price = ?, "
                "exit_reason = ?, pnl = ?, fee = ? WHERE id = ?",
                (_now(), exit_price, reason, pnl, fee, trade_id),
            )
            conn.execute("UPDATE account SET equity = equity + ? WHERE id = 1", (pnl,))
        out = dict(t)
        out.update({"status": "CLOSED", "exit_price": exit_price, "exit_reason": reason,
                    "pnl": pnl, "fee": fee})
        return out


# ── RISK CHECKS ──────────────────────────────────────────────────────────────

class RiskError(Exception):
    pass


class DuplicateOrder(Exception):
    """Raised by Store.reserve_order when the client_order_id already exists."""

    def __init__(self, trade: dict[str, Any]):
        super().__init__("duplicate client_order_id")
        self.trade = trade


def estimate_fill(price: float, side: str, slippage_bps: float) -> float:
    """v4.3.1 (C5): estimated fill = requested price with adverse slippage."""
    slip = abs(float(slippage_bps)) / 10000.0
    return float(price) * (1.0 + slip) if str(side).upper() == "BUY" else float(price) * (1.0 - slip)


class RiskEngine:
    def __init__(self, cfg: Config, store: Store) -> None:
        self.cfg = cfg
        self.store = store
        self._order_times: deque[float] = deque()
        self._lock = threading.Lock()

    def check_order(self, order: dict[str, Any]) -> None:
        cfg = self.cfg
        acc = self.store.account()
        if acc["halted"]:
            raise RiskError("Kill switch is active. New orders are blocked.")
        symbol = str(order.get("symbol", "")).upper()
        if symbol not in cfg.symbols:
            raise RiskError(f"Symbol {symbol!r} is not in the allow list {cfg.symbols}.")
        side = str(order.get("side", "")).upper()
        if side not in ("BUY", "SELL"):
            raise RiskError("side must be BUY or SELL.")
        try:
            price = float(order["price"])
            stop = float(order["stop"])
        except (KeyError, TypeError, ValueError):
            raise RiskError("price and stop are required numbers.")
        if price <= 0:
            raise RiskError("price must be > 0.")
        # Mandatory stop-loss on the correct side.
        if side == "BUY" and not stop < price:
            raise RiskError("BUY order needs stop below price.")
        if side == "SELL" and not stop > price:
            raise RiskError("SELL order needs stop above price.")
        tp_raw = order.get("take_profit")
        if tp_raw is not None:
            try:
                tp = float(tp_raw)
            except (TypeError, ValueError):
                raise RiskError("take_profit must be a number.")
            if side == "BUY" and not tp > price:
                raise RiskError("BUY take_profit must be above price.")
            if side == "SELL" and not tp < price:
                raise RiskError("SELL take_profit must be below price.")
        # v4.3: optional size fraction in (0, 1] (scales the default risk budget).
        rf_raw = order.get("risk_fraction")
        if rf_raw is not None:
            try:
                rf = float(rf_raw)
            except (TypeError, ValueError):
                raise RiskError("risk_fraction must be a number.")
            if not (0.0 < rf <= 1.0):
                raise RiskError("risk_fraction must be in (0, 1].")
        # Price sanity: compare with reference price when provided.
        ref_raw = order.get("reference_price")
        if ref_raw is not None:
            try:
                ref = float(ref_raw)
            except (TypeError, ValueError):
                raise RiskError("reference_price must be a number.")
            if ref > 0:
                deviation = abs(price - ref) / ref * 100.0
                if deviation > cfg.max_deviation_pct:
                    raise RiskError(
                        f"Price deviation {deviation:.3f}% exceeds limit "
                        f"{cfg.max_deviation_pct:.3f}%."
                    )
        elif cfg.mode == "testnet":
            ref = _testnet_reference_price(cfg, symbol)
            if ref and abs(price - ref) / ref * 100.0 > cfg.max_deviation_pct:
                raise RiskError("Price deviates from testnet ticker more than the limit.")
        # v4.3.1: position count (PENDING + OPEN + UNKNOWN) and one-per-symbol
        # checks moved into Store.reserve_order, inside BEGIN IMMEDIATE.
        # Size limits: risk = loss if stop is hit. qty is optional in the request.
        risk_per_unit = abs(price - stop)
        qty_raw = order.get("qty")
        if qty_raw is not None:
            try:
                qty = float(qty_raw)
            except (TypeError, ValueError):
                raise RiskError("qty must be a number.")
            if qty <= 0:
                raise RiskError("qty must be > 0.")
            risk_usd = qty * risk_per_unit
            notional = qty * price
            if risk_usd > cfg.max_risk_usd + 1e-9:
                raise RiskError(
                    f"Risk ${risk_usd:.2f} exceeds max risk per trade ${cfg.max_risk_usd:.2f}."
                )
            if notional > cfg.max_position_usd + 1e-9:
                raise RiskError(
                    f"Notional ${notional:.2f} exceeds max position ${cfg.max_position_usd:.2f}."
                )
        # Daily loss limit.
        daily = self.store.daily_realized_pnl()
        if daily <= -abs(cfg.max_daily_loss_usd):
            raise RiskError(
                f"Daily loss limit reached (realized ${daily:.2f}, "
                f"limit ${cfg.max_daily_loss_usd:.2f})."
            )
        # Rate limit.
        now = time.time()
        with self._lock:
            while self._order_times and now - self._order_times[0] > 60.0:
                self._order_times.popleft()
            if len(self._order_times) >= cfg.max_orders_per_min:
                raise RiskError("Order rate limit reached. Try again in a minute.")
            self._order_times.append(now)

    def size_order(self, order: dict[str, Any]) -> tuple[float, float]:
        """Return (qty, fee). Uses order['qty'] or sizes by max risk."""
        cfg = self.cfg
        price = float(order["price"])
        stop = float(order["stop"])
        risk_per_unit = abs(price - stop)
        if order.get("qty") is not None:
            qty = float(order["qty"])
        else:
            # v4.3: risk_fraction scales the configured max risk per trade.
            rf = float(order.get("risk_fraction")) if order.get("risk_fraction") is not None else 1.0
            risk_budget = min(cfg.max_risk_usd * rf, cfg.max_position_usd * risk_per_unit / price)
            qty = risk_budget / risk_per_unit if risk_per_unit > 0 else 0.0
            # Round down to 6 decimals so limits are never exceeded by rounding.
            qty = int(qty * 1e6) / 1e6
        if qty <= 0:
            raise RiskError("Computed quantity is zero.")
        if qty * risk_per_unit > cfg.max_risk_usd + 1e-9:
            raise RiskError("Risk exceeds max risk per trade.")
        if qty * price > cfg.max_position_usd + 1e-9:
            raise RiskError("Notional exceeds max position.")
        return qty, qty * price * cfg.fee_pct


# ── TESTNET (ccxt sandbox only) ──────────────────────────────────────────────

def _testnet_exchange(cfg: Config):
    if cfg.mode != "testnet":
        return None
    if not cfg.testnet_approved:
        raise RiskError("Testnet mode needs VPOFA_EXEC_APPROVE_TESTNET=YES.")
    if not cfg.api_key or not cfg.api_secret:
        raise RiskError("Testnet mode needs VPOFA_API_KEY and VPOFA_API_SECRET.")
    if cfg.exchange_name != "binanceusdm":
        # The protective-order parameters below are Binance USD-M specific.
        raise RiskError("Testnet supports VPOFA_EXCHANGE=binanceusdm only.")
    cached = getattr(cfg, "_exchange_client", None)
    if cached is not None:
        return cached
    import ccxt
    ex = getattr(ccxt, cfg.exchange_name)({
        "apiKey": cfg.api_key,
        "secret": cfg.api_secret,
        "enableRateLimit": True,
    })
    ex.set_sandbox_mode(True)   # Sandbox URLs only. Live trading is not implemented.
    cfg._exchange_client = ex
    return ex


def _exchange_symbol(symbol: str) -> str:
    """BTC/USDT -> BTC/USDT:USDT (the ccxt name of the USD-M perpetual)."""
    if ":" in symbol or "/" not in symbol:
        return symbol
    return f"{symbol}:{symbol.split('/')[1]}"


def _may_have_executed(exc: Exception) -> bool:
    """True when the exchange may have accepted the order despite the error."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:
        import ccxt
    except ImportError:
        return False
    return isinstance(exc, ccxt.OperationFailed)   # timeouts, 5xx, network errors


def _is_order_not_found(exc: Exception) -> bool:
    try:
        import ccxt
    except ImportError:
        return False
    return isinstance(exc, ccxt.OrderNotFound)


def _positive(*values: Any) -> Optional[float]:
    """First finite value above zero, or None."""
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if 0.0 < f < float("inf"):
            return f
    return None


def _parse_fill(order: dict[str, Any]) -> dict[str, Any]:
    """Normalise a ccxt order. qty is 0 and price None until a fill is known."""
    info = order.get("info") if isinstance(order.get("info"), dict) else {}
    return {
        "raw_id": order.get("id"),
        "status": str(order.get("status") or "").lower(),
        "qty": _positive(order.get("filled")) or 0.0,
        # actualPrice: fill price of a triggered Binance conditional order.
        "price": _positive(order.get("average"), info.get("actualPrice"), order.get("price")),
    }


def _is_filled(fill: dict[str, Any]) -> bool:
    return fill["status"] in ("closed", "filled") and fill["qty"] > 0 and bool(fill["price"])


def _testnet_reference_price(cfg: Config, symbol: str) -> Optional[float]:
    try:
        ex = _testnet_exchange(cfg)
        ticker = ex.fetch_ticker(_exchange_symbol(symbol))
        last = ticker.get("last") or ticker.get("close")
        return float(last) if last else None
    except Exception as exc:
        log.warning("Testnet ticker failed: %s", exc)
        return None


def _exchange_client_id(client_order_id: str) -> str:
    """Deterministic exchange-safe client order id (<= 36 chars, alnum)."""
    raw = str(client_order_id or "")
    return "vp" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:30]


def _order_key(row: dict[str, Any]) -> str:
    """Idempotency key of a trade row; always set, so every order can be looked up."""
    return row.get("client_order_id") or f"t{row['id']}|{row['opened_at']}"


def _testnet_lookup(cfg: Config, symbol: str, key: str) -> dict[str, Any]:
    """Fetch an entry order by its client id. Raises when it cannot be fetched."""
    ex = _testnet_exchange(cfg)
    return _parse_fill(ex.fetch_order(
        None, _exchange_symbol(symbol), params={"origClientOrderId": _exchange_client_id(key)},
    ))


def _testnet_place(cfg: Config, symbol: str, side: str, qty: float, key: str) -> dict[str, Any]:
    """Market entry. Polls briefly when the reply does not carry the final fill."""
    ex = _testnet_exchange(cfg)
    fill = _parse_fill(ex.create_order(
        _exchange_symbol(symbol), "market", side.lower(), qty, None,
        {"newClientOrderId": _exchange_client_id(key)},
    ))
    for _ in range(FILL_POLLS):
        if _is_filled(fill) or fill["status"] in DEAD_STATUSES:
            break
        time.sleep(FILL_POLL_SECONDS)
        try:
            fill = _testnet_lookup(cfg, symbol, key)
        except Exception as exc:
            log.warning("Fill lookup failed: %s", exc)
    return fill


def _testnet_protect(cfg: Config, symbol: str, side: str, qty: float,
                     trigger_price: float, order_type: str, key: str) -> str:
    """v4.3.1 (C4): reduce-only protective order on the exchange."""
    ex = _testnet_exchange(cfg)
    sym = _exchange_symbol(symbol)
    close_side = "sell" if str(side).upper() == "BUY" else "buy"
    client_id = _exchange_client_id(key)
    try:
        order = ex.create_order(sym, order_type, close_side, qty, None, {
            "stopPrice": float(trigger_price), "reduceOnly": True, "newClientOrderId": client_id,
        })
    except Exception:
        # A timeout or a duplicate id can mean the order is already in place.
        try:
            order = ex.fetch_order(None, sym, params={"clientAlgoId": client_id, "trigger": True})
        except Exception:
            order = {}
        if str(order.get("status") or "").lower() != "open":
            raise
    oid = order.get("id")
    if not oid:
        raise RiskError(f"Protective {order_type} order returned no id.")
    return str(oid)


def _testnet_cancel(cfg: Config, symbol: str, order_id: Optional[str]) -> None:
    """Cancel a protective order (Binance conditional orders need trigger=True)."""
    if not order_id:
        return
    try:
        ex = _testnet_exchange(cfg)
        ex.cancel_order(order_id, _exchange_symbol(symbol), params={"trigger": True})
    except Exception as exc:
        log.warning("Cancel order %s failed: %s", order_id, exc)


def _testnet_is_flat(cfg: Config, symbol: str) -> bool:
    """True only when the exchange confirms there is no position."""
    try:
        positions = _testnet_exchange(cfg).fetch_positions([_exchange_symbol(symbol)])
        return all(float(p.get("contracts") or 0.0) == 0.0 for p in positions)
    except Exception as exc:
        log.warning("Position check failed: %s", exc)
        return False


def _testnet_close_position(cfg: Config, symbol: str, side: str, qty: float) -> Optional[float]:
    """Reduce-only market close. Returns the fill price (None when unknown).

    Raises unless the exchange confirms the full close or a flat position, so
    a caller never records a position as closed while it is still open.
    """
    ex = _testnet_exchange(cfg)
    sym = _exchange_symbol(symbol)
    close_side = "sell" if str(side).upper() == "BUY" else "buy"
    try:
        fill = _parse_fill(ex.create_order(sym, "market", close_side, qty, None, {"reduceOnly": True}))
    except Exception:
        if _testnet_is_flat(cfg, symbol):
            return None
        raise
    if fill["qty"] < qty * (1.0 - 1e-6) and not _testnet_is_flat(cfg, symbol):
        raise RiskError(f"Close filled {fill['qty']} of {qty}; the position is still open.")
    return fill["price"]


# ── SERVICE ──────────────────────────────────────────────────────────────────

class ExecutionService:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.store = Store(cfg)
        self.risk = RiskEngine(cfg, self.store)
        self._proc_lock = threading.RLock()
        self._last_issues: dict[Any, str] = {}

    # Read endpoints
    def state(self) -> dict[str, Any]:
        acc = self.store.account()
        return {
            "mode": self.cfg.mode,
            "halted": acc["halted"],
            "equity": round(acc["equity"], 4),
            "daily_realized_pnl": round(self.store.daily_realized_pnl(), 4),
            "open_positions": self.store.open_trades(),
            "limits": self.cfg.limits(),
            "metrics": self.store.metrics(),
        }

    def metrics(self) -> dict[str, Any]:
        out = self.store.metrics()
        out["mode"] = self.cfg.mode
        return out

    def _duplicate_reply(self, existing: dict[str, Any], cid: str) -> tuple[int, dict[str, Any]]:
        self.store.audit("order_duplicate", f"client_order_id={cid} id={existing.get('id')}")
        return 200, {"ok": True, "duplicate": True, "trade": existing,
                     "limits": self.cfg.limits()}

    # POST /orders
    def place_order(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # v4.3.1 (C6): one process lock around the whole check -> reserve ->
        # exchange -> update path. Store.reserve_order adds the DB transaction
        # for two processes on one database.
        with self._proc_lock:
            return self._place_order_locked(body)

    def _place_order_locked(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cid = str(body.get("client_order_id") or "").strip()[:200]
        if cid:
            existing = self.store.trade_by_client_order_id(cid)
            if existing is not None:
                return self._duplicate_reply(existing, cid)
        try:
            side = str(body.get("side", "")).upper()
            symbol = str(body.get("symbol", "")).upper()
            risk_body = dict(body)
            try:
                raw_price = float(body.get("price"))
            except (TypeError, ValueError):
                raw_price = None
            if raw_price is not None and raw_price > 0:
                # v4.3.1 (C5): estimate the fill and size/check from it, not the signal price.
                risk_body["price"] = estimate_fill(raw_price, side, self.cfg.slippage_bps)
            self.risk.check_order(risk_body)
            qty, _fee = self.risk.size_order(risk_body)
            raw_price = float(body["price"])
            est = estimate_fill(raw_price, side, self.cfg.slippage_bps)
            stop = float(body["stop"])
            tp = float(body["take_profit"]) if body.get("take_profit") is not None else None
        except RiskError as exc:
            self.store.audit("order_rejected", f"{exc} | body={json.dumps(body, default=str)[:300]}")
            return 400, {"ok": False, "reason": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            self.store.audit("order_rejected", f"bad order: {exc}")
            return 400, {"ok": False, "reason": f"Bad order: {exc}"}

        # Reserve the slot first (BEGIN IMMEDIATE, status PENDING).
        try:
            trade_id = self.store.reserve_order({
                "symbol": symbol, "side": side, "qty": qty,
                "planned_price": raw_price, "stop": stop, "tp": tp,
                "source": str(body.get("source", ""))[:200],
                "client_order_id": cid,
            }, self.cfg.max_open_positions, self.cfg.max_daily_loss_usd)
        except DuplicateOrder as dup:
            return self._duplicate_reply(dup.trade, cid)
        except RiskError as exc:
            self.store.audit("order_rejected", f"{exc} | body={json.dumps(body, default=str)[:300]}")
            return 400, {"ok": False, "reason": str(exc)}
        except sqlite3.IntegrityError:
            existing = self.store.trade_by_client_order_id(cid)
            if existing is not None:
                return self._duplicate_reply(existing, cid)
            log.exception("reserve_order integrity error without stored key")
            return 500, {"ok": False, "reason": "Integrity error (no stored order for key)."}

        # The row is PENDING now. Call the exchange or take the paper fill.
        if self.cfg.mode != "testnet":
            self.store.mark_filled(trade_id, est, qty, qty * est * self.cfg.fee_pct)
            self.store.audit("order_filled", f"id={trade_id} {side} {qty} {symbol} @ {est} stop={stop}")
            return 200, {"ok": True, "trade": self.store.trade_by_id(trade_id),
                         "limits": self.cfg.limits()}

        row = self.store.trade_by_id(trade_id)
        try:
            fill = _testnet_place(self.cfg, symbol, side, qty, _order_key(row))
        except Exception as exc:
            if _may_have_executed(exc):
                # v4.3.2: a timeout is not a rejection. Keep the slot and let
                # reconcile look the order up by its client id.
                log.error("Entry order result unknown: %s", exc)
                self.store.audit("order_unknown", f"id={trade_id} no reply: {exc}")
                return self._unknown_reply(trade_id)
            if not isinstance(exc, RiskError):
                log.exception("Exchange order failed")
            self.store.mark_status(trade_id, "FAILED", f"exchange: {exc}")
            return (400 if isinstance(exc, RiskError) else 500), {
                "ok": False, "reason": f"Exchange order failed: {exc}", "trade_id": trade_id}

        if fill["status"] in DEAD_STATUSES and fill["qty"] <= 0:
            self.store.mark_status(trade_id, "FAILED", f"no fill (status={fill['status']})")
            return 500, {"ok": False, "reason": "Order returned no filled quantity.",
                         "trade_id": trade_id}
        if not (_is_filled(fill) or self._is_dead_partial(fill)):
            # Partial or still-open order: do not guess a fill. UNKNOWN holds
            # the slot until reconcile gets a final answer from the exchange.
            self.store.mark_status(
                trade_id, "UNKNOWN", f"fill status={fill['status']} filled={fill['qty']}/{qty}",
            )
            return self._unknown_reply(trade_id)
        return self._apply_testnet_fill(row, fill)

    def _unknown_reply(self, trade_id: int) -> tuple[int, dict[str, Any]]:
        return 200, {"ok": True, "unknown": True,
                     "trade": self.store.trade_by_id(trade_id), "limits": self.cfg.limits()}

    @staticmethod
    def _is_dead_partial(fill: dict[str, Any]) -> bool:
        """Cancelled/expired after a partial fill: final, and a position exists."""
        return fill["status"] in DEAD_STATUSES and fill["qty"] > 0 and bool(fill["price"])

    def _emergency_close(self, row: dict[str, Any], qty: float, why: str, halt: bool) -> bool:
        """Close an unprotected position. A failed close keeps the slot (UNKNOWN) and halts."""
        try:
            _testnet_close_position(self.cfg, row["symbol"], row["side"], qty)
        except Exception as exc:
            log.error("Emergency close failed: %s", exc)
            self.store.set_halted(True)
            self.store.mark_status(
                row["id"], "UNKNOWN", f"{why}; EMERGENCY CLOSE FAILED: {exc}; kill switch",
            )
            return False
        if halt:
            self.store.set_halted(True)
        self.store.mark_status(row["id"], "FAILED", f"{why}; position closed")
        return True

    def _apply_testnet_fill(self, row: dict[str, Any], fill: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Risk check, protective orders, then OPEN. Used by new orders and reconcile."""
        trade_id, symbol, side = row["id"], row["symbol"], row["side"]
        stop, tp = float(row["stop"]), row["tp"]
        price, qty, key = fill["price"], fill["qty"], _order_key(row)

        # v4.3.1 (C5): check real fill risk; close when over budget.
        actual_risk = qty * abs(price - stop)
        if actual_risk > self.cfg.max_risk_usd + 1e-9:
            why = f"Fill risk ${actual_risk:.2f} exceeds max risk ${self.cfg.max_risk_usd:.2f}"
            closed = self._emergency_close(row, qty, why, halt=False)
            return (400 if closed else 500), {
                "ok": False, "trade_id": trade_id,
                "reason": f"{why}. " + ("Position closed." if closed else CLOSE_FAILED_TEXT),
            }
        # v4.3.1 (C4): protective stop first. Never leave a position without a stop.
        try:
            stop_order_id = _testnet_protect(
                self.cfg, symbol, side, qty, stop, "STOP_MARKET", key + ":sl")
        except Exception as exc:
            log.error("Protective stop failed: %s", exc)
            why = f"Protective stop failed: {exc}"
            closed = self._emergency_close(row, qty, why, halt=True)
            return 500, {
                "ok": False, "trade_id": trade_id,
                "reason": f"{why}. " + ("Position closed and kill switch set." if closed
                                        else CLOSE_FAILED_TEXT),
            }
        tp_order_id = None
        if tp is not None:
            try:
                tp_order_id = _testnet_protect(
                    self.cfg, symbol, side, qty, float(tp), "TAKE_PROFIT_MARKET", key + ":tp")
            except Exception as exc:
                self.store.audit("tp_order_failed", f"id={trade_id} {exc}")

        self.store.mark_filled(trade_id, price, qty, qty * price * self.cfg.fee_pct,
                               fill.get("raw_id"), stop_order_id, tp_order_id)
        detail = f"id={trade_id} {side} {qty} {symbol} @ {price} stop={stop}"
        if qty < float(row["qty"]) - 1e-9:
            detail += f" (partial fill {qty}/{row['qty']})"
        self.store.audit("order_filled", detail)
        return 200, {"ok": True, "trade": self.store.trade_by_id(trade_id),
                     "limits": self.cfg.limits()}

    # ── exits (v4.3.2) ───────────────────────────────────────────────────

    def _protective_fill(self, row: dict[str, Any]) -> tuple[Optional[tuple[float, str]], list[str]]:
        """Return ((price, "SL"|"TP") or None, issues) for the exchange-side orders."""
        ex = _testnet_exchange(self.cfg)
        issues: list[str] = []
        for column, level, reason in (("stop_order_id", "stop", "SL"), ("tp_order_id", "tp", "TP")):
            oid = row.get(column)
            if not oid:
                continue
            try:
                fill = _parse_fill(ex.fetch_order(
                    oid, _exchange_symbol(row["symbol"]), params={"trigger": True}))
            except Exception as exc:
                issues.append(f"{reason} order fetch failed: {exc}")
                continue
            if fill["status"] in ("closed", "filled"):
                if fill["qty"] > 0:
                    return (fill["price"] or float(row[level]), reason), issues
                issues.append(f"{reason} order triggered, fill not confirmed yet")
            elif fill["status"] != "open":
                issues.append(f"{reason} order is {fill['status'] or 'in an unknown state'}")
        return None, issues

    def _record_exit(self, row: dict[str, Any], price: float, reason: str) -> dict[str, Any]:
        closed = self.store.close_trade(row["id"], float(price), reason)
        _testnet_cancel(self.cfg, row["symbol"], row.get("stop_order_id"))
        _testnet_cancel(self.cfg, row["symbol"], row.get("tp_order_id"))
        return closed

    def _exit_testnet(self, row: dict[str, Any], reason: str) -> dict[str, Any]:
        """Close on the exchange first, then in the database, then cancel stop and target.

        Raises when the close is not confirmed: the row stays OPEN and the
        exchange stop stays in place.
        """
        hit, _ = self._protective_fill(row)
        if hit:
            return self._record_exit(row, *hit)
        price = _testnet_close_position(self.cfg, row["symbol"], row["side"], float(row["qty"]))
        if price is None:
            price = _testnet_reference_price(self.cfg, row["symbol"]) or float(row["entry"])
            self.store.audit("exit_price_estimated", f"id={row['id']} price={price}")
        return self._record_exit(row, price, reason)

    # v4.3.1 (M9): restart / on-demand reconciliation.
    def reconcile(self) -> dict[str, Any]:
        """Match PENDING, UNKNOWN and OPEN rows of this mode with the exchange state."""
        with self._proc_lock:
            if self.cfg.mode == "testnet":
                return self._reconcile_testnet()
            # Paper mode: a PENDING row with no exchange fills at the planned price.
            for t in self._rows("PENDING"):
                px = t.get("planned_price") or t.get("entry")
                if px:
                    qty = float(t["qty"])
                    self.store.mark_filled(
                        t["id"], float(px), qty, qty * float(px) * self.cfg.fee_pct, None,
                    )
                    self.store.audit("reconcile_filled", f"id={t['id']} paper planned price")
                else:
                    self.store.mark_status(t["id"], "FAILED", "reconcile: no price")
            return {"ok": True, "mismatches": [], "closed": []}

    def _rows(self, *statuses: str) -> list[dict[str, Any]]:
        """Rows of the current mode only: paper rows never reach the exchange."""
        return [t for t in self.store.trades_with_status(*statuses) if t["mode"] == self.cfg.mode]

    def _reconcile_testnet(self) -> dict[str, Any]:
        mismatches: list[dict[str, Any]] = []
        closed: list[dict[str, Any]] = []
        seen: dict[Any, str] = {}

        def _issue(trade_id: Any, text: str, **extra: Any) -> None:
            mismatches.append({"id": trade_id, "issue": text, **extra})
            seen[trade_id] = text
            # The background loop repeats; log each distinct problem once.
            if self._last_issues.get(trade_id) != text:
                self.store.audit("reconcile_mismatch", f"id={trade_id} {text}")

        try:
            _testnet_exchange(self.cfg)
        except Exception as exc:
            _issue(None, f"exchange unavailable: {exc}")
            self._last_issues = seen
            return {"ok": False, "reason": str(exc), "mismatches": [], "closed": []}

        for t in self._rows("PENDING", "UNKNOWN"):
            try:
                fill = _testnet_lookup(self.cfg, t["symbol"], _order_key(t))
            except Exception as exc:
                if (t["status"] == "PENDING" and _is_order_not_found(exc)
                        and _age_seconds(t["opened_at"]) > NOT_FOUND_GRACE_SECONDS):
                    self.store.mark_status(t["id"], "FAILED", "reconcile: the exchange never received it")
                else:
                    _issue(t["id"], f"entry order fetch failed: {exc}")
                continue
            if _is_filled(fill) or self._is_dead_partial(fill):
                code, payload = self._apply_testnet_fill(t, fill)
                if code == 200:
                    self.store.audit("reconcile_filled", f"id={t['id']}")
                else:
                    _issue(t["id"], str(payload.get("reason")))
            elif fill["status"] in DEAD_STATUSES:
                new_status = "CANCELLED" if fill["status"].startswith("cancel") else "FAILED"
                self.store.mark_status(t["id"], new_status, f"reconcile: {fill['status']}")
            else:
                _issue(t["id"], f"entry order status={fill['status']} filled={fill['qty']}",
                       status=fill["status"], filled=fill["qty"])

        for t in self._rows("OPEN"):
            hit, issues = self._protective_fill(t)
            if hit:
                closed.append(self._record_exit(t, *hit))
                self.store.audit("reconcile_closed", f"id={t['id']} {hit[1]} filled at {hit[0]}")
                continue
            if not t.get("stop_order_id"):
                issues.append("no protective stop order")
            if issues:
                _issue(t["id"], "; ".join(issues))
        self._last_issues = seen
        return {"ok": True, "mismatches": mismatches, "closed": closed}

    # POST /mark
    def mark(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prices = body.get("prices") or {}
        if not isinstance(prices, dict):
            return 400, {"ok": False, "reason": "prices must be an object {symbol: price}."}
        with self._proc_lock:
            if self.cfg.mode == "testnet":
                # v4.3.2: only a fill on the exchange closes a testnet trade.
                rec = self.reconcile()
                return 200, {"ok": rec["ok"], "closed": rec["closed"],
                             "mismatches": rec["mismatches"],
                             "open_positions": self.store.open_trades()}
            closed = self._mark_paper(prices)
        return 200, {"ok": True, "closed": closed, "open_positions": self.store.open_trades()}

    def _mark_paper(self, prices: dict[str, Any]) -> list[dict[str, Any]]:
        closed: list[dict[str, Any]] = []
        for t in self._rows("OPEN"):
            px_raw = prices.get(t["symbol"])
            if px_raw is None:
                continue
            try:
                px = float(px_raw)
            except (TypeError, ValueError):
                continue
            reason = None
            exit_price = None
            if t["side"] == "BUY":
                if px <= t["stop"]:
                    reason, exit_price = "SL", t["stop"]
                elif t["tp"] is not None and px >= t["tp"]:
                    reason, exit_price = "TP", t["tp"]
            else:
                if px >= t["stop"]:
                    reason, exit_price = "SL", t["stop"]
                elif t["tp"] is not None and px <= t["tp"]:
                    reason, exit_price = "TP", t["tp"]
            if reason is not None:
                closed.append(self.store.close_trade(t["id"], exit_price, reason))
        if closed:
            self.store.audit("mark_closed", json.dumps([{"id": c["id"], "reason": c["exit_reason"]} for c in closed]))
        return closed

    # POST /close
    def close(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            trade_id = int(body["trade_id"])
            with self._proc_lock:
                row = self.store.trade_by_id(trade_id)
                if row is None or row["status"] != "OPEN":
                    raise ValueError("Open trade not found.")
                if row["mode"] != self.cfg.mode:
                    raise ValueError(f"Trade belongs to {row['mode']} mode.")
                if self.cfg.mode == "testnet":
                    closed = self._exit_testnet(row, "MANUAL")
                else:
                    price = float(body["price"])
                    if price <= 0:
                        raise ValueError("price must be > 0.")
                    closed = self.store.close_trade(trade_id, price, "MANUAL")
        except (KeyError, TypeError, ValueError) as exc:
            self.store.audit("close_rejected", str(exc))
            return 400, {"ok": False, "reason": str(exc)}
        except Exception as exc:
            log.error("Exchange close failed: %s", exc)
            self.store.audit("close_failed", f"id={body.get('trade_id')} {exc}")
            return 500, {"ok": False, "reason": f"Exchange close failed, trade is still open: {exc}"}
        self.store.audit("close_manual",
                         f"id={trade_id} price={closed['exit_price']} pnl={closed['pnl']}")
        return 200, {"ok": True, "trade": closed}

    # POST /kill
    def kill(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.store.set_halted(True)   # before the lock: block new orders at once
        closed: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        if body.get("close_all"):
            prices = body.get("prices") or {}
            with self._proc_lock:
                for t in self.store.open_trades():
                    try:
                        done = self._kill_row(t, prices)
                        if done is not None:
                            closed.append(done)
                    except Exception as exc:
                        log.error("Kill close failed for id=%s: %s", t["id"], exc)
                        self.store.audit("kill_close_failed", f"id={t['id']} {exc}")
                        errors.append({"id": t["id"], "symbol": t["symbol"], "reason": str(exc)})
        self.store.audit("kill_switch", f"close_all={bool(body.get('close_all'))} errors={len(errors)}")
        # ok=False means at least one position may still be open.
        return 200, {"ok": not errors, "halted": True, "closed": closed, "errors": errors}

    def _kill_row(self, t: dict[str, Any], prices: dict[str, Any]) -> Optional[dict[str, Any]]:
        if t["mode"] != self.cfg.mode:
            raise RiskError(f"Trade belongs to {t['mode']} mode; restart the service in that mode.")
        if self.cfg.mode != "testnet":
            if t["status"] != "OPEN":
                self.store.mark_status(t["id"], "CANCELLED", "kill switch")
                return None
            return self.store.close_trade(t["id"], float(prices.get(t["symbol"], t["entry"])), "KILL")
        if t["status"] != "OPEN":
            fill = _testnet_lookup(self.cfg, t["symbol"], _order_key(t))
            if fill["status"] not in ("closed", "filled") + DEAD_STATUSES:
                _testnet_exchange(self.cfg).cancel_order(fill["raw_id"], _exchange_symbol(t["symbol"]))
                fill = _testnet_lookup(self.cfg, t["symbol"], _order_key(t))
            if fill["qty"] <= 0:
                if fill["status"] not in DEAD_STATUSES:
                    raise RiskError(f"Entry order state is unclear (status={fill['status']}).")
                self.store.mark_status(t["id"], "CANCELLED", "kill switch")
                return None
            price = fill["price"] or float(t["planned_price"])
            self.store.mark_filled(t["id"], price, fill["qty"],
                                   fill["qty"] * price * self.cfg.fee_pct, fill["raw_id"])
            t = self.store.trade_by_id(t["id"])
        return self._exit_testnet(t, "KILL")

    # POST /unlock
    def unlock(self, admin_token: str) -> tuple[int, dict[str, Any]]:
        if not self.cfg.admin_token or not hmac.compare_digest(admin_token or "", self.cfg.admin_token):
            self.store.audit("unlock_denied", "")
            return 403, {"ok": False, "reason": "Admin token missing or wrong."}
        self.store.set_halted(False)
        self.store.audit("unlock", "")
        return 200, {"ok": True, "halted": False}


# ── HTTP LAYER ───────────────────────────────────────────────────────────────

def make_handler(service: ExecutionService):
    cfg = service.cfg

    class Handler(BaseHTTPRequestHandler):
        server_version = "VPOFAExec/4.2"

        def log_message(self, fmt, *args):
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return {}
            if length <= 0 or length > 1_000_000:
                return {}
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except (ValueError, UnicodeDecodeError):
                return {}

        def _authorized(self) -> bool:
            token = self.headers.get("X-Auth-Token") or ""
            return hmac.compare_digest(token, cfg.token)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                self._send(200, {"status": "ok", "mode": cfg.mode,
                                 "halted": service.store.account()["halted"]})
                return
            if not self._authorized():
                self._send(401, {"ok": False, "reason": "Missing or wrong X-Auth-Token."})
                return
            if path == "/state":
                self._send(200, service.state())
            elif path == "/trades":
                self._send(200, {"trades": service.store.all_trades()})
            elif path == "/audit":
                self._send(200, {"audit": service.store.audit_rows()})
            elif path == "/metrics":
                self._send(200, service.metrics())
            elif path == "/reconcile":
                self._send(200, service.reconcile())
            else:
                self._send(404, {"ok": False, "reason": "Not found."})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            body = self._read_json()
            if path == "/unlock":
                code, payload = service.unlock(self.headers.get("X-Admin-Token") or "")
                self._send(code, payload)
                return
            if not self._authorized():
                service.store.audit("unauthorized", f"path={path} from={self.client_address[0]}")
                self._send(401, {"ok": False, "reason": "Missing or wrong X-Auth-Token."})
                return
            if path == "/orders":
                code, payload = service.place_order(body)
            elif path == "/mark":
                code, payload = service.mark(body)
            elif path == "/close":
                code, payload = service.close(body)
            elif path == "/kill":
                code, payload = service.kill(body)
            elif path == "/reconcile":
                code, payload = 200, service.reconcile()
            else:
                code, payload = 404, {"ok": False, "reason": "Not found."}
            self._send(code, payload)

    return Handler


def create_server(cfg: Optional[Config] = None) -> ThreadingHTTPServer:
    cfg = cfg or Config()
    cfg.ensure_token()
    service = ExecutionService(cfg)
    # v4.3.1 (M9): recover PENDING/OPEN rows at start.
    try:
        rec = service.reconcile()
        if rec.get("mismatches"):
            log.warning("Start reconcile found %d mismatch(es)", len(rec["mismatches"]))
    except Exception as exc:
        log.warning("Start reconcile failed: %s", exc)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(service))
    server.service = service  # type: ignore[attr-defined]
    return server


def _reconcile_loop(service: ExecutionService, stop: threading.Event) -> None:
    while not stop.wait(service.cfg.reconcile_sec):
        try:
            service.reconcile()
        except Exception:
            log.exception("Background reconcile failed")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = Config()
    token = cfg.ensure_token()
    server = create_server(cfg)
    log.info("VPOFA execution service: mode=%s host=%s port=%d db=%s",
             cfg.mode, cfg.host, cfg.port, cfg.db_path)
    log.info("Token file: %s", DATA_DIR / "execution_token.txt" if not os.environ.get("VPOFA_EXEC_TOKEN") else "(env)")
    log.info("Limits: %s", cfg.limits())
    if not cfg.admin_token:
        log.warning("VPOFA_EXEC_ADMIN_TOKEN is not set. The kill switch cannot be unlocked over HTTP.")
    stop = threading.Event()
    if cfg.mode == "testnet" and cfg.reconcile_sec > 0:
        threading.Thread(target=_reconcile_loop, args=(server.service, stop), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Stopping execution service.")
    finally:
        stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
