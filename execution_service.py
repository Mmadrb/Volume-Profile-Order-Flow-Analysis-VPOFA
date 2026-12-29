"""VPOFA execution service (v4.3.1) — paper and testnet only.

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
  - Paper /mark closes a trade in the local database when a bar high/low
    touches stop or target. Testnet /mark never does this: a testnet trade
    is closed only after the exchange reports the protective stop or
    take-profit order as filled, and the exchange fill price is stored.
    Testnet /close also needs an exchange-confirmed fill.
  - GET/POST /reconcile compares PENDING/OPEN rows with the exchange; it
    runs at service start. GET /metrics gives order, reject, duplicate and
    reconcile counts.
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
  POST /mark     {prices: {"BTC/USDT": 101.2}}   paper: checks SL/TP
                 testnet: confirms exits from exchange protective orders
  POST /close    {trade_id, price}
  POST /kill     {close_all?: true}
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

from engine_contracts import ccxt_symbol

log = logging.getLogger("vpofa.execution")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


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
        self.exchange_name = os.environ.get("VPOFA_EXCHANGE", "binance")
        self.market_type = (os.environ.get("VPOFA_MARKET_TYPE") or "swap").strip().lower()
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
            "market_type": self.market_type,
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
    stream          TEXT,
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
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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
        """Add v4.3/v4.3.1/v4.5 columns to old databases. Rebuild when entry is NOT NULL."""
        info = conn.execute("PRAGMA table_info(trades)").fetchall()
        cols = {r["name"]: r for r in info}
        new_cols = ("planned_price", "fill_qty", "exchange_order_id", "stop_order_id", "tp_order_id")
        entry_notnull = bool(cols.get("entry") and cols["entry"]["notnull"])
        missing = [c for c in new_cols if c not in cols]
        if missing or entry_notnull or "client_order_id" not in cols:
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
        # v4.5: stream tag (one open position per stream, ADR-006).
        cols_now = {r["name"] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
        if "stream" not in cols_now:
            conn.execute("ALTER TABLE trades ADD COLUMN stream TEXT")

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
                "status, fee, source, client_order_id, stream, mode, fill_qty) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?)",
                (_now(), trade["symbol"], trade["side"], trade["qty"], trade["entry"],
                 trade.get("planned_price"), trade["stop"], trade.get("tp"),
                 trade.get("fee", 0.0), trade.get("source", ""),
                 trade.get("client_order_id") or None, trade.get("stream") or None,
                 self.cfg.mode, trade.get("fill_qty")),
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
        stream = str(trade.get("stream") or "").strip()[:100]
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
                    "SELECT symbol, stream FROM trades WHERE status IN ('OPEN', 'PENDING', 'UNKNOWN')"
                ).fetchall()
                if any(r["symbol"] == symbol and (r["stream"] or "") == stream for r in rows):
                    suffix = f" (stream {stream})" if stream else ""
                    raise RiskError(f"An open position already exists for {symbol}{suffix}.")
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
                    "status, fee, source, client_order_id, stream, mode) "
                    "VALUES (?, ?, ?, ?, NULL, ?, ?, ?, 'PENDING', 0, ?, ?, ?, ?)",
                    (_now(), symbol, trade["side"], float(trade["qty"]),
                     trade.get("planned_price"), float(trade["stop"]), trade.get("tp"),
                     trade.get("source", ""), cid, stream or None, self.cfg.mode),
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

    def set_protection(self, trade_id: int, stop_order_id: Optional[str] = None,
                       tp_order_id: Optional[str] = None) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE trades SET stop_order_id = COALESCE(?, stop_order_id), "
                "tp_order_id = COALESCE(?, tp_order_id) WHERE id = ?",
                (stop_order_id, tp_order_id, int(trade_id)),
            )

    def mark_unknown_partial(self, trade_id: int, fill_price: float, filled_qty: float,
                             stop_order_id: Optional[str], tp_order_id: Optional[str],
                             detail: str = "") -> None:
        """Partially filled order still open: keep the fill and protection IDs."""
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE trades SET status = 'UNKNOWN', entry = ?, qty = ?, fill_qty = ?, "
                "stop_order_id = COALESCE(?, stop_order_id), "
                "tp_order_id = COALESCE(?, tp_order_id) WHERE id = ?",
                (float(fill_price), float(filled_qty), float(filled_qty),
                 stop_order_id, tp_order_id, int(trade_id)),
            )
            conn.execute(
                "INSERT INTO audit_log (ts, action, detail) VALUES (?, ?, ?)",
                (_now(), "order_unknown", f"id={trade_id} {detail}"[:1000]),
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

def _ex_symbol(cfg: Config, symbol: str) -> str:
    """Exchange symbol for the configured market type (swap = USDT-M perp)."""
    return ccxt_symbol(symbol, getattr(cfg, "market_type", "swap"))


def _testnet_exchange(cfg: Config):
    if cfg.mode != "testnet":
        return None
    if not cfg.testnet_approved:
        raise RiskError("Testnet mode needs VPOFA_EXEC_APPROVE_TESTNET=YES.")
    if not cfg.api_key or not cfg.api_secret:
        raise RiskError("Testnet mode needs VPOFA_API_KEY and VPOFA_API_SECRET.")
    import ccxt
    ex = getattr(ccxt, cfg.exchange_name)({
        "apiKey": cfg.api_key,
        "secret": cfg.api_secret,
        "enableRateLimit": True,
        "options": {"defaultType": getattr(cfg, "market_type", "swap")},
    })
    ex.set_sandbox_mode(True)   # Sandbox URLs only. Live trading is not implemented.
    return ex


def _testnet_reference_price(cfg: Config, symbol: str) -> Optional[float]:
    try:
        ex = _testnet_exchange(cfg)
        ticker = ex.fetch_ticker(_ex_symbol(cfg, symbol))
        last = ticker.get("last") or ticker.get("close")
        return float(last) if last else None
    except Exception as exc:
        log.warning("Testnet ticker failed: %s", exc)
        return None


def _exchange_client_id(client_order_id: str) -> str:
    """Deterministic exchange-safe client order id (<= 36 chars, alnum)."""
    raw = str(client_order_id or "")
    return "vp" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:30]


def _testnet_place(cfg: Config, symbol: str, side: str, qty: float,
                   client_order_id: Optional[str] = None) -> dict[str, Any]:
    ex = _testnet_exchange(cfg)
    sym = _ex_symbol(cfg, symbol)
    params: dict[str, Any] = {}
    if client_order_id:
        params["newClientOrderId"] = _exchange_client_id(client_order_id)
    try:
        order = ex.create_order(sym, "market", side.lower(), qty, None, params or None)
    except TypeError:
        # Simple fake/legacy client without the params argument.
        order = ex.create_order(sym, "market", side.lower(), qty)
    price = order.get("average") or order.get("price")
    if not price:
        ticker = ex.fetch_ticker(sym)
        price = ticker.get("last")
    if not price:
        raise RiskError("Testnet order filled but no fill price was returned.")
    filled_raw = order.get("filled")
    try:
        filled = float(filled_raw) if filled_raw not in (None, "") else float(qty)
    except (TypeError, ValueError):
        filled = float(qty)
    return {
        "price": float(price),
        "raw_id": order.get("id"),
        "qty": filled,
        "status": str(order.get("status") or "closed").lower(),
    }


def _testnet_protect(cfg: Config, symbol: str, side: str, qty: float,
                     trigger_price: float, order_type: str,
                     client_order_id: Optional[str] = None) -> str:
    """v4.3.1 (C4): reduce-only protective order on the exchange."""
    ex = _testnet_exchange(cfg)
    close_side = "sell" if str(side).upper() == "BUY" else "buy"
    params: dict[str, Any] = {"stopPrice": float(trigger_price), "reduceOnly": True}
    if client_order_id:
        params["newClientOrderId"] = _exchange_client_id(client_order_id)
    order = ex.create_order(_ex_symbol(cfg, symbol), order_type, close_side, qty, None, params)
    oid = order.get("id")
    if not oid:
        raise RiskError(f"Protective {order_type} order returned no id.")
    return str(oid)


def _testnet_cancel(cfg: Config, symbol: str, order_id: Optional[str]) -> None:
    if not order_id:
        return
    try:
        ex = _testnet_exchange(cfg)
        ex.cancel_order(order_id, _ex_symbol(cfg, symbol))
    except Exception as exc:
        log.warning("Cancel order %s failed: %s", order_id, exc)


def _testnet_close_position(cfg: Config, symbol: str, side: str, qty: float) -> dict[str, Any]:
    """Reduce-only market close (used for exits, risk breaches and protection failure)."""
    ex = _testnet_exchange(cfg)
    close_side = "sell" if str(side).upper() == "BUY" else "buy"
    return ex.create_order(
        _ex_symbol(cfg, symbol), "market", close_side, qty, None, {"reduceOnly": True}
    )


def _confirmed_close_fill(order: Any) -> float:
    """Return the exchange fill price only when the exchange confirms the close."""
    if not isinstance(order, dict):
        raise RiskError("Exchange returned no close result.")
    status = str(order.get("status") or "").lower()
    px = order.get("average") or order.get("price")
    filled = order.get("filled")
    try:
        filled_qty = float(filled) if filled not in (None, "") else None
    except (TypeError, ValueError):
        filled_qty = None
    if status not in ("closed", "filled") or not px or (
            filled_qty is not None and filled_qty <= 0):
        raise RiskError(
            f"Exchange did not confirm the close (status={status or 'unknown'})."
        )
    return float(px)


def _testnet_qty(cfg: Config, symbol: str, qty: float, ref_price: float) -> float:
    """Round size to exchange precision and enforce minimum amount/cost.

    Tolerant of simple fake/legacy clients that do not expose market specs.
    """
    try:
        ex = _testnet_exchange(cfg)
    except Exception:
        return float(qty)
    out = float(qty)
    try:
        if hasattr(ex, "amount_to_precision"):
            out = float(ex.amount_to_precision(_ex_symbol(cfg, symbol), out))
    except Exception as exc:
        log.warning("amount_to_precision failed for %s: %s", symbol, exc)
    try:
        markets = None
        if isinstance(getattr(ex, "markets", None), dict) and ex.markets:
            markets = ex.markets
        elif hasattr(ex, "load_markets"):
            markets = ex.load_markets()
        if isinstance(markets, dict) and markets:
            market = (markets.get(_ex_symbol(cfg, symbol)) or markets.get(symbol)
                      or markets.get(ccxt_symbol(symbol, "swap")) or {})
            limits = market.get("limits") or {}
            min_amount = (limits.get("amount") or {}).get("min")
            min_cost = (limits.get("cost") or {}).get("min")
            if min_amount is not None and out < float(min_amount) - 1e-12:
                raise RiskError(
                    f"Order size {out} is below the exchange minimum amount {min_amount}."
                )
            if min_cost is not None and ref_price > 0 and out * float(ref_price) < float(min_cost) - 1e-9:
                raise RiskError(
                    f"Order value {out * float(ref_price):.2f} is below the exchange minimum {min_cost}."
                )
    except RiskError:
        raise
    except Exception as exc:
        log.warning("Market spec check failed for %s: %s", symbol, exc)
    if out <= 0:
        raise RiskError("Order size rounded to zero by exchange precision.")
    return out


# ── SERVICE ──────────────────────────────────────────────────────────────────

class ExecutionService:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.store = Store(cfg)
        self.risk = RiskEngine(cfg, self.store)
        self._proc_lock = threading.Lock()

    # Read endpoints
    def state(self) -> dict[str, Any]:
        acc = self.store.account()
        return {
            "mode": self.cfg.mode,
            "market_type": self.cfg.market_type,
            "server_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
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
            if self.cfg.mode == "testnet":
                qty = _testnet_qty(self.cfg, symbol, qty, est)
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
                "stream": str(body.get("stream") or "").strip()[:100],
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
        try:
            if self.cfg.mode == "testnet":
                fill = _testnet_place(self.cfg, symbol, side, qty, cid or None)
                fill_price = float(fill["price"])
                filled_qty = float(fill["qty"])
                exchange_order_id = fill.get("raw_id")
                fill_status = str(fill.get("status", "closed"))
            else:
                fill_price = est
                filled_qty = qty
                exchange_order_id = None
                fill_status = "closed"
        except RiskError as exc:
            self.store.mark_status(trade_id, "FAILED", f"exchange: {exc}")
            return 400, {"ok": False, "reason": str(exc), "trade_id": trade_id}
        except Exception as exc:
            log.exception("Exchange order failed")
            self.store.mark_status(trade_id, "FAILED", f"exchange: {exc}")
            return 500, {"ok": False, "reason": f"Exchange order failed: {exc}", "trade_id": trade_id}

        partial = filled_qty < qty - 1e-9
        if filled_qty <= 0:
            self.store.mark_status(trade_id, "FAILED", f"no fill (status={fill_status})")
            return 500, {"ok": False, "reason": "Order returned no filled quantity.",
                         "trade_id": trade_id}
        if fill_status not in ("closed", "filled"):
            # Partial or still-open order. A real position may already exist,
            # so place protection for the filled part before blocking the row
            # (status UNKNOWN still holds the slot until a person checks it).
            stop_order_id = None
            tp_order_id = None
            if self.cfg.mode == "testnet" and filled_qty > 0:
                actual_risk = filled_qty * abs(float(fill_price) - stop)
                if actual_risk > self.cfg.max_risk_usd + 1e-9:
                    try:
                        _testnet_close_position(self.cfg, symbol, side, filled_qty)
                    except Exception as exc:
                        self.store.set_halted(True)
                        log.error("Emergency close of partial fill failed: %s", exc)
                    self.store.mark_status(
                        trade_id, "FAILED",
                        f"partial fill risk ${actual_risk:.2f} > ${self.cfg.max_risk_usd:.2f}; closed",
                    )
                    return 400, {
                        "ok": False,
                        "reason": (f"Partial fill risk ${actual_risk:.2f} exceeds max risk "
                                   f"${self.cfg.max_risk_usd:.2f}. Position closed."),
                        "trade_id": trade_id,
                    }
                try:
                    stop_order_id = _testnet_protect(
                        self.cfg, symbol, side, filled_qty, stop, "STOP_MARKET",
                        (cid or f"t{trade_id}") + ":sl",
                    )
                except Exception as exc:
                    log.error("Protective stop for partial fill failed: %s", exc)
                    try:
                        _testnet_close_position(self.cfg, symbol, side, filled_qty)
                    except Exception as exc2:
                        log.error("Emergency close after stop failure failed: %s", exc2)
                    self.store.set_halted(True)
                    self.store.mark_status(
                        trade_id, "FAILED",
                        f"partial fill stop failed: {exc}; emergency close; kill switch",
                    )
                    return 500, {
                        "ok": False,
                        "reason": (f"Protective stop failed for the partial fill: {exc}. "
                                   f"Position closed and kill switch set."),
                        "trade_id": trade_id,
                    }
                if tp is not None:
                    try:
                        tp_order_id = _testnet_protect(
                            self.cfg, symbol, side, filled_qty, tp, "TAKE_PROFIT_MARKET",
                            (cid or f"t{trade_id}") + ":tp",
                        )
                    except Exception as exc:
                        self.store.audit("tp_order_failed", f"id={trade_id} partial {exc}")
            self.store.mark_unknown_partial(
                trade_id, float(fill_price), filled_qty, stop_order_id, tp_order_id,
                f"fill status={fill_status} filled={filled_qty}/{qty}",
            )
            return 200, {"ok": True, "unknown": True,
                         "trade": self.store.trade_by_id(trade_id), "limits": self.cfg.limits()}

        fee = filled_qty * fill_price * self.cfg.fee_pct
        stop_order_id = None
        tp_order_id = None
        if self.cfg.mode == "testnet":
            # v4.3.1 (C5): check real fill risk; reduce or close when over budget.
            actual_risk = filled_qty * abs(fill_price - stop)
            if actual_risk > self.cfg.max_risk_usd + 1e-9:
                try:
                    _testnet_close_position(self.cfg, symbol, side, filled_qty)
                except Exception as exc:
                    self.store.set_halted(True)
                    log.error("Emergency close failed: %s", exc)
                self.store.mark_status(
                    trade_id, "FAILED",
                    f"fill risk ${actual_risk:.2f} > ${self.cfg.max_risk_usd:.2f}; closed",
                )
                return 400, {
                    "ok": False,
                    "reason": (f"Fill risk ${actual_risk:.2f} exceeds max risk "
                               f"${self.cfg.max_risk_usd:.2f}. Position closed."),
                    "trade_id": trade_id,
                }
            # v4.3.1 (C4): protective stop on the exchange first. Never leave
            # a position open without a stop.
            try:
                stop_order_id = _testnet_protect(
                    self.cfg, symbol, side, filled_qty, stop, "STOP_MARKET",
                    (cid or f"t{trade_id}") + ":sl",
                )
            except Exception as exc:
                log.error("Protective stop failed: %s", exc)
                try:
                    _testnet_close_position(self.cfg, symbol, side, filled_qty)
                except Exception as exc2:
                    log.error("Emergency close after stop failure failed: %s", exc2)
                self.store.set_halted(True)
                self.store.mark_status(
                    trade_id, "FAILED", f"protective stop failed: {exc}; emergency close; kill switch",
                )
                return 500, {
                    "ok": False,
                    "reason": (f"Protective stop failed: {exc}. "
                               f"Position closed and kill switch set."),
                    "trade_id": trade_id,
                }
            if tp is not None:
                try:
                    tp_order_id = _testnet_protect(
                        self.cfg, symbol, side, filled_qty, tp, "TAKE_PROFIT_MARKET",
                        (cid or f"t{trade_id}") + ":tp",
                    )
                except Exception as exc:
                    self.store.audit("tp_order_failed", f"id={trade_id} {exc}")

        self.store.mark_filled(trade_id, fill_price, filled_qty, fee, exchange_order_id,
                               stop_order_id, tp_order_id)
        detail = f"id={trade_id} {side} {filled_qty} {symbol} @ {fill_price} stop={stop}"
        if partial:
            detail += f" (partial fill {filled_qty}/{qty})"
        self.store.audit("order_filled", detail)
        trade = self.store.trade_by_id(trade_id)
        return 200, {"ok": True, "trade": trade, "limits": self.cfg.limits()}

    # v4.3.1 (M9): restart / on-demand reconciliation.
    def reconcile(self) -> dict[str, Any]:
        """Match PENDING and OPEN rows with the exchange state."""
        mismatches: list[dict[str, Any]] = []
        if self.cfg.mode == "testnet":
            try:
                ex = _testnet_exchange(self.cfg)
            except Exception as exc:
                self.store.audit("reconcile_mismatch", f"exchange unavailable: {exc}")
                return {"ok": False, "reason": str(exc), "mismatches": []}
            for t in self.store.trades_with_status("PENDING"):
                cid = t.get("client_order_id") or ""
                try:
                    if not cid:
                        raise RiskError("PENDING order has no client_order_id")
                    order = ex.fetch_order(
                        None, _ex_symbol(self.cfg, t["symbol"]),
                        params={"origClientOrderId": _exchange_client_id(cid)},
                    )
                except Exception as exc:
                    self.store.audit("reconcile_mismatch", f"id={t['id']} fetch failed: {exc}")
                    mismatches.append({"id": t["id"], "issue": str(exc)})
                    continue
                status = str(order.get("status") or "").lower()
                filled = float(order.get("filled") or 0.0)
                price = order.get("average") or order.get("price")
                if status in ("closed", "filled") and filled > 0 and price:
                    self.store.mark_filled(
                        t["id"], float(price), filled,
                        filled * float(price) * self.cfg.fee_pct, order.get("id"),
                    )
                    self.store.audit("reconcile_filled", f"id={t['id']}")
                elif status in ("canceled", "cancelled", "rejected", "expired"):
                    new_status = "CANCELLED" if status in ("canceled", "cancelled") else "FAILED"
                    self.store.mark_status(t["id"], new_status, f"reconcile: {status}")
                else:
                    self.store.audit("reconcile_mismatch", f"id={t['id']} status={status} filled={filled}")
                    mismatches.append({"id": t["id"], "status": status, "filled": filled})
            for t in self.store.trades_with_status("OPEN"):
                sym_x = _ex_symbol(self.cfg, t["symbol"])
                stop_id = t.get("stop_order_id")
                if not stop_id:
                    self.store.audit("reconcile_mismatch", f"id={t['id']} OPEN without stop_order_id")
                    mismatches.append({"id": t["id"], "issue": "no protective stop order"})
                else:
                    try:
                        stop_order = ex.fetch_order(stop_id, sym_x)
                    except Exception as exc:
                        self.store.audit("reconcile_mismatch", f"id={t['id']} stop fetch failed: {exc}")
                        mismatches.append({"id": t["id"], "issue": str(exc)})
                        stop_order = {}
                    s_status = str(stop_order.get("status") or "").lower()
                    if s_status in ("closed", "filled"):
                        fill_px = stop_order.get("average") or stop_order.get("price") or t["stop"]
                        try:
                            self.store.close_trade(t["id"], float(fill_px), "SL")
                            _testnet_cancel(self.cfg, t["symbol"], t.get("tp_order_id"))
                            self.store.audit("reconcile_closed", f"id={t['id']} stop filled at {fill_px}")
                        except Exception as exc:
                            self.store.audit("reconcile_mismatch", f"id={t['id']} close failed: {exc}")
                            mismatches.append({"id": t["id"], "issue": str(exc)})
                        continue
                # Target order may fill on the exchange while the row is OPEN.
                tp_id = t.get("tp_order_id")
                if not tp_id:
                    continue
                try:
                    tp_order = ex.fetch_order(tp_id, sym_x)
                except Exception as exc:
                    self.store.audit("reconcile_mismatch", f"id={t['id']} tp fetch failed: {exc}")
                    mismatches.append({"id": t["id"], "issue": str(exc)})
                    continue
                tp_status = str(tp_order.get("status") or "").lower()
                if tp_status in ("closed", "filled"):
                    fill_px = tp_order.get("average") or tp_order.get("price") or t.get("tp")
                    if fill_px:
                        try:
                            self.store.close_trade(t["id"], float(fill_px), "TP")
                            _testnet_cancel(self.cfg, t["symbol"], stop_id)
                            self.store.audit("reconcile_closed", f"id={t['id']} tp filled at {fill_px}")
                        except Exception as exc:
                            self.store.audit("reconcile_mismatch", f"id={t['id']} close failed: {exc}")
                            mismatches.append({"id": t["id"], "issue": str(exc)})
        else:
            # Paper mode: a PENDING row with no exchange fills at the planned price.
            for t in self.store.trades_with_status("PENDING"):
                px = t.get("planned_price") or t.get("entry")
                if px:
                    qty = float(t["qty"])
                    self.store.mark_filled(
                        t["id"], float(px), qty, qty * float(px) * self.cfg.fee_pct, None,
                    )
                    self.store.audit("reconcile_filled", f"id={t['id']} paper planned price")
                else:
                    self.store.mark_status(t["id"], "FAILED", "reconcile: no price")
        return {"ok": True, "mismatches": mismatches}

    def _confirm_testnet_exits(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Close OPEN rows only after the exchange confirms a protective fill.

        Used by testnet /mark. It never closes a row from candle high/low
        data. A row stays OPEN when the exchange order is still open, missing
        or cannot be read.
        """
        closed: list[dict[str, Any]] = []
        mismatches: list[dict[str, Any]] = []
        try:
            ex = _testnet_exchange(self.cfg)
        except Exception as exc:
            return [], [{"issue": f"exchange unavailable: {exc}"}]
        for t in self.store.trades_with_status("OPEN"):
            sym_x = _ex_symbol(self.cfg, t["symbol"])
            found: Optional[tuple[str, float]] = None
            for oid, reason in ((t.get("stop_order_id"), "SL"),
                                (t.get("tp_order_id"), "TP")):
                if not oid:
                    continue
                try:
                    order = ex.fetch_order(oid, sym_x)
                except Exception as exc:
                    mismatches.append({"id": t["id"], "issue": f"fetch {reason} failed: {exc}"})
                    continue
                status = str((order or {}).get("status") or "").lower()
                if status in ("closed", "filled"):
                    px = (order.get("average") or order.get("price")
                          or (t["stop"] if reason == "SL" else t.get("tp")))
                    if px:
                        found = (reason, float(px))
                        break
            if found is None:
                continue
            reason, px = found
            try:
                closed.append(self.store.close_trade(t["id"], px, reason))
                if reason == "SL":
                    _testnet_cancel(self.cfg, t["symbol"], t.get("tp_order_id"))
                else:
                    _testnet_cancel(self.cfg, t["symbol"], t.get("stop_order_id"))
                self.store.audit(
                    "exchange_confirmed_exit", f"id={t['id']} {reason} fill={px}"
                )
            except Exception as exc:
                mismatches.append({"id": t["id"], "issue": f"close failed: {exc}"})
        return closed, mismatches

    # POST /mark
    def mark(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Mark open positions. Optional ``bars`` = {stream_or_symbol: {high, low}}.

        Paper: with a bar, the stop is checked first, then the target (same
        as the backtest). Without a bar, the old close-price check runs.
        Testnet: bars never close a row in the database. Only an exchange
        confirmation of the protective stop/take-profit fill closes a row.
        """
        if self.cfg.mode == "testnet":
            closed, mismatches = self._confirm_testnet_exits()
            if closed:
                self.store.audit("mark_closed", json.dumps(
                    [{"id": c["id"], "reason": c["exit_reason"]} for c in closed]
                ))
            return 200, {"ok": True, "closed": closed,
                         "open_positions": self.store.open_trades(),
                         "confirmed_by_exchange": True, "mismatches": mismatches}
        prices = body.get("prices") or {}
        if not isinstance(prices, dict):
            return 400, {"ok": False, "reason": "prices must be an object {symbol: price}."}
        bars = body.get("bars") or {}
        if not isinstance(bars, dict):
            bars = {}
        exclude_raw = body.get("exclude_ids") or []
        try:
            exclude_ids = {int(x) for x in exclude_raw}
        except (TypeError, ValueError):
            exclude_ids = set()
        closed: list[dict[str, Any]] = []
        for t in self.store.open_trades():
            if t["status"] != "OPEN":
                continue
            # A position opened on the current bar is managed from the next bar on.
            if int(t["id"]) in exclude_ids:
                continue
            reason = None
            exit_price = None
            key_stream = str(t.get("stream") or "")
            bar = bars.get(key_stream) if key_stream else None
            if bar is None:
                bar = bars.get(t["symbol"])
            bar_hi = bar_lo = None
            if isinstance(bar, dict):
                try:
                    bar_hi, bar_lo = float(bar["high"]), float(bar["low"])
                except (KeyError, TypeError, ValueError):
                    bar_hi = bar_lo = None
            if bar_hi is not None and bar_lo is not None:
                if t["side"] == "BUY":
                    if bar_lo <= t["stop"]:
                        reason, exit_price = "SL", float(t["stop"])
                    elif t["tp"] is not None and bar_hi >= t["tp"]:
                        reason, exit_price = "TP", float(t["tp"])
                else:
                    if bar_hi >= t["stop"]:
                        reason, exit_price = "SL", float(t["stop"])
                    elif t["tp"] is not None and bar_lo <= t["tp"]:
                        reason, exit_price = "TP", float(t["tp"])
            else:
                px_raw = prices.get(t["symbol"])
                if px_raw is None:
                    continue
                try:
                    px = float(px_raw)
                except (TypeError, ValueError):
                    continue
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
        return 200, {"ok": True, "closed": closed, "open_positions": self.store.open_trades()}

    # POST /close
    def close(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            trade_id = int(body["trade_id"])
            price = float(body["price"])
            if price <= 0:
                raise ValueError("price must be > 0.")
            reason = str(body.get("reason") or "MANUAL").upper()
            if reason not in ("MANUAL", "TIME_EXIT", "RISK_HALT", "SIGNAL_EXIT"):
                raise ValueError("reason must be MANUAL, TIME_EXIT, RISK_HALT or SIGNAL_EXIT.")
            if self.cfg.mode == "testnet":
                t = self.store.trade_by_id(trade_id)
                if t is None or t.get("status") != "OPEN":
                    raise ValueError("Open trade not found.")
                try:
                    fill = _testnet_close_position(
                        self.cfg, t["symbol"], t["side"], float(t.get("qty") or 0.0)
                    )
                    price = _confirmed_close_fill(fill)
                    _testnet_cancel(self.cfg, t["symbol"], t.get("stop_order_id"))
                    _testnet_cancel(self.cfg, t["symbol"], t.get("tp_order_id"))
                except Exception as exc:
                    self.store.audit(
                        "reconcile_mismatch", f"close id={trade_id} exchange failed: {exc}"
                    )
                    return 502, {"ok": False, "reason": f"Exchange close failed: {exc}",
                                 "trade_id": trade_id}
            closed = self.store.close_trade(trade_id, price, reason)
        except (KeyError, TypeError, ValueError) as exc:
            self.store.audit("close_rejected", str(exc))
            return 400, {"ok": False, "reason": str(exc)}
        self.store.audit("close_manual", f"id={trade_id} price={price} reason={reason} pnl={closed['pnl']}")
        return 200, {"ok": True, "trade": closed}

    # POST /kill
    def kill(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.store.set_halted(True)
        closed: list[dict[str, Any]] = []
        if body.get("close_all"):
            prices = body.get("prices") or {}
            for t in self.store.open_trades():
                if t["status"] != "OPEN":
                    self.store.mark_status(t["id"], "CANCELLED", "kill switch")
                    continue
                px = prices.get(t["symbol"], t["entry"])
                try:
                    if self.cfg.mode == "testnet":
                        fill = _testnet_close_position(
                            self.cfg, t["symbol"], t["side"], float(t.get("qty") or 0.0)
                        )
                        px = _confirmed_close_fill(fill)
                        _testnet_cancel(self.cfg, t["symbol"], t.get("stop_order_id"))
                        _testnet_cancel(self.cfg, t["symbol"], t.get("tp_order_id"))
                    closed.append(self.store.close_trade(t["id"], float(px), "KILL"))
                except Exception as exc:
                    log.warning("kill close failed: %s", exc)
        self.store.audit("kill_switch", f"close_all={bool(body.get('close_all'))}")
        return 200, {"ok": True, "halted": True, "closed": closed}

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
        server_version = "VPOFAExec/4.5"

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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Stopping execution service.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
