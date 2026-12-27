"""SQLite storage for VPOFA: users, paper trades, training runs, audit log.

v4.2: The dashboard stores its data here instead of only in browser session.
Every function opens a short-lived connection, so it is safe for Streamlit.

Environment:
  VPOFA_DB_PATH  Optional path for the database file.
                 Default: <project folder>/data/vpofa.db
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PBKDF2_ITERATIONS = 200_000
MIN_PASSWORD_LEN = 8
MAX_FAILED_LOGINS = 10
LOCKOUT_MINUTES = 15


def db_path() -> Path:
    override = os.environ.get("VPOFA_DB_PATH")
    if override:
        path = Path(override)
    else:
        path = Path(__file__).resolve().parent / "data" / "vpofa.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    role          TEXT NOT NULL DEFAULT 'trader',
    salt          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_trades (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    username  TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    symbol    TEXT NOT NULL,
    tf        TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry     REAL NOT NULL,
    stop      REAL NOT NULL,
    tp1       REAL NOT NULL,
    rr        REAL,
    ml_score  REAL,
    ml_size   REAL,
    tier      TEXT,
    level     TEXT,
    outcome   TEXT NOT NULL DEFAULT 'OPEN',
    pnl_pct   REAL,
    regime    TEXT
);
CREATE TABLE IF NOT EXISTS training_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL,
    timestamp  TEXT NOT NULL,
    symbol     TEXT NOT NULL,
    timeframe  TEXT NOT NULL,
    label_type TEXT,
    folds      INTEGER,
    features   INTEGER,
    accuracy   REAL,
    ic         REAL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    username  TEXT,
    action    TEXT NOT NULL,
    detail    TEXT
);
"""


def init_db() -> None:
    """Create current tables and remove only the obsolete legacy forecast table.

    The migration is intentionally narrow: unrelated user, trade, training, and
    audit data are preserved. SQLite's DROP TABLE is transactional in this
    context and is idempotent for already-clean databases.
    """
    with get_conn() as conn:
        conn.executescript(_SCHEMA)
        conn.execute("DROP TABLE IF EXISTS kronos_forecasts")


# ── PASSWORDS / USERS ────────────────────────────────────────────────────────

def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _clean_username(username: str) -> str:
    return (username or "").strip().lower()


def create_user(username: str, password: str, role: str = "trader") -> int:
    """Create a user. Raises ValueError on bad input or duplicate name."""
    name = _clean_username(username)
    if not name or len(name) > 40:
        raise ValueError("Username must be 1 to 40 characters.")
    if len(password or "") < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must have at least {MIN_PASSWORD_LEN} characters.")
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, role, salt, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, role, salt, pw_hash, _now()),
            )
            return int(cur.lastrowid)
    except sqlite3.IntegrityError:
        raise ValueError("Username already exists.")


def list_users() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, role, created_at FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def _recent_failed_logins(username: str) -> int:
    cutoff = datetime.now(timezone.utc).timestamp() - LOCKOUT_MINUTES * 60
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT timestamp FROM audit_log WHERE action = 'login_fail' AND username = ?",
            (username,),
        ).fetchall()
    count = 0
    for row in rows:
        try:
            ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S UTC")
            ts = ts.replace(tzinfo=timezone.utc)
            if ts.timestamp() >= cutoff:
                count += 1
        except ValueError:
            continue
    return count


def login(username: str, password: str) -> tuple[bool, str]:
    """Verify a login. Returns (ok, message). Locks after repeated failures."""
    name = _clean_username(username)
    if not name or not password:
        return False, "Enter a username and a password."
    if _recent_failed_logins(name) >= MAX_FAILED_LOGINS:
        return False, f"Too many failed logins. Try again in {LOCKOUT_MINUTES} minutes."
    with get_conn() as conn:
        row = conn.execute(
            "SELECT salt, password_hash FROM users WHERE username = ?", (name,),
        ).fetchone()
    ok = False
    if row is not None:
        candidate = _hash_password(password, row["salt"])
        ok = hmac.compare_digest(candidate, row["password_hash"])
    if ok:
        log_event(name, "login_ok", "")
        return True, ""
    log_event(name, "login_fail", "")
    return False, "Wrong username or password."


# ── AUDIT ────────────────────────────────────────────────────────────────────

def log_event(username: Optional[str], action: str, detail: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_log (timestamp, username, action, detail) VALUES (?, ?, ?, ?)",
            (_now(), username, action, detail[:1000]),
        )


def list_audit(username: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if username:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE username = ? ORDER BY id DESC LIMIT ?",
                (username, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


# ── PAPER TRADES ─────────────────────────────────────────────────────────────

_PAPER_COLS = (
    "timestamp", "symbol", "tf", "direction", "entry", "stop", "tp1", "rr",
    "ml_score", "ml_size", "tier", "level", "outcome", "pnl_pct", "regime",
)


def add_paper_trade(username: str, trade: dict[str, Any]) -> int:
    values = [trade.get(col) for col in _PAPER_COLS]
    if values[12] is None:
        values[12] = "OPEN"
    with get_conn() as conn:
        cur = conn.execute(
            f"INSERT INTO paper_trades (username, {', '.join(_PAPER_COLS)}) "
            f"VALUES (?, {', '.join('?' for _ in _PAPER_COLS)})",
            [username] + values,
        )
        return int(cur.lastrowid)


def update_paper_trade(
    username: str, trade_id: int, outcome: str, pnl_pct: Optional[float],
) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE paper_trades SET outcome = ?, pnl_pct = ? "
            "WHERE id = ? AND username = ?",
            (outcome, pnl_pct, int(trade_id), username),
        )


def list_paper_trades(username: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE username = ? ORDER BY id",
            (username,),
        ).fetchall()
    return [dict(r) for r in rows]


# ── TRAINING RUNS ────────────────────────────────────────────────────────────

_TRAIN_COLS = (
    "timestamp", "symbol", "timeframe", "label_type", "folds", "features",
    "accuracy", "ic",
)


def add_training_run(username: str, entry: dict[str, Any]) -> int:
    values = [entry.get(col) for col in _TRAIN_COLS]
    with get_conn() as conn:
        cur = conn.execute(
            f"INSERT INTO training_runs (username, {', '.join(_TRAIN_COLS)}) "
            f"VALUES (?, {', '.join('?' for _ in _TRAIN_COLS)})",
            [username] + values,
        )
        return int(cur.lastrowid)


def list_training_runs(username: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_runs WHERE username = ? ORDER BY id",
            (username,),
        ).fetchall()
    return [dict(r) for r in rows]
