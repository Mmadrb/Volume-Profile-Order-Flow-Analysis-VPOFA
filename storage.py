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
CREATE TABLE IF NOT EXISTS kronos_forecasts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    tf               TEXT NOT NULL,
    asof             TEXT NOT NULL,
    pred_len         INTEGER NOT NULL,
    model            TEXT NOT NULL DEFAULT '',
    revision         TEXT NOT NULL DEFAULT '',
    lookback         INTEGER NOT NULL DEFAULT 0,
    samples          INTEGER NOT NULL DEFAULT 0,
    temperature      REAL NOT NULL DEFAULT 0,
    top_p            REAL NOT NULL DEFAULT 0,
    expected_ret_pct REAL,
    up_prob          REAL,
    uncertainty_pct  REAL,
    edge             REAL,
    features_json    TEXT,
    realized_ret_pct REAL,
    realized_at      TEXT,
    UNIQUE(symbol, tf, asof, pred_len, model, revision, lookback, samples, temperature, top_p)
);
"""


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(_SCHEMA)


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


# ── KRONOS FORECASTS (v4.3, key extended in v4.3.1) ───────────────────────────

# v4.3.1: settings that change a forecast are part of the unique key, so a
# forecast with other lookback / samples / temperature / top_p / revision is
# stored as a separate row instead of being silently ignored.
KRONOS_SETTINGS_COLS = ("model", "revision", "lookback", "samples", "temperature", "top_p")

_KRONOS_COLS = (
    "created_at", "symbol", "tf", "asof", "pred_len", "model",
    "revision", "lookback", "samples", "temperature", "top_p",
    "expected_ret_pct", "up_prob", "uncertainty_pct", "edge", "features_json",
)


def kronos_settings_key(record: dict[str, Any]) -> str:
    """Stable text key for one forecast settings combination."""
    def _f(v: Any) -> str:
        try:
            return f"{float(v):g}"
        except (TypeError, ValueError):
            return ""
    return "|".join([
        str(record.get("model") or ""),
        str(record.get("revision") or ""),
        str(int(record.get("lookback") or 0)),
        str(int(record.get("samples") or 0)),
        _f(record.get("temperature") or 0),
        _f(record.get("top_p") or 0),
    ])


def _create_kronos_table(conn: sqlite3.Connection, name: str = "kronos_forecasts") -> None:
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {name} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
        "symbol TEXT NOT NULL, tf TEXT NOT NULL, asof TEXT NOT NULL, "
        "pred_len INTEGER NOT NULL, model TEXT NOT NULL DEFAULT '', "
        "revision TEXT NOT NULL DEFAULT '', lookback INTEGER NOT NULL DEFAULT 0, "
        "samples INTEGER NOT NULL DEFAULT 0, temperature REAL NOT NULL DEFAULT 0, "
        "top_p REAL NOT NULL DEFAULT 0, "
        "expected_ret_pct REAL, up_prob REAL, uncertainty_pct REAL, edge REAL, "
        "features_json TEXT, realized_ret_pct REAL, realized_at TEXT, "
        "UNIQUE(symbol, tf, asof, pred_len, model, revision, lookback, samples, temperature, top_p))"
    )


def _ensure_kronos_table(conn: sqlite3.Connection) -> None:
    """Create the table, or rebuild an old table (v4.3 key) with the new columns."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='kronos_forecasts'"
    ).fetchone()
    if row is None:
        _create_kronos_table(conn)
        return
    cols = {r[1] for r in conn.execute("PRAGMA table_info(kronos_forecasts)").fetchall()}
    if set(KRONOS_SETTINGS_COLS).issubset(cols):
        return
    # Migration: new table, copy old rows with defaults, drop old, rename.
    old_cols = [
        "id", "created_at", "symbol", "tf", "asof", "pred_len", "model",
        "expected_ret_pct", "up_prob", "uncertainty_pct", "edge", "features_json",
        "realized_ret_pct", "realized_at",
    ]
    conn.execute("DROP TABLE IF EXISTS kronos_forecasts_v431")
    _create_kronos_table(conn, "kronos_forecasts_v431")
    have = [c for c in old_cols if c in cols]
    select = []
    for c in have:
        if c == "model":
            select.append("COALESCE(model, '') AS model")
        else:
            select.append(c)
    conn.execute(
        f"INSERT INTO kronos_forecasts_v431 ({', '.join(have)}) SELECT {', '.join(select)} "
        "FROM kronos_forecasts"
    )
    conn.execute("DROP TABLE kronos_forecasts")
    conn.execute("ALTER TABLE kronos_forecasts_v431 RENAME TO kronos_forecasts")


def add_kronos_forecast(record: dict[str, Any]) -> int:
    """Store one forecast. A duplicate with the same full key is ignored."""
    values = [record.get(c) for c in _KRONOS_COLS]
    if values[0] is None:
        values[0] = _now()
    if values[5] is None:
        values[5] = ""
    for i, default in ((6, ""), (7, 0), (8, 0), (9, 0.0), (10, 0.0)):
        if values[i] is None:
            values[i] = default
    with get_conn() as conn:
        _ensure_kronos_table(conn)
        conn.execute(
            f"INSERT OR IGNORE INTO kronos_forecasts ({', '.join(_KRONOS_COLS)}) "
            f"VALUES ({', '.join('?' for _ in _KRONOS_COLS)})",
            values,
        )
        row = conn.execute(
            "SELECT id FROM kronos_forecasts WHERE symbol = ? AND tf = ? "
            "AND asof = ? AND pred_len = ? AND model = ? AND revision = ? "
            "AND lookback = ? AND samples = ? AND temperature = ? AND top_p = ?",
            (record.get("symbol"), record.get("tf"), record.get("asof"),
             record.get("pred_len"), values[5], values[6], int(values[7]),
             int(values[8]), float(values[9]), float(values[10])),
        ).fetchone()
    return int(row["id"]) if row else 0


def update_kronos_realized(forecast_id: int, realized_ret_pct: float) -> None:
    with get_conn() as conn:
        _ensure_kronos_table(conn)
        conn.execute(
            "UPDATE kronos_forecasts SET realized_ret_pct = ?, realized_at = ? "
            "WHERE id = ?",
            (float(realized_ret_pct), _now(), int(forecast_id)),
        )


def list_kronos_forecasts(
    symbol: Optional[str] = None,
    tf: Optional[str] = None,
    limit: int = 1000,
    only_unevaluated: bool = False,
    settings: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """List forecasts. ``settings`` limits rows to one settings combination.

    Every row carries ``settings_key`` (see ``kronos_settings_key``) so that
    scores from different settings are never mixed.
    """
    clauses: list[str] = []
    params: list[Any] = []
    if symbol:
        clauses.append("symbol = ?")
        params.append(symbol)
    if tf:
        clauses.append("tf = ?")
        params.append(tf)
    if only_unevaluated:
        clauses.append("realized_ret_pct IS NULL")
    if settings:
        for col in KRONOS_SETTINGS_COLS:
            if col in settings and settings[col] is not None:
                clauses.append(f"{col} = ?")
                params.append(settings[col])
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    with get_conn() as conn:
        _ensure_kronos_table(conn)
        rows = conn.execute(
            f"SELECT * FROM kronos_forecasts{where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["settings_key"] = kronos_settings_key(d)
        out.append(d)
    return out
