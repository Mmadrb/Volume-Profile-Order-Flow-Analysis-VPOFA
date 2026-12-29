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
import json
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
CREATE TABLE IF NOT EXISTS experiments (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    experiment_id    TEXT NOT NULL UNIQUE,
    dataset_version  TEXT,
    symbols          TEXT,
    timeframes       TEXT,
    date_start       TEXT,
    date_end         TEXT,
    holdout_start    TEXT,
    features_json    TEXT,
    label_method     TEXT,
    model_type       TEXT,
    hyperparams_json TEXT,
    train_period     TEXT,
    validation_period TEXT,
    oos_period       TEXT,
    costs_json       TEXT,
    status           TEXT NOT NULL DEFAULT 'completed',
    results_json     TEXT,
    model_version    TEXT,
    logs_json        TEXT,
    created_by       TEXT
);
CREATE TABLE IF NOT EXISTS approvals (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    requested_by TEXT,
    action       TEXT NOT NULL,
    detail       TEXT,
    status       TEXT NOT NULL DEFAULT 'pending',
    decided_by   TEXT,
    decided_at   TEXT
);
"""


_SCHEMA_V45 = """
CREATE TABLE IF NOT EXISTS regime_snapshots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    regime_id     TEXT NOT NULL UNIQUE,
    stream        TEXT,
    symbol        TEXT,
    timeframe     TEXT,
    as_of         TEXT,
    regime        TEXT,
    confidence    REAL,
    uncertain     INTEGER DEFAULT 0,
    model_id      TEXT,
    model_type    TEXT,
    model_version TEXT,
    data_version  TEXT,
    context_json  TEXT
);
CREATE INDEX IF NOT EXISTS idx_regime_stream ON regime_snapshots(stream, as_of);
CREATE TABLE IF NOT EXISTS decision_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    decision_id      TEXT NOT NULL UNIQUE,
    stream           TEXT,
    symbol           TEXT,
    timeframe        TEXT,
    bar_open_ts      TEXT,
    action           TEXT,
    execution_status TEXT,
    trade_id         INTEGER,
    entry            REAL,
    stop             REAL,
    take_profit      REAL,
    qty              REAL,
    notional         REAL,
    risk_amount      REAL,
    regime_id        TEXT,
    regime           TEXT,
    regime_confidence REAL,
    reasons_json     TEXT,
    payload_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_decision_stream ON decision_records(stream, bar_open_ts);
CREATE TABLE IF NOT EXISTS pending_orders (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    decision_id   TEXT NOT NULL UNIQUE,
    stream        TEXT,
    symbol        TEXT,
    timeframe     TEXT,
    signal_bar_ts TEXT,
    status        TEXT NOT NULL DEFAULT 'pending',
    payload_json  TEXT,
    submitted_at  TEXT,
    trade_id      INTEGER,
    note          TEXT
);
CREATE TABLE IF NOT EXISTS trade_outcomes (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    outcome_id       TEXT NOT NULL UNIQUE,
    created_at       TEXT NOT NULL,
    trade_id         INTEGER NOT NULL UNIQUE,
    decision_id      TEXT,
    stream           TEXT,
    symbol           TEXT,
    timeframe        TEXT,
    side             TEXT,
    qty              REAL,
    entry_ts         TEXT,
    entry_price      REAL,
    exit_ts          TEXT,
    exit_price       REAL,
    exit_reason      TEXT,
    gross_pnl        REAL,
    fees             REAL,
    slippage_cost    REAL,
    funding          REAL,
    net_pnl          REAL,
    r_multiple       REAL,
    holding_bars     INTEGER,
    regime_id        TEXT,
    regime           TEXT,
    regime_confidence REAL,
    model_id         TEXT,
    model_version    TEXT,
    snapshot_id      TEXT,
    data_version     TEXT,
    rules_version    TEXT,
    mode             TEXT,
    payload_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_outcome_stream ON trade_outcomes(stream, exit_ts);
CREATE TABLE IF NOT EXISTS model_registry (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT NOT NULL,
    model_id            TEXT NOT NULL UNIQUE,
    model_type          TEXT,
    version             TEXT,
    artifact_path       TEXT,
    artifact_sha256     TEXT,
    trained_until       TEXT,
    feature_set_version TEXT,
    data_version        TEXT,
    status              TEXT NOT NULL DEFAULT 'candidate',
    metrics_json        TEXT,
    activated_at        TEXT,
    approval_id         INTEGER,
    notes               TEXT
);
CREATE TABLE IF NOT EXISTS learning_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    run_id       TEXT NOT NULL UNIQUE,
    status       TEXT,
    kind         TEXT,
    config_json  TEXT,
    results_json TEXT,
    report       TEXT,
    created_by   TEXT
);
CREATE TABLE IF NOT EXISTS promotion_requests (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    request_id   TEXT NOT NULL UNIQUE,
    candidate_id TEXT,
    model_id     TEXT,
    model_type   TEXT,
    requested_by TEXT,
    status       TEXT NOT NULL DEFAULT 'awaiting_approval',
    approval_id  INTEGER,
    summary      TEXT,
    gates_json   TEXT,
    details_json TEXT,
    decided_by   TEXT,
    decided_at   TEXT
);
"""

# v4.6: paper equity history and the Shadow Mode ledger (no orders).
_SCHEMA_V46 = """
CREATE TABLE IF NOT EXISTS equity_snapshots (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    as_of            TEXT,
    mode             TEXT,
    equity           REAL,
    balance          REAL,
    realized_pnl     REAL,
    unrealized_pnl   REAL,
    open_positions   INTEGER,
    open_risk_amount REAL,
    model_id         TEXT,
    payload_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_equity_as_of ON equity_snapshots(as_of);
CREATE TABLE IF NOT EXISTS shadow_trades (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,
    arm               TEXT NOT NULL,
    model_id          TEXT NOT NULL,
    decision_id       TEXT NOT NULL UNIQUE,
    stream            TEXT,
    symbol            TEXT,
    timeframe         TEXT,
    signal_bar_ts     TEXT,
    status            TEXT NOT NULL DEFAULT 'PENDING',
    action            TEXT,
    entry             REAL,
    stop              REAL,
    take_profit       REAL,
    qty               REAL,
    notional          REAL,
    risk_amount       REAL,
    time_exit_bars    INTEGER,
    entry_ts          TEXT,
    entry_price       REAL,
    exit_ts           TEXT,
    exit_price        REAL,
    exit_reason       TEXT,
    fees              REAL,
    slippage_cost     REAL,
    gross_pnl         REAL,
    net_pnl           REAL,
    r_multiple        REAL,
    holding_bars      INTEGER,
    regime            TEXT,
    regime_confidence REAL,
    note              TEXT,
    payload_json      TEXT
);
CREATE INDEX IF NOT EXISTS idx_shadow_model ON shadow_trades(model_id, arm, status);
CREATE INDEX IF NOT EXISTS idx_shadow_stream ON shadow_trades(stream, status);
"""


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(_SCHEMA)
        conn.executescript(_SCHEMA_V45)
        conn.executescript(_SCHEMA_V46)
        # v4.4: remove the obsolete external forecast table and its settings.
        # This is the only place the old name is kept: a one-way migration.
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


# ── EXPERIMENT REGISTRY (v4.4) ───────────────────────────────────────────────

_EXPERIMENT_COLS = (
    "created_at", "experiment_id", "dataset_version", "symbols", "timeframes",
    "date_start", "date_end", "holdout_start", "features_json", "label_method",
    "model_type", "hyperparams_json", "train_period", "validation_period",
    "oos_period", "costs_json", "status", "results_json", "model_version",
    "logs_json", "created_by",
)


def save_experiment(entry: dict[str, Any]) -> int:
    """Insert or replace one experiment record. Returns its row id."""
    values = [entry.get(c) for c in _EXPERIMENT_COLS]
    if values[0] is None:
        values[0] = _now()
    if values[16] is None:
        values[16] = "completed"
    with get_conn() as conn:
        cur = conn.execute(
            f"INSERT INTO experiments ({', '.join(_EXPERIMENT_COLS)}) "
            f"VALUES ({', '.join('?' for _ in _EXPERIMENT_COLS)})",
            values,
        )
        return int(cur.lastrowid)


def list_experiments(limit: int = 100) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM experiments ORDER BY id DESC LIMIT ?", (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def update_experiment(
    experiment_id: str, *, results: Optional[dict[str, Any]] = None,
    logs: Optional[list[dict[str, Any]]] = None, status: Optional[str] = None,
) -> None:
    sets: list[str] = []
    params: list[Any] = []
    if results is not None:
        sets.append("results_json = ?")
        params.append(json.dumps(results))
    if logs is not None:
        sets.append("logs_json = ?")
        params.append(json.dumps(logs))
    if status is not None:
        sets.append("status = ?")
        params.append(status)
    if not sets:
        return
    params.append(experiment_id)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE experiments SET {', '.join(sets)} WHERE experiment_id = ?", params,
        )


def get_experiment(experiment_id: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,),
        ).fetchone()
    return dict(row) if row else None


def request_approval(action: str, detail: str, requested_by: str = "agent") -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO approvals (created_at, requested_by, action, detail, status) "
            "VALUES (?, ?, ?, ?, 'pending')",
            (_now(), requested_by, action, detail[:2000]),
        )
        return int(cur.lastrowid)


def get_user_role(username: str) -> str:
    """Role from the users table, or 'trader' when the user is unknown."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT role FROM users WHERE username = ?", (_clean_username(username),),
        ).fetchone()
    return str(row["role"]) if row is not None else "trader"


def decide_approval(approval_id: int, approved: bool, decided_by: str,
                    role: Optional[str] = None) -> None:
    """Record a human decision. Enforces admin rights at the storage layer."""
    from engine_contracts import is_admin_role
    actor_role = str(role) if role is not None else get_user_role(decided_by)
    if not is_admin_role(actor_role):
        log_event(decided_by, "approval_denied",
                  f"#{int(approval_id)} role={actor_role} not admin")
        raise PermissionError(
            "Only an admin (owner account or role 'admin') can approve or reject requests."
        )
    with get_conn() as conn:
        conn.execute(
            "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            ("approved" if approved else "rejected", decided_by, _now(), int(approval_id)),
        )


def list_approvals(status: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM approvals ORDER BY id DESC LIMIT ?", (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def get_approval(approval_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (int(approval_id),)).fetchone()
    return dict(row) if row else None


# ── ENGINE REGISTRY (v4.5) ──────────────────────────────────────────────────

def _json_loads(text: Any, default: Any) -> Any:
    try:
        return json.loads(text) if text else default
    except (TypeError, json.JSONDecodeError):
        return default


def _as_row(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "to_storage_row"):
        return dict(obj.to_storage_row())
    return dict(obj)


def save_regime_snapshot(ctx: Any) -> None:
    """Save one RegimeContext row. Duplicate regime IDs are ignored."""
    r = _as_row(ctx)
    if "context_json" not in r:
        r["context_json"] = json.dumps(r)
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO regime_snapshots (created_at, regime_id, stream, symbol, "
            "timeframe, as_of, regime, confidence, uncertain, model_id, model_type, "
            "model_version, data_version, context_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), r.get("regime_id"), r.get("stream"), r.get("symbol"), r.get("timeframe"),
             r.get("as_of"), r.get("regime"), r.get("confidence"),
             int(r.get("uncertain") or 0), r.get("model_id"), r.get("model_type"),
             r.get("model_version"), r.get("data_version"), r.get("context_json")),
        )


def _parse_regime_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["context"] = _json_loads(d.get("context_json"), {})
    return d


def latest_regime_snapshot(stream: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM regime_snapshots WHERE stream = ? ORDER BY as_of DESC, id DESC LIMIT 1",
            (stream,),
        ).fetchone()
    return _parse_regime_row(row) if row else None


def list_regime_snapshots(stream: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if stream:
            rows = conn.execute(
                "SELECT * FROM regime_snapshots WHERE stream = ? ORDER BY as_of DESC, id DESC LIMIT ?",
                (stream, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM regime_snapshots ORDER BY id DESC LIMIT ?", (int(limit),),
            ).fetchall()
    return [_parse_regime_row(r) for r in rows]


def save_decision_record(rec: Any) -> None:
    """Save one DecisionRecord. Duplicate decision IDs are ignored."""
    r = _as_row(rec)
    if "payload_json" not in r:
        r["payload_json"] = json.dumps(r, default=str)
    if "reasons_json" not in r:
        r["reasons_json"] = json.dumps(r.get("reasons") or [])
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO decision_records (created_at, decision_id, stream, symbol, "
            "timeframe, bar_open_ts, action, execution_status, trade_id, entry, stop, take_profit, "
            "qty, notional, risk_amount, regime_id, regime, regime_confidence, reasons_json, "
            "payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.get("created_at") or _now(), r.get("decision_id"), r.get("stream"),
             r.get("symbol"), r.get("timeframe"), r.get("bar_open_ts"), r.get("action"),
             r.get("execution_status"), r.get("trade_id"), r.get("entry"), r.get("stop"),
             r.get("take_profit"), r.get("qty"), r.get("notional"), r.get("risk_amount"),
             r.get("regime_id"), r.get("regime"), r.get("regime_confidence"),
             r.get("reasons_json"), r.get("payload_json")),
        )


def _parse_decision_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["reasons"] = _json_loads(d.get("reasons_json"), [])
    d["payload"] = _json_loads(d.get("payload_json"), {})
    return d


def get_decision_record(decision_id: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM decision_records WHERE decision_id = ?", (decision_id,),
        ).fetchone()
    return _parse_decision_row(row) if row else None


def list_decision_records(stream: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if stream:
            rows = conn.execute(
                "SELECT * FROM decision_records WHERE stream = ? ORDER BY id DESC LIMIT ?",
                (stream, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM decision_records ORDER BY id DESC LIMIT ?", (int(limit),),
            ).fetchall()
    return [_parse_decision_row(r) for r in rows]


def update_decision_execution(
    decision_id: str, execution_status: str, trade_id: Optional[int] = None,
) -> None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload_json FROM decision_records WHERE decision_id = ?", (decision_id,),
        ).fetchone()
        if row is None:
            return
        payload = _json_loads(row["payload_json"], {})
        payload["execution_status"] = execution_status
        if trade_id is not None:
            payload["trade_id"] = int(trade_id)
            conn.execute(
                "UPDATE decision_records SET execution_status = ?, trade_id = ?, payload_json = ? "
                "WHERE decision_id = ?",
                (execution_status, int(trade_id), json.dumps(payload), decision_id),
            )
        else:
            conn.execute(
                "UPDATE decision_records SET execution_status = ?, payload_json = ? "
                "WHERE decision_id = ?",
                (execution_status, json.dumps(payload), decision_id),
            )


def save_pending_order(order: dict[str, Any]) -> None:
    payload = order.get("payload") if isinstance(order.get("payload"), dict) else order
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO pending_orders (created_at, decision_id, stream, symbol, "
            "timeframe, signal_bar_ts, status, payload_json) VALUES (?,?,?,?,?,?,?,?)",
            (_now(), order.get("decision_id"), order.get("stream"), order.get("symbol"),
             order.get("timeframe"), order.get("signal_bar_ts"),
             order.get("status") or "pending", json.dumps(payload, default=str)),
        )


def list_pending_orders(stream: Optional[str] = None,
                        status: Optional[str] = "pending") -> list[dict[str, Any]]:
    sql = "SELECT * FROM pending_orders WHERE 1=1"
    params: list[Any] = []
    if stream:
        sql += " AND stream = ?"
        params.append(stream)
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY id ASC"
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = _json_loads(d.get("payload_json"), {})
        out.append(d)
    return out


def update_pending_order(
    decision_id: str, status: str, trade_id: Optional[int] = None, note: str = "",
) -> None:
    with get_conn() as conn:
        if status == "submitted":
            conn.execute(
                "UPDATE pending_orders SET status = ?, note = ?, submitted_at = ?, "
                "trade_id = COALESCE(?, trade_id) WHERE decision_id = ?",
                (status, note[:1000], _now(), trade_id, decision_id),
            )
        else:
            conn.execute(
                "UPDATE pending_orders SET status = ?, note = ?, "
                "trade_id = COALESCE(?, trade_id) WHERE decision_id = ?",
                (status, note[:1000], trade_id, decision_id),
            )


def save_trade_outcome(outcome: Any) -> bool:
    """Insert one TradeOutcome. Returns False when trade_id already exists."""
    r = _as_row(outcome)
    if "payload_json" not in r:
        r["payload_json"] = json.dumps(r, default=str)
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO trade_outcomes (outcome_id, created_at, trade_id, decision_id, "
            "stream, symbol, timeframe, side, qty, entry_ts, entry_price, exit_ts, exit_price, "
            "exit_reason, gross_pnl, fees, slippage_cost, funding, net_pnl, r_multiple, "
            "holding_bars, regime_id, regime, regime_confidence, model_id, model_version, "
            "snapshot_id, data_version, rules_version, mode, payload_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.get("outcome_id"), r.get("created_at") or _now(), r.get("trade_id"),
             r.get("decision_id"), r.get("stream"), r.get("symbol"), r.get("timeframe"),
             r.get("side"), r.get("qty"), r.get("entry_ts"), r.get("entry_price"),
             r.get("exit_ts"), r.get("exit_price"), r.get("exit_reason"), r.get("gross_pnl"),
             r.get("fees"), r.get("slippage_cost"), r.get("funding"), r.get("net_pnl"),
             r.get("r_multiple"), r.get("holding_bars"), r.get("regime_id"), r.get("regime"),
             r.get("regime_confidence"), r.get("model_id"), r.get("model_version"),
             r.get("snapshot_id"), r.get("data_version"), r.get("rules_version"),
             r.get("mode"), r.get("payload_json")),
        )
        return cur.rowcount > 0


def _parse_outcome_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["payload"] = _json_loads(d.get("payload_json"), {})
    return d


def get_trade_outcome_by_trade(trade_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM trade_outcomes WHERE trade_id = ?", (int(trade_id),),
        ).fetchone()
    return _parse_outcome_row(row) if row else None


def list_trade_outcomes(stream: Optional[str] = None, limit: int = 1000) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if stream:
            rows = conn.execute(
                "SELECT * FROM trade_outcomes WHERE stream = ? ORDER BY exit_ts ASC, id ASC LIMIT ?",
                (stream, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM trade_outcomes ORDER BY exit_ts ASC, id ASC LIMIT ?", (int(limit),),
            ).fetchall()
    return [_parse_outcome_row(r) for r in rows]


_MODEL_COLS = (
    "created_at", "model_id", "model_type", "version", "artifact_path", "artifact_sha256",
    "trained_until", "feature_set_version", "data_version", "status", "metrics_json",
    "activated_at", "approval_id", "notes",
)


def register_model(entry: dict[str, Any]) -> int:
    values = []
    now = _now()
    for col in _MODEL_COLS:
        if col == "created_at":
            values.append(entry.get(col) or now)
        elif col == "metrics_json":
            values.append(json.dumps(entry.get("metrics") or entry.get("metrics_json") or {}))
        elif col == "status":
            values.append(entry.get(col) or "candidate")
        else:
            values.append(entry.get(col))
    with get_conn() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO model_registry ({', '.join(_MODEL_COLS)}) "
            f"VALUES ({', '.join('?' for _ in _MODEL_COLS)})",
            values,
        )
        row = conn.execute(
            "SELECT id FROM model_registry WHERE model_id = ?", (entry.get("model_id"),),
        ).fetchone()
    return int(row["id"]) if row else 0


def _parse_model_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["metrics"] = _json_loads(d.get("metrics_json"), {})
    return d


def get_model(model_id: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM model_registry WHERE model_id = ?", (model_id,)).fetchone()
    return _parse_model_row(row) if row else None


def list_models(limit: int = 50) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_registry ORDER BY id DESC LIMIT ?", (int(limit),),
        ).fetchall()
    return [_parse_model_row(r) for r in rows]


def get_champion_model() -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM model_registry WHERE status = 'champion' ORDER BY id DESC LIMIT 1",
        ).fetchone()
    return _parse_model_row(row) if row else None


def set_champion_model(model_id: str, approval_id: Optional[int] = None) -> None:
    """Make one model champion and retire the previous champion."""
    with get_conn() as conn:
        target = conn.execute(
            "SELECT id FROM model_registry WHERE model_id = ?", (model_id,),
        ).fetchone()
        if target is None:
            raise ValueError(f"Unknown model: {model_id}")
        conn.execute(
            "UPDATE model_registry SET status = 'retired' WHERE status = 'champion' AND model_id != ?",
            (model_id,),
        )
        conn.execute(
            "UPDATE model_registry SET status = 'champion', activated_at = ?, "
            "approval_id = COALESCE(?, approval_id) WHERE model_id = ?",
            (_now(), approval_id, model_id),
        )


def save_learning_run(entry: dict[str, Any]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT OR REPLACE INTO learning_runs (created_at, run_id, status, kind, "
            "config_json, results_json, report, created_by) VALUES (?,?,?,?,?,?,?,?)",
            (entry.get("created_at") or _now(), entry.get("run_id"), entry.get("status"),
             entry.get("kind") or "regime_challenger",
             json.dumps(entry.get("config") if isinstance(entry.get("config"), (dict, list)) else (entry.get("config_json") or {})),
             json.dumps(entry.get("results") if isinstance(entry.get("results"), (dict, list)) else (entry.get("results_json") or {}), default=str),
             entry.get("report"), entry.get("created_by")),
        )
        return int(cur.lastrowid)


def list_learning_runs(limit: int = 50) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM learning_runs ORDER BY id DESC LIMIT ?", (int(limit),),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["config"] = _json_loads(d.get("config_json"), {})
        d["results"] = _json_loads(d.get("results_json"), {})
        out.append(d)
    return out


def save_promotion_request(entry: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO promotion_requests (created_at, request_id, candidate_id, model_id, "
            "model_type, requested_by, status, approval_id, summary, gates_json, details_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), entry.get("request_id"), entry.get("candidate_id"), entry.get("model_id"),
             entry.get("model_type"), entry.get("requested_by"),
             entry.get("status") or "awaiting_approval", entry.get("approval_id"),
             entry.get("summary"), json.dumps(entry.get("gates") or {}),
             json.dumps(entry.get("details") or {}, default=str)),
        )


def _parse_promotion_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["gates"] = _json_loads(d.get("gates_json"), {})
    d["details"] = _json_loads(d.get("details_json"), {})
    return d


def get_promotion_request(request_id: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM promotion_requests WHERE request_id = ?", (request_id,),
        ).fetchone()
    return _parse_promotion_row(row) if row else None


def list_promotion_requests(limit: int = 50) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM promotion_requests ORDER BY id DESC LIMIT ?", (int(limit),),
        ).fetchall()
    return [_parse_promotion_row(r) for r in rows]


def update_promotion_request(
    request_id: str, *, status: Optional[str] = None, approval_id: Optional[int] = None,
    decided_by: Optional[str] = None,
) -> None:
    sets: list[str] = []
    params: list[Any] = []
    if status is not None:
        sets.extend(["status = ?", "decided_at = ?"])
        params.extend([status, _now()])
    if approval_id is not None:
        sets.append("approval_id = ?")
        params.append(int(approval_id))
    if decided_by is not None:
        sets.append("decided_by = ?")
        params.append(decided_by)
    if not sets:
        return
    params.append(request_id)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE promotion_requests SET {', '.join(sets)} WHERE request_id = ?", params,
        )


# ── EQUITY HISTORY AND SHADOW MODE (v4.6) ────────────────────────────────────

def save_equity_snapshot(entry: dict[str, Any]) -> int:
    """Save one paper equity snapshot (written by the Trading Runner each cycle)."""
    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO equity_snapshots (created_at, as_of, mode, equity, balance, "
            "realized_pnl, unrealized_pnl, open_positions, open_risk_amount, model_id, "
            "payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (entry.get("created_at") or _now(), entry.get("as_of"), entry.get("mode"),
             entry.get("equity"), entry.get("balance"), entry.get("realized_pnl"),
             entry.get("unrealized_pnl"), entry.get("open_positions"),
             entry.get("open_risk_amount"), entry.get("model_id"),
             json.dumps(payload, default=str)),
        )
        return int(cur.lastrowid)


def list_equity_snapshots(limit: int = 5000, mode: Optional[str] = None) -> list[dict[str, Any]]:
    """Return up to ``limit`` snapshots in time order (oldest first)."""
    sql = "SELECT * FROM (SELECT * FROM equity_snapshots WHERE 1=1"
    params: list[Any] = []
    if mode:
        sql += " AND mode = ?"
        params.append(str(mode))
    sql += " ORDER BY id DESC LIMIT ?) ORDER BY id ASC"
    params.append(int(limit))
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = _json_loads(d.get("payload_json"), {})
        out.append(d)
    return out


_SHADOW_COLS = (
    "created_at", "arm", "model_id", "decision_id", "stream", "symbol", "timeframe",
    "signal_bar_ts", "status", "action", "entry", "stop", "take_profit", "qty",
    "notional", "risk_amount", "time_exit_bars", "entry_ts", "entry_price", "exit_ts",
    "exit_price", "exit_reason", "fees", "slippage_cost", "gross_pnl", "net_pnl",
    "r_multiple", "holding_bars", "regime", "regime_confidence", "note", "payload_json",
)


def save_shadow_trade(entry: dict[str, Any]) -> bool:
    """Insert one shadow-ledger row. Returns False when decision_id exists."""
    values: list[Any] = []
    for col in _SHADOW_COLS:
        if col == "created_at":
            values.append(entry.get(col) or _now())
        elif col == "payload_json":
            payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
            values.append(json.dumps(payload, default=str))
        elif col == "status":
            values.append(str(entry.get(col) or "PENDING").upper())
        else:
            values.append(entry.get(col))
    with get_conn() as conn:
        cur = conn.execute(
            f"INSERT OR IGNORE INTO shadow_trades ({', '.join(_SHADOW_COLS)}) "
            f"VALUES ({', '.join('?' for _ in _SHADOW_COLS)})",
            values,
        )
        return cur.rowcount > 0


def _parse_shadow_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["payload"] = _json_loads(d.get("payload_json"), {})
    return d


def get_shadow_trade(decision_id: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM shadow_trades WHERE decision_id = ?", (decision_id,),
        ).fetchone()
    return _parse_shadow_row(row) if row else None


def update_shadow_trade(decision_id: str, **fields: Any) -> None:
    allowed = [c for c in fields if c in _SHADOW_COLS and c not in ("decision_id", "created_at")]
    if not allowed:
        return
    sets = ", ".join(f"{c} = ?" for c in allowed)
    params = [fields[c] for c in allowed] + [decision_id]
    with get_conn() as conn:
        conn.execute(f"UPDATE shadow_trades SET {sets} WHERE decision_id = ?", params)


def list_shadow_trades(
    model_id: Optional[str] = None, arm: Optional[str] = None,
    stream: Optional[str] = None, status: Optional[str] = None, limit: int = 20000,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM shadow_trades WHERE 1=1"
    params: list[Any] = []
    if model_id is not None:
        sql += " AND model_id = ?"
        params.append(str(model_id))
    if arm is not None:
        sql += " AND arm = ?"
        params.append(str(arm))
    if stream is not None:
        sql += " AND stream = ?"
        params.append(str(stream))
    if status is not None:
        sql += " AND status = ?"
        params.append(str(status).upper())
    sql += " ORDER BY id ASC LIMIT ?"
    params.append(int(limit))
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_parse_shadow_row(r) for r in rows]


def get_shadow_model() -> Optional[dict[str, Any]]:
    """The model that currently runs in Shadow Mode, if any."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM model_registry WHERE status = 'shadow' ORDER BY id DESC LIMIT 1",
        ).fetchone()
    return _parse_model_row(row) if row else None


def set_shadow_model(model_id: str) -> None:
    """Mark one candidate as the shadow model. The previous one returns to candidate."""
    with get_conn() as conn:
        target = conn.execute(
            "SELECT id, status FROM model_registry WHERE model_id = ?", (model_id,),
        ).fetchone()
        if target is None:
            raise ValueError(f"Unknown model: {model_id}")
        if str(target["status"]) not in ("candidate", "shadow"):
            raise ValueError(
                f"Model {model_id} is {target['status']}; only a candidate model can run in shadow mode."
            )
        conn.execute(
            "UPDATE model_registry SET status = 'candidate' WHERE status = 'shadow' AND model_id != ?",
            (model_id,),
        )
        conn.execute("UPDATE model_registry SET status = 'shadow' WHERE model_id = ?", (model_id,))
