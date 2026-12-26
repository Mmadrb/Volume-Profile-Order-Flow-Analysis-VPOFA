"""SQLite storage tests: users, logins, paper trades, training runs, audit."""

import pytest

import storage


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "test.db"))
    storage.init_db()
    return storage


def test_create_and_login(db):
    with pytest.raises(ValueError):
        db.create_user("alice", "short")            # password too short
    with pytest.raises(ValueError):
        db.create_user("", "longenough1")           # empty name
    uid = db.create_user("Alice", "longenough1", role="owner")
    assert uid > 0
    with pytest.raises(ValueError):
        db.create_user("alice", "anotherpass1")     # duplicate
    ok, _ = db.login("alice", "longenough1")
    assert ok
    ok, msg = db.login("alice", "wrongpass1")
    assert not ok and "Wrong" in msg
    assert [u["username"] for u in db.list_users()] == ["alice"]


def test_login_lockout_after_repeated_failures(db):
    db.create_user("bob", "longenough1")
    for _ in range(db.MAX_FAILED_LOGINS):
        ok, _ = db.login("bob", "wrongpass1")
        assert not ok
    ok, msg = db.login("bob", "longenough1")
    assert not ok and "Too many failed logins" in msg


def test_paper_trade_persistence(db):
    db.create_user("alice", "longenough1")
    trade = {
        "timestamp": "2026-12-25 10:00:00 UTC", "symbol": "BTC/USDT", "tf": "1h",
        "direction": "LONG", "entry": 100.0, "stop": 98.0, "tp1": 105.0, "rr": 2.5,
        "ml_score": 0.71, "ml_size": 0.75, "tier": "B", "level": "VAL 100",
        "outcome": "OPEN", "pnl_pct": None, "regime": "RANGING",
    }
    tid = db.add_paper_trade("alice", trade)
    rows = db.list_paper_trades("alice")
    assert len(rows) == 1 and rows[0]["id"] == tid and rows[0]["outcome"] == "OPEN"
    db.update_paper_trade("alice", tid, "TP Hit", 5.0)
    rows = db.list_paper_trades("alice")
    assert rows[0]["outcome"] == "TP Hit" and rows[0]["pnl_pct"] == 5.0
    # Another user's update must not touch this trade.
    db.update_paper_trade("bob", tid, "SL Hit", -2.0)
    assert db.list_paper_trades("alice")[0]["outcome"] == "TP Hit"
    assert db.list_paper_trades("bob") == []


def test_training_run_and_audit(db):
    db.create_user("alice", "longenough1")
    entry = {
        "timestamp": "2026-12-25 10:00:00 UTC", "symbol": "BTC/USDT", "timeframe": "1h",
        "label_type": "tp_hit", "folds": 5, "features": 54, "accuracy": 0.61, "ic": 0.08,
    }
    db.add_training_run("alice", entry)
    runs = db.list_training_runs("alice")
    assert len(runs) == 1 and runs[0]["accuracy"] == 0.61
    db.log_event("alice", "test_action", "detail")
    audit = db.list_audit("alice")
    assert audit[0]["action"] == "test_action" and audit[0]["detail"] == "detail"
