import sqlite3

import storage


def test_init_db_removes_legacy_forecast_table_only(tmp_path, monkeypatch):
    db = tmp_path / "vpofa.db"
    monkeypatch.setenv("VPOFA_DB_PATH", str(db))

    storage.init_db()
    user_id = storage.create_user("owner", "correct horse battery staple")
    with storage.get_conn() as conn:
        conn.execute(
            "CREATE TABLE kronos_forecasts (id INTEGER PRIMARY KEY, symbol TEXT)"
        )
        conn.execute(
            "INSERT INTO kronos_forecasts (symbol) VALUES (?)", ("BTC/USDT",)
        )

    storage.init_db()

    with sqlite3.connect(db) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "kronos_forecasts" not in tables
        assert {"users", "paper_trades", "training_runs", "audit_log"} <= tables
        assert conn.execute("SELECT id FROM users").fetchone()[0] == user_id
