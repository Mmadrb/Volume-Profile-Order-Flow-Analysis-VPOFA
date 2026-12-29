"""Dashboard page smoke tests (no network): login, load local data, 8 pages."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import data_layer as dl
import research_engine as rx
import storage
from synthetic import make_clean_df

APP = str(Path(__file__).resolve().parents[1] / "ml_dashboard.py")

EXPECTED_TABS = [
    "Overview", "Equity & Drawdown", "Regime Monitor", "Strategy Performance",
    "Trade History", "ML Lab", "Agent Activity", "Risk Monitor",
]
# Three sub-tabs inside "Equity & Drawdown".
EQUITY_SUBTABS = ["Backtest Comparison", "Paper Equity", "Shadow Comparison"]


def _login(at: AppTest) -> None:
    at.text_input[0].input("owner")
    at.text_input[1].input("Test-pass-1234!")
    at.button[0].click().run()


def test_logged_in_empty_state_has_all_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("VPOFA_DATA_DIR", str(tmp_path / "data"))
    storage.init_db()
    storage.create_user("owner", "Test-pass-1234!", role="owner")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    _login(at)
    assert not at.exception, [e.value for e in at.exception]
    # Top-level pages keep their order; the Equity page adds three sub-tabs.
    tab_labels = [t.label for t in at.tabs]
    assert [x for x in tab_labels if x not in EQUITY_SUBTABS] == EXPECTED_TABS
    assert all(x in tab_labels for x in EQUITY_SUBTABS)
    infos = " ".join(i.value for i in at.info)
    assert "No experiment yet" in infos or "Load market data" in infos
    # Honest empty state: no invented performance numbers.
    metric_labels = [m.label for m in at.metric]
    assert "Net profit" not in metric_labels


def test_dashboard_with_data_and_experiment_renders(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("VPOFA_DATA_DIR", str(tmp_path / "data"))
    storage.init_db()
    storage.create_user("owner", "Test-pass-1234!", role="owner")
    df = make_clean_df(360, timeframe="1h", seed=11)
    layer = dl.DataLayer(root=tmp_path / "data")
    layer.save_raw("BTCUSDT", "1h", df)
    layer.save_processed("BTCUSDT", "1h", df, dl.validate_ohlcv(df, "1h", "BTCUSDT"))
    res = rx.run_research_experiment(
        [{"symbol": "BTCUSDT", "timeframe": "1h", "df": df}],
        arms=["baseline", "rule"], cost_pct=0.30, cost_sensitivity_pct=(0.0, 0.30),
        n_folds=2, min_train=120, min_test=30, vp_window=80, vp_bins=30,
        save=True, created_by="owner",
    )
    assert res["arms"]["baseline"]["trades"] > 0

    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    _login(at)
    assert not at.exception, [e.value for e in at.exception]
    # Load the local dataset from the sidebar.
    load_btn = next(b for b in at.button if "Load / refresh" in b.label)
    load_btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    tab_labels = [t.label for t in at.tabs]
    assert [x for x in tab_labels if x not in EQUITY_SUBTABS] == EXPECTED_TABS
    assert all(x in tab_labels for x in EQUITY_SUBTABS)

    labels = [m.label for m in at.metric]
    assert "Account balance (sim)" in labels
    assert "Regime" in labels
    assert "Initial capital" in labels
    assert "Current regime" in labels
    # Experiment metrics flow into the pages (not placeholders).
    balance = next(m.value for m in at.metric if m.label == "Account balance (sim)")
    assert balance not in ("n/a", "")
    # Trade history table from the stored experiment is shown.
    assert len(at.dataframe) >= 3
    # No live trading claim on the overview page.
    md = " ".join(m.value for m in at.markdown)
    assert "VPOFA v" in md
    # Regime model runs automatically (rule) and shows permitted strategies.
    assert any("Permitted strategies" == m.label or m.label == "Regime" for m in at.metric)


def test_dashboard_shows_paper_equity_and_shadow_comparison(tmp_path, monkeypatch):
    """Paper Equity and Shadow Comparison tabs show stored data, not placeholders."""
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("VPOFA_DATA_DIR", str(tmp_path / "data"))
    storage.init_db()
    storage.create_user("owner", "Test-pass-1234!", role="owner")
    for k, eq in enumerate([10000.0, 10025.0, 9990.0]):
        storage.save_equity_snapshot({
            "as_of": f"2024-01-0{k + 1}T00:00:00+00:00", "mode": "paper",
            "equity": eq, "balance": eq - 10.0, "realized_pnl": eq - 10010.0,
            "unrealized_pnl": 10.0, "open_positions": 1 if k else 0,
            "open_risk_amount": 50.0, "model_id": "regime-rule-v1",
            "payload": {"total_capital": 10000.0},
        })
    storage.register_model({"model_id": "regime-old", "model_type": "rule",
                            "version": "1.0", "status": "champion"})
    storage.register_model({"model_id": "regime-new", "model_type": "lightgbm",
                            "version": "1.0", "status": "shadow",
                            "trained_until": "2026-12-01T00:00:00+00:00"})
    for arm, mid, net in (("champion", "regime-old", 1.0), ("challenger", "regime-new", 2.0)):
        for k in range(3):
            storage.save_shadow_trade({
                "arm": arm, "model_id": mid, "decision_id": f"shd_{arm}_{k}",
                "stream": "BTC/USDT:1h", "symbol": "BTC/USDT", "timeframe": "1h",
                "signal_bar_ts": f"2024-01-0{k + 1}T00:00:00+00:00", "status": "CLOSED",
                "action": "LONG", "entry": 100.0, "stop": 98.0, "take_profit": 104.0,
                "qty": 1.0, "entry_ts": f"2024-01-0{k + 2}T00:00:00+00:00",
                "entry_price": 100.0, "exit_ts": f"2024-01-0{k + 2}T04:00:00+00:00",
                "exit_price": 100.0 + net, "exit_reason": "TP", "fees": 0.2,
                "gross_pnl": net + 0.2, "net_pnl": net, "risk_amount": 2.0,
                "holding_bars": 1,
            })

    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    _login(at)
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs][0] == "Overview"
    labels = [m.label for m in at.metric]
    assert "Initial equity" in labels and "Current equity" in labels
    assert "Net return" in labels and "Max drawdown" in labels
    assert "Shadow edge proven" in labels
    cur = next(m for m in at.metric if m.label == "Current equity")
    assert cur.value not in ("n/a", "")
    edge = next(m for m in at.metric if m.label == "Shadow edge proven")
    assert edge.value == "NO"          # 3 shadow trades are below the 100-trade minimum
    assert any("Shadow comparison" in m.value for m in at.markdown)
    assert any("Paper equity" in m.value for m in at.markdown)
