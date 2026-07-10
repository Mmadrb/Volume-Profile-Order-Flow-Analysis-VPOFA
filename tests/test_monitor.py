"""
tests/test_monitor.py — tests for the Phase-2 monitor CLI.

The monitor is read-only, so tests just verify it runs without crashing on
various empty/full states and produces the expected sections.
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from vpofa6 import monitor
from vpofa6.config import REGISTRY, FILL_LOG, MODEL_DIR
from vpofa6 import ledger


def test_monitor_runs_with_empty_state(monkeypatch, tmp_path):
    """No registry, no fills — monitor should still run and print all sections."""
    monkeypatch.setattr(monitor, "REGISTRY", tmp_path / "nope.json")
    monkeypatch.setattr(monitor, "FILL_LOG", tmp_path / "nofills.csv")
    monkeypatch.setattr(monitor, "MODEL_DIR", tmp_path / "nomodels")

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = monitor.main([])
    assert rc == 0
    out = buf.getvalue()
    assert "DEPLOYED CHAMPION MODELS" in out
    assert "RECENT FILLS" in out
    assert "REALIZED STATS" in out
    assert "DRIFT" in out
    assert "none" in out.lower() or "empty" in out.lower()


def test_monitor_prints_models_from_registry(monkeypatch, tmp_path):
    fake_registry = tmp_path / "registry.json"
    fake_registry.write_text(json.dumps({
        "BTC/USDT|1h": {
            "role": "champion", "symbol": "BTC/USDT", "timeframe": "1h",
            "avg_ic": 0.18, "avg_accuracy": 0.62, "avg_brier": 0.23,
            "n_training_bars": 2100, "feature_count": 25,
            "train_date": "2025-06-20 23:45 UTC",
            "promoted_at": "2025-06-20 23:45 UTC",
            "reason": "test",
        }
    }))
    monkeypatch.setattr(monitor, "REGISTRY", fake_registry)
    monkeypatch.setattr(monitor, "FILL_LOG", tmp_path / "nofills.csv")

    buf = io.StringIO()
    with redirect_stdout(buf):
        monitor.main([])
    out = buf.getvalue()
    assert "BTC/USDT" in out
    assert "1h" in out
    assert "+0.1800" in out  # IC formatted


def test_monitor_prints_fills_from_ledger(monkeypatch, tmp_path):
    fake_fills = tmp_path / "fills.csv"
    # Patch load_fills in monitor's namespace — it was imported via
    # `from .ledger import load_fills`, so monitor holds its own reference.
    from vpofa6 import ledger as ledger_mod
    monkeypatch.setattr(monitor, "FILL_LOG", fake_fills)
    monkeypatch.setattr(ledger_mod, "FILL_LOG", fake_fills)

    def fake_load_fills(symbol=None, timeframe=None, source=None, path=None):
        return ledger_mod.load_fills(symbol, timeframe, source, path=fake_fills)
    monkeypatch.setattr(monitor, "load_fills", fake_load_fills)

    ledger.append_fill({
        "symbol": "BTC/USDT", "timeframe": "1h", "direction": "LONG",
        "entry_price": 100.0, "exit_price": 102.0, "size_frac": 0.01,
        "outcome": "TP", "net_pnl_frac": 0.02, "source": "backtest",
    }, path=fake_fills)

    monkeypatch.setattr(monitor, "REGISTRY", tmp_path / "nope.json")

    buf = io.StringIO()
    with redirect_stdout(buf):
        monitor.main([])
    out = buf.getvalue()
    assert "RECENT FILLS" in out
    assert "BTC/USDT" in out
    assert "TP" in out


def test_monitor_no_drift_flag_skips_drift_section(monkeypatch, tmp_path):
    monkeypatch.setattr(monitor, "REGISTRY", tmp_path / "nope.json")
    monkeypatch.setattr(monitor, "FILL_LOG", tmp_path / "nofills.csv")

    buf = io.StringIO()
    with redirect_stdout(buf):
        monitor.main(["--no-drift"])
    out = buf.getvalue()
    assert "DRIFT" not in out


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
