"""The sidebar settings must reach the training call (no network)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ml_pipeline as mp
from helpers import make_df

APP = str(Path(__file__).resolve().parents[1] / "ml_dashboard.py")


def test_sidebar_horizon_and_folds_reach_training(tmp_path, monkeypatch):
    ccxt = pytest.importorskip("ccxt")
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "app.db"))
    df = make_df(600)
    bars = [[int(ts.timestamp() * 1000), *map(float, row)] for ts, row in
            zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]
    for name in ("kucoin", "okx", "bybit", "binance"):
        cls = getattr(ccxt, name)
        monkeypatch.setattr(cls, "load_markets", lambda self, *a, **k: {})
        monkeypatch.setattr(cls, "fetch_ticker", lambda self, *a, **k: {"last": 100.0})
        monkeypatch.setattr(cls, "fetch_ohlcv", lambda self, *a, **k: bars)
    seen = []

    def _spy(X, y, symbol, timeframe, cfg=None, **kw):
        seen.append(cfg)
        return mp.TrainedModel(
            model=None, feature_names=[], fold_results=[], train_date="", symbol=symbol,
            timeframe=timeframe, cfg_hash="", label_type=cfg.label_type, is_valid=False, error="stub")
    monkeypatch.setattr(mp, "train_model", _spy)

    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["auth_user"] = "tester"
    at.run()
    next(s for s in at.sidebar.slider if s.label == "Label Horizon").set_value(25)
    next(s for s in at.sidebar.slider if s.label == "CV Folds").set_value(4)
    at.run()
    next(b for b in at.button if "Run Walk-Forward Training" in b.label).click()
    at.run()
    assert not at.exception
    assert [(c.label_horizon, c.n_folds) for c in seen] == [(25, 4)]
