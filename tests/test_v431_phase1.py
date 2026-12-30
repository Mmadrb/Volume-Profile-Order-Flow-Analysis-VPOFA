"""v4.3.1 Phase 1 tests: shared decision rule, net PnL, no leakage, cache/storage keys."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import decision_engine as de
import kronos_engine as ke
import ml_pipeline as mp
import storage
from helpers import make_df


class FakePredictor:
    max_context = 2048

    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_p=0.9,
                sample_count=1, verbose=False):
        last = float(df["close"].iloc[-1])
        r = float(df["close"].pct_change().tail(20).mean())
        if not np.isfinite(r):
            r = 0.0
        rng = np.random.default_rng(int(abs(last) * 100) + pred_len)
        noise = rng.normal(0, 0.0005, pred_len).cumsum()
        closes = last * (1.0 + r * np.arange(1, pred_len + 1) + noise)
        return pd.DataFrame({
            "open": closes, "high": closes * 1.004, "low": closes * 0.996,
            "close": closes, "volume": np.full(pred_len, 10.0),
        }, index=pd.DatetimeIndex(y_timestamp))


def _kcfg():
    return mp.MLConfig(n_folds=3, min_test_bars=30, use_kronos=False)


def test_decide_bar_matches_backtest_without_kronos():
    cfg = _kcfg()
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    res = mp.run_backtest(df, trained, None, cfg)
    assert res.total_trades > 0

    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr_smoothed"].to_numpy(dtype=float)
    checked = 0
    for t in res.trade_log:
        i = int(df.index.get_loc(t["signal_time"]))
        oof = float(trained.oof_scores.loc[t["signal_time"]])
        sub = df.iloc[: i + 1]
        vp_i = mp.compute_vp_at(df, i, max_bars=cfg.vp_window_bars)

        class _FixedModel:
            is_valid = True
            regime_models: dict = {}
            meta_model = None

            def predict_proba(self, feats):
                return oof

        sigs = mp.generate_vp_signals(closes[i], vp_i, atrs[i])
        decisions = de.build_decisions(sigs, sub, vp_i, _FixedModel(), cfg,
                                       symbol="TEST/USDT", timeframe="1h")
        d = next(x for x in decisions if x["level"] == t["level"])
        sig_match = next(s for s in sigs if s["level"] == t["level"])
        assert d["action"] == t["direction"]
        assert d["approved"] is True
        assert d["stop"] == pytest.approx(sig_match["stop"])
        assert d["tp1"] == pytest.approx(sig_match["tp1"])
        assert d["size_mult"] == pytest.approx(t["size"])
        # decide_bar with the same inputs gives the same size factor
        dec = de.decide_bar(next(s for s in sigs if s["level"] == t["level"]),
                            oof, atrs[i] / closes[i] * 100.0, None, cfg, model_valid=True)
        assert dec.size_factor == pytest.approx(t["size"])
        checked += 1
    assert checked >= 2


def test_decide_bar_matches_backtest_with_kronos(tmp_path):
    df = make_df(430)
    f = ke.KronosForecaster(
        ke.KronosConfig(lookback=64, pred_len=10, sample_count=8, cache_dir=str(tmp_path / "kc")),
        predictor=FakePredictor(),
    )
    Xk = ke.build_kronos_feature_matrix(df, f, "TEST/USDT", "1h", pred_len=10)
    cfg = mp.MLConfig(n_folds=3, min_test_bars=30, use_kronos=True, min_ml_score=0.40,
                      score_to_size={0.40: 0.5, 0.55: 0.8, 0.70: 1.0})
    X = mp.build_feature_matrix(df, None, cfg, kronos_df=Xk)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    res = mp.run_backtest(df, trained, None, cfg, kronos_df=Xk)
    assert res.total_trades > 0

    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr_smoothed"].to_numpy(dtype=float)
    for t in res.trade_log:
        i = int(df.index.get_loc(t["signal_time"]))
        oof = float(trained.oof_scores.loc[t["signal_time"]])
        sub = df.iloc[: i + 1]
        vp_i = mp.compute_vp_at(df, i, max_bars=cfg.vp_window_bars)

        class _FixedModel:
            is_valid = True
            regime_models: dict = {}
            meta_model = None

            def predict_proba(self, feats):
                return oof

        class _Fc:
            features = Xk.loc[t["signal_time"]].to_dict()

        sigs = mp.generate_vp_signals(closes[i], vp_i, atrs[i])
        decisions = de.build_decisions(sigs, sub, vp_i, _FixedModel(), cfg,
                                       kronos_forecast=_Fc(), symbol="TEST/USDT",
                                       timeframe="1h")
        d = next(x for x in decisions if x["level"] == t["level"])
        assert d["action"] == t["direction"]
        assert d["size_mult"] == pytest.approx(t["size"])
        sig_match = next(s for s in sigs if s["level"] == t["level"])
        assert d["stop"] == pytest.approx(sig_match["stop"])
        assert d["tp1"] == pytest.approx(sig_match["tp1"])
        dec = de.decide_bar(sig_match,
                            oof, atrs[i] / closes[i] * 100.0,
                            Xk.loc[t["signal_time"]].to_dict(), cfg, model_valid=True)
        assert dec.action == t["direction"]
        assert dec.size_factor == pytest.approx(t["size"])
        break


def test_backtest_net_pnl_reconciles_and_has_ci():
    cfg = _kcfg()
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    res = mp.run_backtest(df, trained, None, cfg, initial_capital=10000.0)
    assert res.total_trades > 0

    total = 0.0
    for t in res.trade_log:
        # pnl is net: gross minus entry and exit fee
        assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["entry_fee"] - t["exit_fee"])
        assert t["commission"] == pytest.approx(t["entry_fee"] + t["exit_fee"])
        assert t["entry_fee"] > 0 and t["exit_fee"] > 0
        assert t["slippage"] > 0
        total += t["pnl"]
    equity = res.equity_curve[-1]
    assert equity - 10000.0 == pytest.approx(total - res.funding_total, abs=1e-6)
    assert abs(res.reconciliation_error) < 1e-6
    assert res.total_pnl_pct == pytest.approx((equity - 10000.0) / 10000.0 * 100)
    # bootstrap CI present and ordered
    assert res.expectancy_ci_low is not None and res.expectancy_ci_high is not None
    assert res.expectancy_ci_low <= res.expectancy <= res.expectancy_ci_high
    assert res.win_rate_ci_low is not None and res.win_rate_ci_low <= res.win_rate_ci_high
    if res.total_trades < 30:
        assert "small sample" in res.warning.lower()
    assert res.simplified_margin and res.flat_funding


def test_early_stopping_never_uses_the_test_fold(monkeypatch):
    import lightgbm

    seen: list = []
    orig_train = lightgbm.train

    def spy(params, train_set, num_boost_round=100, valid_sets=None, callbacks=None, **kw):
        if valid_sets:
            seen.append((valid_sets[0].data.copy(), train_set.data.copy()))
        return orig_train(params, train_set, num_boost_round=num_boost_round,
                          valid_sets=valid_sets, callbacks=callbacks, **kw)

    monkeypatch.setattr(lightgbm, "train", spy)
    cfg = _kcfg()
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    assert seen, "early stopping validation sets were recorded"

    common = X.index.intersection(y.index)
    y_a = y.loc[common]
    valid = y_a["y_valid"].values.astype(bool)
    X_c = X.loc[common][valid]
    y_v = y_a.loc[valid, "y_tp_hit"].values.astype(float)
    X_c = X_c[~np.isnan(y_v)]
    splits = mp.purged_walk_forward_splits(len(X_c), cfg.n_folds, cfg.embargo_bars,
                                           cfg.min_train_bars, cfg.min_test_bars)
    assert len(seen) == len(splits)
    for k, (val_df, fit_df) in enumerate(seen):
        tr_idx, te_idx = splits[k]
        val_idx = set(val_df.index)
        fit_idx = set(fit_df.index)
        test_idx = set(X_c.index[te_idx])
        train_idx = set(X_c.index[tr_idx])
        # Inner validation slice: inside the train fold, never the test fold,
        # and separated from the fit rows by the purge gap.
        assert len(val_idx) > 0
        assert val_idx.isdisjoint(test_idx)
        assert val_idx <= train_idx and fit_idx <= train_idx
        assert val_idx.isdisjoint(fit_idx)
        assert len(val_idx) < len(train_idx)
        # fit rows are the start of the train fold; validation is its tail
        assert max(fit_df.index) < min(val_df.index)


def test_kronos_cache_key_tracks_open_candle_flag_and_content(tmp_path):
    df = make_df(120)
    f = ke.KronosForecaster(
        ke.KronosConfig(lookback=64, pred_len=5, cache_dir=str(tmp_path / "c")),
        predictor=FakePredictor(),
    )
    w = df.tail(64)
    k = f._cache_key(w, 5, 1)
    assert f._cache_key(w, 5, 1, last_candle_closed=False) != k
    w2 = w.copy()
    w2.iloc[10, w2.columns.get_loc("volume")] *= 1.001
    assert f._cache_key(w2, 5, 1) != k


def test_drop_open_candle_removes_only_the_open_bar():
    idx = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
    df = pd.DataFrame({"close": [1, 2, 3, 4, 5]}, index=idx)
    # Now = 04:30 UTC: the 04:00 bar (closes 05:00) is still open.
    out, dropped = ke.drop_open_candle(df, "1h", now=pd.Timestamp("2024-01-01 04:30", tz="UTC"))
    assert dropped is True and len(out) == 4 and out.index[-1] == idx[3]
    # Now = 05:00 UTC: all bars closed.
    out2, dropped2 = ke.drop_open_candle(df, "1h", now=pd.Timestamp("2024-01-01 05:00", tz="UTC"))
    assert dropped2 is False and len(out2) == 5


def test_kronos_storage_key_migration_and_settings_filter(tmp_path, monkeypatch):
    db_file = tmp_path / "old.db"
    monkeypatch.setenv("VPOFA_DB_PATH", str(db_file))
    # Build an old v4.3 table (no settings columns, old unique key).
    conn = sqlite3.connect(db_file)
    conn.executescript(
        "CREATE TABLE kronos_forecasts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
        "symbol TEXT NOT NULL, tf TEXT NOT NULL, asof TEXT NOT NULL, "
        "pred_len INTEGER NOT NULL, model TEXT, expected_ret_pct REAL, up_prob REAL, "
        "uncertainty_pct REAL, edge REAL, features_json TEXT, realized_ret_pct REAL, "
        "realized_at TEXT, UNIQUE(symbol, tf, asof, pred_len, model));"
        "INSERT INTO kronos_forecasts (created_at, symbol, tf, asof, pred_len, model, "
        "expected_ret_pct, up_prob, uncertainty_pct, edge, features_json) VALUES "
        "('2026-01-01 00:00:00 UTC', 'BTC/USDT', '1h', '2026-01-01T00:00:00', 10, "
        "'NeoQuasar/Kronos-mini', 1.0, 0.8, 0.5, 2.0, '{}');"
    )
    conn.commit()
    conn.close()

    rows = storage.list_kronos_forecasts("BTC/USDT", "1h")
    assert len(rows) == 1
    assert rows[0]["expected_ret_pct"] == 1.0
    assert rows[0]["revision"] == "" and rows[0]["samples"] == 0
    assert "settings_key" in rows[0]

    base = {
        "symbol": "BTC/USDT", "tf": "1h", "asof": "2026-01-01T00:00:00", "pred_len": 10,
        "model": "NeoQuasar/Kronos-mini", "revision": "", "lookback": 400,
        "expected_ret_pct": 1.0, "up_prob": 0.8, "uncertainty_pct": 0.5, "edge": 2.0,
    }
    id8 = storage.add_kronos_forecast(dict(base, samples=8, temperature=1.0, top_p=0.9))
    id16 = storage.add_kronos_forecast(dict(base, samples=16, temperature=1.0, top_p=0.9))
    assert id8 > 0 and id16 > 0 and id8 != id16
    assert storage.add_kronos_forecast(dict(base, samples=8, temperature=1.0, top_p=0.9)) == id8

    only8 = storage.list_kronos_forecasts(
        "BTC/USDT", "1h", settings={"samples": 8, "lookback": 400},
    )
    assert len(only8) == 1 and only8[0]["samples"] == 8
    all_rows = storage.list_kronos_forecasts("BTC/USDT", "1h")
    assert len({r["settings_key"] for r in all_rows}) >= 3


def test_train_fail_closed_on_missing_or_empty_kronos():
    cfg = mp.MLConfig(n_folds=3, min_test_bars=30, use_kronos=True)
    df = make_df(430)
    y = mp.generate_labels(df, cfg)
    X_no_k = mp.build_feature_matrix(df, None, cfg, kronos_df=None)
    trained = mp.train_model(X_no_k, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert not trained.is_valid
    assert "Kronos feature matrix" in trained.error

    X_empty = X_no_k.copy()  # kronos columns exist but are all NaN
    trained2 = mp.train_model(X_empty, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert not trained2.is_valid
    assert "empty" in trained2.error.lower()

    # Gate-only arm (B): no Kronos columns needed for training.
    cfg_gate = mp.MLConfig(n_folds=3, min_test_bars=30, use_kronos=True,
                           kronos_use_features=False, kronos_use_gate=True)
    trained3 = mp.train_model(X_no_k, y, "TEST/USDT", "1h", cfg_gate, close_prices=df["close"])
    assert trained3.is_valid, trained3.error
    assert not any(f in trained3.feature_names for f in ke.KRONOS_FEATURES)
