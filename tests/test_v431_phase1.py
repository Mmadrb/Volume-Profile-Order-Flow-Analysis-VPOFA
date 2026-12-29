"""Decision safety tests: shared decision rule, net PnL, no leakage, migration."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

import decision_engine as de
import ml_pipeline as mp
import storage
from helpers import make_df


def _cfg():
    return mp.MLConfig(n_folds=3, min_test_bars=30)


def test_decide_bar_matches_backtest():
    cfg = _cfg()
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
        dec = de.decide_bar(sig_match, oof, atrs[i] / closes[i] * 100.0, cfg,
                            model_valid=True)
        assert dec.size_factor == pytest.approx(t["size"])
        checked += 1
    assert checked >= 2


def test_backtest_net_pnl_reconciles_and_has_ci():
    cfg = _cfg()
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    res = mp.run_backtest(df, trained, None, cfg, initial_capital=10000.0)
    assert res.total_trades > 0

    total = 0.0
    for t in res.trade_log:
        assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["entry_fee"] - t["exit_fee"])
        assert t["commission"] == pytest.approx(t["entry_fee"] + t["exit_fee"])
        assert t["entry_fee"] > 0 and t["exit_fee"] > 0
        assert t["slippage"] > 0
        total += t["pnl"]
    equity = res.equity_curve[-1]
    assert equity - 10000.0 == pytest.approx(total - res.funding_total, abs=1e-6)
    assert abs(res.reconciliation_error) < 1e-6
    assert res.total_pnl_pct == pytest.approx((equity - 10000.0) / 10000.0 * 100)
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
    cfg = _cfg()
    df = make_df(430)
    X = mp.build_feature_matrix(df, None, cfg)
    y = mp.generate_labels(df, cfg)
    trained = mp.train_model(X, y, "TEST/USDT", "1h", cfg, close_prices=df["close"])
    assert trained.is_valid, trained.error
    assert seen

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
        assert len(val_idx) > 0
        assert val_idx.isdisjoint(test_idx)
        assert val_idx <= train_idx and fit_idx <= train_idx
        assert val_idx.isdisjoint(fit_idx)
        assert len(val_idx) < len(train_idx)
        assert max(fit_df.index) < min(val_df.index)


def test_storage_migration_drops_obsolete_forecast_table(tmp_path, monkeypatch):
    db_file = tmp_path / "old.db"
    monkeypatch.setenv("VPOFA_DB_PATH", str(db_file))
    old_name = "kronos" + "_forecasts"
    conn = sqlite3.connect(db_file)
    conn.execute(f"CREATE TABLE {old_name} (id INTEGER PRIMARY KEY, x TEXT)")
    conn.commit()
    conn.close()

    storage.init_db()
    with storage.get_conn() as conn:
        names = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
    assert old_name not in names
    assert {"users", "paper_trades", "training_runs", "audit_log",
            "experiments", "approvals"} <= names
    # New tables work.
    storage.save_experiment({"experiment_id": "exp-1", "symbols": "BTCUSDT"})
    assert storage.get_experiment("exp-1")["symbols"] == "BTCUSDT"
    aid = storage.request_approval("deploy_model", "exp-1")
    storage.decide_approval(aid, False, "owner", role="owner")
    assert storage.list_approvals(status="rejected")[0]["id"] == aid
