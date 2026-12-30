"""Four-arm comparison: same bars and folds for every arm, honest statistics."""

import hashlib

import numpy as np
import pandas as pd
import pytest

import compare_arms as ca
import kronos_engine as ke
import ml_pipeline as mp
from helpers import make_df
from test_kronos import FakePredictor


def _frozen(tmp_path, n=430):
    df = make_df(n)
    out = df[["open", "high", "low", "close", "volume"]].copy()
    out.insert(0, "open_time", df.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
    path = tmp_path / "BTCUSDT-1h.csv"
    out.to_csv(path, index=False)
    (tmp_path / "BTCUSDT-1h.csv.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  x\n")
    return path


def test_all_arms_share_test_bars_and_report(tmp_path):
    path = _frozen(tmp_path)
    cfg = mp.MLConfig(n_folds=3, min_test_bars=30)
    fc = ke.KronosForecaster(
        ke.KronosConfig(lookback=32, pred_len=10, sample_count=8, cache_dir=str(tmp_path / "c")),
        predictor=FakePredictor(drift=0.001))
    res = ca.run_symbol("BTCUSDT", path, "1h", list(ca.ARMS), cfg, forecaster=fc)
    spans = {(a["oos_bars"], a["oos_from"], a["oos_to"]) for a in res["arms"].values()}
    assert len(spans) == 1

    b = res["arms"]["B"]["costs"][0.30]
    assert len(b["trades"]) > 0 and set(b["trades"]["direction"]) == {"LONG"}   # fake drifts up
    assert b["trades"]["time"].min() >= res["arms"]["B"]["oos_from"]
    assert (b["trades"]["fold"] >= -1).all()

    rep = ca.build_report([res], list(ca.ARMS), cfg, "1h")
    assert set(rep["differences"]) == {"D-A", "C-A", "D-C", "B-A"}
    assert all(len(v) == 3 for v in rep["differences"].values())
    assert rep["forecast"]["BTCUSDT"]["n_evaluated"] > 0
    md = ca.to_markdown(rep)
    assert "| B |" in md and "Verdict" in md


def test_changed_data_file_is_refused(tmp_path):
    path = _frozen(tmp_path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        ca.load_frozen(path, "1h")


def test_cost_override_sets_the_round_trip():
    for c in ca.COSTS_PCT:
        assert mp.round_trip_cost_pct(ca.with_cost(mp.MLConfig(), c)) == pytest.approx(c)


def _trades(mean, n=150, symbols=("A", "B")):
    rng = np.random.default_rng(1)
    t = pd.DataFrame({
        "symbol": [symbols[i % len(symbols)] for i in range(n)],
        "time": pd.date_range("2025-01-01", periods=n, freq="1D"),
        "direction": "LONG", "bars": 3, "net_pct": mean + rng.normal(0, 1.0, n)})
    t["r"] = t["net_pct"]
    return t


@pytest.mark.parametrize("mean,n,expected", [
    (1.0, 150, "passes the rule"), (0.0, 150, "no measurable edge"),
    (-1.0, 150, "loses money"), (1.0, 20, "not enough data"),
])
def test_verdict_follows_the_plan(mean, n, expected):
    t = _trades(mean, n)
    s = ca.summarize(t, pd.Timedelta("5D"))
    assert ca.verdict(t, s, (t["time"].min(), t["time"].max()), 2).startswith(expected)


def test_verdict_needs_every_asset():
    t = _trades(1.0)
    t.loc[t["symbol"] == "B", "net_pct"] = -0.01
    s = ca.summarize(t, pd.Timedelta("5D"))
    assert s["expectancy_ci"][0] > 0
    assert "every asset" in ca.verdict(t, s, (t["time"].min(), t["time"].max()), 2)
