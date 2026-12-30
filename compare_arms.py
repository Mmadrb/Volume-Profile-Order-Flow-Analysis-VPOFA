"""Four-way comparison on frozen data (V4.3.1_FIX_PLAN.md section 2).

  A  baseline         VP signal + ML score
  B  Kronos only      sign of the expected move + Kronos gate (no VP, no ML)
  C  feature fusion   A with the 12 Kronos columns in the ML model
  D  decision fusion  C plus the Kronos gate

All arms use the same bars, labels, folds and costs, and trade only on
walk-forward test bars. Arm A needs no Kronos model or PyTorch.

  python fetch_binance_data.py --symbols BTCUSDT ETHUSDT --timeframe 4h --start 2024-01
  python compare_arms.py --arms A
  python compare_arms.py --arms A B C D --bars 1500
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

import ml_pipeline as mp
from kronos_engine import (
    KronosConfig, KronosForecaster, build_kronos_feature_matrix, evaluate_kronos_forecasts,
)

PROJECT_DIR = Path(__file__).resolve().parent
ARMS = ("A", "B", "C", "D")
PAIRS = (("D", "A"), ("C", "A"), ("D", "C"), ("B", "A"))
COSTS_PCT = (0.20, 0.30, 0.50)     # round trip
BASE_COST_PCT = 0.30
MIN_TRADES = 100


# ── data ─────────────────────────────────────────────────────────────────────

def load_frozen(path: Path, timeframe: str, bars: int = 0) -> tuple[pd.DataFrame, str]:
    """Read a frozen CSV, check its SHA-256 file and add the order-flow columns."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = Path(str(path) + ".sha256").read_text().split()[0]
    if digest != expected:
        raise ValueError(f"{path.name}: SHA-256 does not match its .sha256 file.")
    raw = pd.read_csv(path)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw["open_time"], utc=True)).tz_localize(None)
    df = raw[["open", "high", "low", "close", "volume"]].astype(float)
    if bars:
        df = df.tail(bars)
    return mp.compute_order_flow(df, timeframe), digest


def arm_config(cfg: mp.MLConfig, arm: str) -> mp.MLConfig:
    return dataclasses.replace(
        cfg, use_kronos=arm != "A",
        kronos_use_features=arm in ("C", "D"), kronos_use_gate=arm in ("B", "D"),
    )


def with_cost(cfg: mp.MLConfig, round_trip_pct: float) -> mp.MLConfig:
    """Change the commission so fees + slippage add up to the given round trip."""
    slip = cfg.backtest_slippage_bps / 10000.0
    return dataclasses.replace(cfg, backtest_commission=round_trip_pct / 200.0 - slip)


# ── statistics ───────────────────────────────────────────────────────────────

def trade_table(trades: list[dict], symbol: str, folds: list[tuple[Any, Any]]) -> pd.DataFrame:
    """One row per trade with size-neutral returns and its walk-forward fold."""
    rows = []
    for t in trades:
        net = t["pnl"] - t["funding"]
        risk = t["notional"] * abs(t["entry"] - t["stop"]) / t["entry"]
        fold = next((k for k, (a, b) in enumerate(folds) if a <= t["signal_time"] <= b), -1)
        rows.append({
            "symbol": symbol, "time": t["signal_time"], "fold": fold,
            "direction": t["direction"], "bars": t["bars"], "exit": t["type"],
            "net_pct": net / t["notional"] * 100.0, "r": net / risk if risk > 0 else np.nan,
        })
    cols = ["symbol", "time", "fold", "direction", "bars", "exit", "net_pct", "r"]
    return pd.DataFrame(rows, columns=cols)


def block_bootstrap_ci(t: pd.DataFrame, block: pd.Timedelta, n: int = 2000, seed: int = 42) -> dict:
    """95% CI of mean net % and win rate, resampling calendar blocks.

    Blocks are shared by all symbols, because BTC and ETH move together.
    """
    if len(t) == 0:
        return {"net_pct": None, "win_rate": None}
    key = (pd.to_datetime(t["time"]) - pd.to_datetime(t["time"]).min()) // block
    g = t.assign(win=t["net_pct"] > 0).groupby(key.to_numpy())
    sums = g["net_pct"].sum().to_numpy()
    wins = g["win"].sum().to_numpy()
    counts = g.size().to_numpy()
    if len(counts) < 2:
        return {"net_pct": None, "win_rate": None}
    idx = np.random.default_rng(seed).integers(0, len(counts), size=(n, len(counts)))
    total = counts[idx].sum(axis=1)

    def _ci(v: np.ndarray) -> list[float]:
        return [round(float(q), 4) for q in np.percentile(v[idx].sum(axis=1) / total, [2.5, 97.5])]

    return {"net_pct": _ci(sums), "win_rate": _ci(wins)}


def summarize(t: pd.DataFrame, block: pd.Timedelta) -> dict[str, Any]:
    if len(t) == 0:
        return {"trades": 0}
    gain = t.loc[t["net_pct"] > 0, "net_pct"].sum()
    loss = -t.loc[t["net_pct"] < 0, "net_pct"].sum()
    ci = block_bootstrap_ci(t, block)
    return {
        "trades": len(t),
        "long": int((t["direction"] == "LONG").sum()),
        "short": int((t["direction"] == "SHORT").sum()),
        "win_rate": round(float((t["net_pct"] > 0).mean()), 4),
        "win_rate_ci": ci["win_rate"],
        "expectancy_net_pct": round(float(t["net_pct"].mean()), 4),
        "expectancy_ci": ci["net_pct"],
        "expectancy_r": round(float(t["r"].mean()), 4),
        "profit_factor": round(float(gain / loss), 3) if loss > 0 else None,
        "avg_bars": round(float(t["bars"].mean()), 1),
    }


def verdict(t: pd.DataFrame, summary: dict, span: tuple[Any, Any], n_symbols: int) -> str:
    """The plan's decision rule. Every condition must hold before claiming an edge."""
    if summary["trades"] < MIN_TRADES:
        return f"not enough data ({summary['trades']} trades, need {MIN_TRADES})"
    ci = summary["expectancy_ci"]
    if ci is None or ci[0] <= 0:
        if ci is not None and ci[1] < 0:
            return "loses money after costs (95% CI below zero)"
        return "no measurable edge (95% CI includes zero)"
    by_symbol = t.groupby("symbol")["net_pct"].mean()
    if n_symbols < 2 or len(by_symbol) < n_symbols or (by_symbol <= 0).any():
        return "no claim: the result does not repeat on every asset"
    edges = pd.date_range(span[0], span[1], periods=4)
    third = np.clip(np.searchsorted(edges, pd.to_datetime(t["time"]), side="right") - 1, 0, 2)
    if int((t.groupby(third)["net_pct"].mean() > 0).sum()) < 2:
        return "no claim: the result does not repeat in two of three periods"
    return "passes the rule on this data; confirm with paper trading"


# ── one symbol ───────────────────────────────────────────────────────────────

def run_symbol(
    symbol: str, path: Path, timeframe: str, arms: list[str], cfg: mp.MLConfig,
    bars: int = 0, forecaster: Optional[KronosForecaster] = None,
) -> dict[str, Any]:
    df, digest = load_frozen(path, timeframe, bars)
    labels = mp.generate_labels(df, cfg)
    kronos_df = None
    if set(arms) - {"A"}:
        forecaster = forecaster or KronosForecaster(KronosConfig(
            model_id=cfg.kronos_model, lookback=cfg.kronos_lookback, pred_len=cfg.kronos_pred_len,
            sample_count=cfg.kronos_sample_count, temperature=cfg.kronos_temperature,
            top_p=cfg.kronos_top_p,
        ))
        if not forecaster.available:
            raise RuntimeError(f"Kronos is not available: {forecaster.unavailable_reason()}")

        def _progress(done: int, total: int) -> None:
            if done % 50 == 0 or done == total:
                print(f"{symbol}: Kronos {done}/{total} bars", file=sys.stderr, flush=True)

        kronos_df = build_kronos_feature_matrix(
            df, forecaster, symbol=symbol, timeframe=timeframe, progress_cb=_progress)

    models: dict[bool, mp.TrainedModel] = {}

    def _model(with_kronos: bool) -> mp.TrainedModel:
        if with_kronos not in models:
            c = arm_config(cfg, "C" if with_kronos else "A")
            X = mp.build_feature_matrix(df, None, c, kronos_df=kronos_df if with_kronos else None)
            models[with_kronos] = mp.train_model(
                X, labels, symbol, timeframe, c, close_prices=df["close"])
            if not models[with_kronos].is_valid:
                raise RuntimeError(f"{symbol}: training failed: {models[with_kronos].error}")
        return models[with_kronos]

    out: dict[str, Any] = {"symbol": symbol, "data_sha256": digest, "bars": len(df),
                           "from": str(df.index[0]), "to": str(df.index[-1]), "arms": {}}
    for arm in arms:
        model = _model(arm in ("C", "D"))      # B only borrows A's test bars
        oos = model.oof_scores.dropna().index
        rows = model.oof_scores.index
        folds = [(rows[f.test_start], rows[f.test_end]) for f in model.fold_results]
        res: dict[str, Any] = {
            "oos_bars": len(oos), "oos_from": oos[0], "oos_to": oos[-1], "n_folds": len(folds),
            "model_accuracy": model.avg_accuracy, "model_ic": model.avg_ic, "costs": {},
        }
        for cost in COSTS_PCT:
            bt = mp.run_backtest(
                df, model, None, with_cost(arm_config(cfg, arm), cost), kronos_df=kronos_df,
                signal_source="kronos" if arm == "B" else "vp",
            )
            res["costs"][cost] = {
                "trades": trade_table(bt.trade_log, symbol, folds), "scan": bt.scan_counts,
                "return_pct": bt.total_pnl_pct, "max_dd_pct": bt.max_drawdown_pct,
                "sharpe": bt.sharpe_ratio,
            }
        out["arms"][arm] = res
    if kronos_df is not None:
        h = int(cfg.kronos_pred_len)
        oos = out["arms"][arms[0]]
        realized = (df["close"].shift(-h) / df["close"] - 1.0) * 100.0
        k = kronos_df.loc[oos["oos_from"]:oos["oos_to"]]
        out["forecast"] = evaluate_kronos_forecasts([
            {"expected_ret_pct": r["kronos_exp_ret_pct"], "up_prob": r["kronos_up_prob"],
             "uncertainty_pct": r["kronos_uncertainty_pct"], "edge": r["kronos_edge"],
             "realized_ret_pct": realized.get(ts)}
            for ts, r in k.iterrows()
        ], round_trip_cost_pct=mp.round_trip_cost_pct(cfg))
    return out


# ── report ───────────────────────────────────────────────────────────────────

def build_report(results: list[dict], arms: list[str], cfg: mp.MLConfig, timeframe: str) -> dict:
    step = pd.Timedelta(timeframe.replace("m", "min"))
    block = step * int(cfg.label_horizon) * 5
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_sha256": hashlib.sha256(b"".join(
            (PROJECT_DIR / f).read_bytes()
            for f in ("ml_pipeline.py", "decision_engine.py", "kronos_engine.py", "compare_arms.py")
        )).hexdigest(),
        "timeframe": timeframe, "config": dataclasses.asdict(cfg),
        "data": [{k: r[k] for k in ("symbol", "data_sha256", "bars", "from", "to")} for r in results],
        "forecast": {r["symbol"]: r["forecast"] for r in results if "forecast" in r},
        "arms": {}, "differences": {},
    }
    tables: dict[str, pd.DataFrame] = {}
    for arm in arms:
        per = {r["symbol"]: r["arms"][arm] for r in results}
        frames = {c: pd.concat([p["costs"][c]["trades"] for p in per.values()], ignore_index=True)
                  for c in COSTS_PCT}
        t = tables[arm] = frames[BASE_COST_PCT]
        pooled = summarize(t, block)
        span = (min(p["oos_from"] for p in per.values()), max(p["oos_to"] for p in per.values()))
        mid = span[0] + (span[1] - span[0]) / 2
        symbols = {}
        for sym, p in per.items():
            base = p["costs"][BASE_COST_PCT]
            ts = base["trades"]
            symbols[sym] = {
                **summarize(ts, block), "scan_while_flat": base["scan"], "oos_bars": p["oos_bars"],
                "trades_per_1000_bars": round(len(ts) / p["oos_bars"] * 1000, 1),
                "exposure": round(float(ts["bars"].sum()) / p["oos_bars"], 3),
                "return_pct": round(base["return_pct"], 2), "max_dd_pct": round(base["max_dd_pct"], 2),
                "sharpe_realized": round(base["sharpe"], 2),
                "model_accuracy": round(p["model_accuracy"], 4), "model_ic": round(p["model_ic"], 4),
            }
        report["arms"][arm] = {
            "pooled": pooled, "verdict": verdict(t, pooled, span, len(per)), "symbols": symbols,
            "halves": {"first": summarize(t[t["time"] < mid], block),
                       "second": summarize(t[t["time"] >= mid], block)},
            "cost_sensitivity": {f"{c:.2f}": summarize(f, block) for c, f in frames.items()},
        }
    for x, y in PAIRS:
        if x not in tables or y not in tables:
            continue
        rows = []
        for r in results:
            for k in range(r["arms"][x]["n_folds"]):
                cell = {}
                for a in (x, y):
                    f = tables[a]
                    f = f[(f["symbol"] == r["symbol"]) & (f["fold"] == k)]
                    cell[a] = (len(f), float(f["net_pct"].mean()) if len(f) else None)
                both = cell[x][1] is not None and cell[y][1] is not None
                rows.append({
                    "symbol": r["symbol"], "fold": k + 1, f"{x}_trades": cell[x][0],
                    f"{y}_trades": cell[y][0],
                    "diff_net_pct": round(cell[x][1] - cell[y][1], 4) if both else None,
                })
        report["differences"][f"{x}-{y}"] = rows
    return report


def to_markdown(rep: dict) -> str:
    def _f(v: Any, spec: str = "") -> str:
        if v is None:
            return "–"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(format(x, "+.3f") for x in v) + "]"
        return format(v, spec)

    lines = [f"# Arm comparison, {rep['timeframe']}, {rep['created_at']}", ""]
    for d in rep["data"]:
        lines.append(f"- {d['symbol']}: {d['bars']} bars, {d['from']} to {d['to']}, "
                     f"data {d['data_sha256'][:12]}")
    lines += ["", f"Round-trip cost {BASE_COST_PCT:.2f}%. Net % is per trade, on notional, "
              "after fees, slippage and flat funding.", "",
              "| Arm | Trades | Win rate | Net % per trade | 95% CI | R | Profit factor | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for arm, a in rep["arms"].items():
        p = a["pooled"]
        lines.append(f"| {arm} | {p['trades']} | {_f(p.get('win_rate'), '.1%')} | "
                     f"{_f(p.get('expectancy_net_pct'), '+.3f')} | {_f(p.get('expectancy_ci'))} | "
                     f"{_f(p.get('expectancy_r'), '+.3f')} | {_f(p.get('profit_factor'))} | {a['verdict']} |")
    lines += ["", "## By asset", "",
              "| Arm | Asset | Trades | per 1,000 bars | Net % | Return % | Max DD % | Model IC | "
              "Signals / bars scanned | Rejects |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in rep["arms"].items():
        for sym, s in a["symbols"].items():
            sc = s["scan_while_flat"]
            rej = ", ".join(f"{k} {v}" for k, v in sorted(sc["rejects"].items(), key=lambda kv: -kv[1]))
            lines.append(f"| {arm} | {sym} | {s['trades']} | {s['trades_per_1000_bars']} | "
                         f"{_f(s.get('expectancy_net_pct'), '+.3f')} | {s['return_pct']:+.2f} | "
                         f"{s['max_dd_pct']:.2f} | {s['model_ic']:+.3f} | "
                         f"{sc['signals']} / {sc['bars']} | {rej or '–'} |")
    lines += ["", "## Halves and cost sensitivity (net % per trade)", "",
              "| Arm | First half | Second half | " + " | ".join(f"Cost {c:.2f}%" for c in COSTS_PCT) + " |",
              "|---|---|---|" + "---|" * len(COSTS_PCT)]
    for arm, a in rep["arms"].items():
        cells = [a["halves"]["first"], a["halves"]["second"], *a["cost_sensitivity"].values()]
        lines.append(f"| {arm} | " + " | ".join(
            f"{_f(c.get('expectancy_net_pct'), '+.3f')} (n={c['trades']})" for c in cells) + " |")
    for name, rows in rep["differences"].items():
        lines += ["", f"## {name}, fold by fold", ""]
        cols = list(rows[0])
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_f(r[c]) for c in cols) + " |" for r in rows]
    for sym, f in rep["forecast"].items():
        note = "" if f["reliable"] else " (n < 200: not reliable)"
        lines += ["", f"## Kronos forecast quality, {sym}{note}", ""]
        lines += [f"- {k}: {_f(f[k])}" for k in (
            "n_evaluated", "directional_hit_rate", "ic_spearman", "mae_pct", "brier_score", "log_loss")]
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p.add_argument("--timeframe", default="4h", choices=["5m", "15m", "1h", "4h", "1d"])
    p.add_argument("--arms", nargs="+", default=["A"], choices=ARMS)
    p.add_argument("--bars", type=int, default=0, help="use only the last N bars (0 = all)")
    p.add_argument("--samples", type=int, default=mp.ML_CFG.kronos_sample_count)
    p.add_argument("--data", default=str(PROJECT_DIR / "data" / "binance" / "frozen" / "um"))
    p.add_argument("--out", default=str(PROJECT_DIR / "results"))
    a = p.parse_args(argv)

    arms = sorted(set(a.arms))
    cfg = mp.MLConfig(kronos_sample_count=a.samples)
    jobs = [(s, Path(a.data) / f"{s}-{a.timeframe}.csv", a.timeframe, arms, cfg, a.bars)
            for s in a.symbols]
    # One process per symbol, except with Kronos: one model in memory at a time.
    if arms == ["A"] and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(len(jobs), 2)) as pool:
            results = list(pool.map(run_symbol, *zip(*jobs)))
    else:
        results = [run_symbol(*j) for j in jobs]

    rep = build_report(results, arms, cfg, a.timeframe)
    out = Path(a.out) / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{a.timeframe}-{''.join(arms)}"
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    md = to_markdown(rep)
    (out / "report.md").write_text(md)
    print(md)
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
