"""Baseline backtest on real Binance data: VPOFA VP rule without ML.

The baseline arm has no regime filter and no model. It answers one question:
does the fixed Volume Profile rule show an edge on real data after costs?

Data: frozen CSV files built by fetch_binance_data.py from data.binance.vision
(USDT-M perpetual monthly klines, zip SHA-256 checked, no open candles).

Rules (same as the paper runner):
  - signal at the close of bar i (full 200-bar VP window, valid ATR);
  - entry at the close of bar i+1; the entry bar is not marked;
  - stop checked before the target inside a bar; time exit after N bars;
  - one position at a time; 10,000 USD per dataset;
  - PnL net of fees, slippage and flat funding.

Run from the VPOFA folder:
  ../.venv/bin/python run_baseline_backtest.py \
      --symbols BTCUSDT ETHUSDT --timeframes 4h 1h \
      --start 2021-01 --end 2026-11 --out results/baseline_multi_year.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from data_layer import load_frozen_csv
from research_engine import run_regime_backtest
from strategy_engine import CostModel, StrategyRiskConfig

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_FROZEN_DIR = PROJECT_DIR / "data" / "binance" / "frozen" / "um"
SYMBOL_LABELS = {"BTCUSDT": "BTC/USDT", "ETHUSDT": "ETH/USDT"}
COST_LEVELS_PCT = (0.0, 0.14, 0.30)

DATA_NOTE = (
    "Frozen Binance USDT-M perpetual data from data.binance.vision (monthly "
    "klines, zip checksums verified by fetch_binance_data.py, open candles "
    "dropped). Baseline = VPOFA VP rule without ML regime filter. Signal at bar "
    "close; entry at next bar close; entry bar not marked; stop checked before "
    "target; one position at a time. PnL is net of fees, slippage and flat "
    "funding for each cost level (round trip %). 10,000 USD initial capital "
    "per dataset. A negative net return means the rule has no edge on this "
    "sample, not a proven permanent loss."
)


def _month_start(value: str) -> pd.Timestamp:
    return pd.Timestamp(value + "-01", tz="UTC")


def _slice_months(df: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    out = df
    if start:
        out = out.loc[out.index >= _month_start(start)]
    if end:
        nxt = _month_start(end) + pd.offsets.MonthBegin(1)
        out = out.loc[out.index < nxt]
    return out


def run_one(df: pd.DataFrame, label: str, tf: str, cost_pct: float,
            risk: StrategyRiskConfig, *, vp_window: int, vp_bins: int,
            seed: int) -> dict[str, Any]:
    res = run_regime_backtest(
        df, None, symbol=label, timeframe=tf, costs=CostModel.from_pct(cost_pct),
        risk=risk, regime_enabled=False, arm="baseline", initial_capital=10000.0,
        vp_window=int(vp_window), vp_bins=int(vp_bins), seed=int(seed),
    )
    ci = [res.expectancy_ci_low, res.expectancy_ci_high]
    return {
        "cost_round_trip_pct": float(cost_pct),
        "trades": int(res.total_trades),
        "long_trades": int(res.long_trades),
        "short_trades": int(res.short_trades),
        "net_pnl": round(float(res.net_pnl), 4),
        "net_pnl_pct": round(float(res.total_pnl_pct), 4),
        "expectancy": round(float(res.expectancy), 4),
        "expectancy_ci": [None if x is None else round(float(x), 4) for x in ci],
        "win_rate": round(float(res.win_rate), 4),
        "profit_factor": round(float(res.profit_factor), 4),
        "max_drawdown_pct": round(float(res.max_drawdown_pct), 4),
        "sharpe_ratio": round(float(res.sharpe_ratio), 4),
        "avg_holding_bars": round(float(res.avg_holding_bars), 3),
        "fees_total": round(float(res.fees_total), 4),
        "slippage_total": round(float(res.slippage_total), 4),
        "funding_total": round(float(res.funding_total), 4),
        "reconciliation_error": float(res.reconciliation_error),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VPOFA baseline backtest on frozen Binance data")
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--timeframes", nargs="+", default=["4h", "1h"])
    ap.add_argument("--frozen-dir", default=str(DEFAULT_FROZEN_DIR))
    ap.add_argument("--start", default=None, help="First month YYYY-MM (default: all data)")
    ap.add_argument("--end", default=None, help="Last month YYYY-MM (default: all data)")
    ap.add_argument("--costs", default="0,0.14,0.30", help="CSV round-trip cost %% levels")
    ap.add_argument("--vp-window", type=int, default=200)
    ap.add_argument("--vp-bins", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--out", default=str(PROJECT_DIR / "results" / "baseline_multi_year.json"))
    args = ap.parse_args(argv)

    costs = [float(x) for x in str(args.costs).split(",") if str(x).strip()]
    frozen_dir = Path(args.frozen_dir)
    risk = StrategyRiskConfig(risk_per_trade_pct=float(args.risk_pct))
    out: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_note": DATA_NOTE,
        "config": {
            "symbols": list(args.symbols), "timeframes": list(args.timeframes),
            "start": args.start, "end": args.end, "costs_round_trip_pct": costs,
            "vp_window": int(args.vp_window), "vp_bins": int(args.vp_bins),
            "seed": int(args.seed), "risk_per_trade_pct": float(args.risk_pct),
            "initial_capital": 10000.0, "max_account_positions": int(risk.max_account_positions),
            "regime_filter": False,
        },
        "datasets": {},
    }

    for symbol in args.symbols:
        label = SYMBOL_LABELS.get(symbol.upper(), symbol.upper())
        for tf in args.timeframes:
            path = frozen_dir / f"{symbol.upper()}-{tf}.csv"
            if not path.exists():
                print(f"ERROR: missing frozen file {path}", file=sys.stderr)
                return 1
            df = load_frozen_csv(path, symbol.upper(), tf)
            df = _slice_months(df, args.start, args.end)
            key = f"{label} {tf}"
            meta = {
                "symbol": label, "timeframe": tf, "rows": int(len(df)),
                "first": str(df.index[0]) if len(df) else None,
                "last": str(df.index[-1]) if len(df) else None,
                "file": str(path.name), "results": [],
            }
            print(f"{key}: {meta['rows']} bars {meta['first']} .. {meta['last']}", flush=True)
            for cost_pct in costs:
                row = run_one(df, label, tf, cost_pct, risk, vp_window=args.vp_window,
                              vp_bins=args.vp_bins, seed=args.seed)
                meta["results"].append(row)
                print(
                    f"  cost {cost_pct:.2f}%: trades={row['trades']} net={row['net_pnl']:.2f} "
                    f"({row['net_pnl_pct']:.2f}%) win={row['win_rate'] * 100:.1f}% "
                    f"PF={row['profit_factor']:.3f} DD={row['max_drawdown_pct']:.2f}% "
                    f"Sharpe={row['sharpe_ratio']:.2f}",
                    flush=True,
                )
            out["datasets"][key] = meta

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
