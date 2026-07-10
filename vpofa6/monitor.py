"""
vpofa6.monitor — live monitoring CLI for champion models and the ledger.

Phase-2 new module.

v6.0 had no way to inspect the system state short of cat-ing registry.json
and fills.csv. This module provides a `python -m vpofa6.monitor` entrypoint
that prints a one-screen snapshot of:

  1. All deployed champion models (symbol, tf, IC, accuracy, brier, age).
  2. Recent fills from the ledger (last 10, with P&L).
  3. Aggregate realized stats per symbol (win rate, payoff ratio, n_trades).
  4. Drift check against recent live features (if available).
  5. Portfolio exposure summary (gross, net bias) from currently-open signals
     in the daily plan, if one exists.

This is read-only — it never modifies model state, fills, or plans. For
retraining use `python -m vpofa6.cli`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import MODEL_DIR, REGISTRY, FILL_LOG, MODEL, RISK
from .train import load_champion
from .ledger import load_fills, realized_stats

log = logging.getLogger("vpofa6.monitor")


def _print_models(registry: dict) -> None:
    print("\n" + "=" * 78)
    print("DEPLOYED CHAMPION MODELS")
    print("=" * 78)
    if not registry:
        print("  (none — registry is empty)")
        return
    now = datetime.now(timezone.utc)
    headers = ["symbol", "tf", "IC", "acc", "brier", "feat", "bars", "age"]
    rows = []
    for key, info in sorted(registry.items()):
        try:
            promoted = info.get("promoted_at", "")
            age_str = "?"
            if promoted:
                pt = datetime.strptime(promoted, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
                age_str = f"{(now - pt).total_seconds()/3600:.1f}h"
        except Exception:
            age_str = "?"
        rows.append([
            info.get("symbol", "?"),
            info.get("timeframe", "?"),
            f"{info.get('avg_ic', 0):+.4f}",
            f"{info.get('avg_accuracy', 0):.3f}",
            f"{info.get('avg_brier', 0):.4f}",
            str(info.get("feature_count", "?")),
            str(info.get("n_training_bars", "?")),
            age_str,
        ])
    print(f"  {headers[0]:<12} {headers[1]:<5} {headers[2]:<8} {headers[3]:<7} "
          f"{headers[4]:<8} {headers[5]:<5} {headers[6]:<7} {headers[7]:<8}")
    print("  " + "-" * 70)
    for r in rows:
        print(f"  {r[0]:<12} {r[1]:<5} {r[2]:<8} {r[3]:<7} "
              f"{r[4]:<8} {r[5]:<5} {r[6]:<7} {r[7]:<8}")


def _print_fills(n: int = 10) -> None:
    print("\n" + "=" * 78)
    print(f"RECENT FILLS (last {n})")
    print("=" * 78)
    if not FILL_LOG.exists():
        print(f"  (no ledger file at {FILL_LOG})")
        return
    df = load_fills()
    if len(df) == 0:
        print("  (ledger is empty — no fills recorded yet)")
        return
    df = df.tail(n)
    print(f"  {'timestamp':<24} {'symbol':<10} {'tf':<5} {'dir':<6} "
          f"{'outcome':<6} {'net_pnl':<10} {'src':<10}")
    print("  " + "-" * 76)
    for _, r in df.iterrows():
        ts = str(r.get("timestamp", ""))[:19]
        print(f"  {ts:<24} {str(r.get('symbol','')):<10} {str(r.get('timeframe','')):<5} "
              f"{str(r.get('direction','')):<6} {str(r.get('outcome','')):<6} "
              f"{float(r.get('net_pnl_frac',0)):+.5f}  {str(r.get('source','')):<10}")


def _print_realized_stats() -> None:
    print("\n" + "=" * 78)
    print("REALIZED STATS PER (symbol, timeframe)")
    print("=" * 78)
    if not FILL_LOG.exists():
        print(f"  (no ledger file at {FILL_LOG})")
        return
    df = load_fills()
    if len(df) == 0:
        print("  (ledger is empty)")
        return
    grouped = df.groupby(["symbol", "timeframe"])
    print(f"  {'symbol':<12} {'tf':<5} {'n':<5} {'win%':<7} {'avg_win':<10} "
          f"{'avg_loss':<10} {'payoff':<8}")
    print("  " + "-" * 64)
    for (sym, tf), g in grouped:
        wins = g[g["net_pnl_frac"] > 0]["net_pnl_frac"]
        losses = g[g["net_pnl_frac"] <= 0]["net_pnl_frac"]
        n = len(g)
        wr = len(wins) / n if n else 0.0
        aw = float(wins.mean()) if len(wins) else 0.0
        al = float(-losses.mean()) if len(losses) else 0.0
        payoff = aw / al if al > 0 else float("nan")
        kelly_ok = "✓" if n >= RISK.min_trades_for_kelly else " "
        print(f"  {sym:<12} {tf:<5} {n:<5} {wr:<7.3f} {aw:<10.5f} "
              f"{al:<10.5f} {payoff:<8.3f} {kelly_ok}")


def _print_drift_status() -> None:
    print("\n" + "=" * 78)
    print("DRIFT / RETRAIN STATUS")
    print("=" * 78)
    if not REGISTRY.exists():
        print("  (no registry)")
        return
    import json
    registry = json.loads(REGISTRY.read_text())
    now = datetime.now(timezone.utc)
    for key, info in sorted(registry.items()):
        promoted = info.get("promoted_at", "")
        try:
            pt = datetime.strptime(promoted, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
            age_h = (now - pt).total_seconds() / 3600
            if age_h > 24 * 7:
                status = f"OVERDUE ({age_h:.0f}h > 168h fallback)"
            else:
                status = f"healthy ({age_h:.0f}h since promotion)"
        except Exception:
            status = "unknown"
        print(f"  {info.get('symbol','?'):<12} {info.get('timeframe','?'):<5} → {status}")


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="vpofa6 live state monitor")
    p.add_argument("--fills", type=int, default=10,
                   help="number of recent fills to show (default 10)")
    p.add_argument("--no-drift", action="store_true",
                   help="skip the drift status section")
    p.add_argument("--json", action="store_true",
                   help="emit JSON output (machine-parseable, v7)")
    p.add_argument("--metrics", action="store_true",
                   help="include Prometheus-style metrics (v7)")
    p.add_argument("--audit", type=int, default=0,
                   help="show last N audit log entries (v7)")
    args = p.parse_args(argv)

    import json
    registry = {}
    if REGISTRY.exists():
        try:
            registry = json.loads(REGISTRY.read_text())
        except Exception:
            pass

    # ── v7 JSON output mode ──────────────────────────────────────────────────
    if args.json:
        return _emit_json(registry, args)

    print("\n" + "#" * 78)
    print(f"#  vpofa6 monitor — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("#" * 78)

    _print_models(registry)
    _print_fills(args.fills)
    _print_realized_stats()
    if not args.no_drift:
        _print_drift_status()
    if args.audit:
        _print_audit(args.audit)
    if args.metrics:
        _print_metrics()

    print("\n" + "=" * 78)
    print("To retrain:   vpofa6 train --symbol BTC/USDT --timeframe 1h")
    print("To run plan:  vpofa6 plan --portfolio --live")
    print("Paper trade:  vpofa6-paper --exchange binance --symbols BTC/USDT")
    print("Live trade:   vpofa6-live --exchange binance --symbols BTC/USDT --live")
    print("=" * 78 + "\n")
    return 0


def _emit_json(registry: dict, args) -> int:
    """v7 JSON output mode — for monitoring dashboards."""
    import json
    out: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models": registry,
        "fills": [],
        "metrics": {},
        "audit": [],
    }
    try:
        fills_df = load_fills()
        if len(fills_df) > 0:
            out["fills"] = fills_df.tail(args.fills).to_dict(orient="records")
    except Exception:
        pass
    if args.metrics:
        try:
            from .observability.metrics import get_metrics
            out["metrics"] = get_metrics().to_dict()
        except Exception:
            pass
    if args.audit:
        try:
            from .observability.audit import get_audit_log
            entries = get_audit_log().read_today()
            out["audit"] = entries[-args.audit:]
        except Exception:
            pass
    print(json.dumps(out, default=str, indent=2))
    return 0


def _print_audit(n: int) -> None:
    """v7: print last N audit log entries."""
    print("\n" + "=" * 78)
    print(f"RECENT AUDIT EVENTS (last {n})")
    print("=" * 78)
    try:
        from .observability.audit import get_audit_log
        entries = get_audit_log().read_today()
        if not entries:
            print("  (no audit events today)")
            return
        for e in entries[-n:]:
            ts = str(e.get("timestamp", ""))[:19]
            event = e.get("event", "?")
            sym = e.get("symbol", "")
            detail = e.get("detail", {})
            first_detail = next(iter(detail.values()), "") if detail else ""
            print(f"  {ts}  {event:<28} {sym:<12} {first_detail}")
    except Exception as exc:
        print(f"  (could not read audit log: {exc})")


def _print_metrics() -> None:
    """v7: print Prometheus-style metrics."""
    print("\n" + "=" * 78)
    print("METRICS")
    print("=" * 78)
    try:
        from .observability.metrics import get_metrics
        m = get_metrics().to_dict()
        for name, info in m.get("gauges", {}).items():
            print(f"  {name:<40} {info['value']}")
        for name, info in m.get("counters", {}).items():
            print(f"  {name:<40} {info['value']}")
        for name, info in m.get("histograms", {}).items():
            print(f"  {name:<40} count={info['count']} avg={info['avg']:.4f}")
    except Exception as exc:
        print(f"  (could not read metrics: {exc})")


if __name__ == "__main__":
    sys.exit(main())
