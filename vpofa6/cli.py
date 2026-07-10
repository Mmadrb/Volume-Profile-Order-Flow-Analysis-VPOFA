"""
vpofa6.cli — end-to-end pipeline runner.

Phase-2 refactor: added --live (use real exchange data instead of synthetic)
and --portfolio (multi-symbol plan with portfolio-level risk gates).

Usage examples:
    # Single-symbol synthetic run (the v6.0 default, still the fastest test)
    python -m vpofa6.cli --symbol BTC/USDT --timeframe 1h --bars 3000

    # Single-symbol LIVE run (needs ccxt + internet)
    python -m vpofa6.cli --symbol BTC/USDT --timeframe 1h --bars 3000 --live

    # Portfolio plan across the default universe with live data + portfolio
    # risk gates (correlation haircut, gross/net caps, VaR cap, drawdown breaker)
    python -m vpofa6.cli --portfolio --live

    # Monitor system state (read-only) — separate entrypoint
    python -m vpofa6.monitor
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import synthetic, ledger, sizing
from .config import MODEL, RISK, FILL_LOG, PLAN_DIR, DEFAULT_TIMEFRAMES
from .universe import DEFAULT_UNIVERSE
from .features.matrix import build_feature_matrix
from .labels import generate_labels
from .train import train_and_promote, load_champion
from .backtest import run_backtest
from .portfolio import Signal, manage_portfolio, audit_string
from .universe import get_meta

log = logging.getLogger("vpofa6.cli")


def _fetch_data(symbol: str, timeframe: str, n_bars: int, live: bool) -> pd.DataFrame:
    """Live or synthetic, single source for both."""
    if live:
        from .data import fetch_ohlcv
        return fetch_ohlcv(symbol, timeframe, limit=n_bars)
    return synthetic.trending_with_pullback(n=n_bars, seed=7)


def run_pipeline(symbol: str, timeframe: str, n_bars: int,
                  use_optuna: bool, seed: int, live: bool) -> int:
    """Single-symbol end-to-end: data → features → labels → CV → train → backtest → ledger."""
    log.info("=" * 72)
    log.info("STEP 1/6 — data (%s, n=%d bars)", "live" if live else "synthetic", n_bars)
    df = _fetch_data(symbol, timeframe, n_bars, live)
    log.info("  %d bars, %s -> %s", len(df), df.index[0], df.index[-1])

    log.info("STEP 2/6 — feature engineering (rolling volume profile, causal)")
    X, atr, regime = build_feature_matrix(df)
    if X.empty:
        log.error("not enough bars for feature warmup (need 250+)")
        return 1
    log.info("  %d bars x %d raw feature columns after warmup", *X.shape)

    log.info("STEP 3/6 — triple-barrier labeling")
    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, timeframe, symbol=symbol)
    common = X.index.intersection(labels_df.index)
    valid_mask = labels_df.loc[common, "y_valid"].values
    common = common[valid_mask]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]
    log.info("  %d labeled bars, positive rate=%.3f", len(y_c), float(y_c.mean()))

    log.info("STEP 4/6 — walk-forward CV + CatBoost + champion/challenger "
              "(use_optuna=%s)", use_optuna)
    model, role = train_and_promote(X_c, y_c, symbol, timeframe, use_optuna=use_optuna)
    log.info("  role=%s  avg_accuracy=%.4f  avg_ic=%.4f  avg_brier=%.4f  "
              "n_features=%d  n_train_bars=%d",
              role, model.avg_accuracy, model.avg_ic, model.avg_brier,
              len(model.feature_names), model.n_training_bars)

    log.info("STEP 5/6 — backtest (real fees + spread + slippage + funding)")
    scores = pd.Series(model.predict_proba(X_c), index=X_c.index)
    result = run_backtest(df, scores, atr.loc[common], regime.loc[common],
                           timeframe, symbol, min_ml_score=MODEL.min_ml_score)
    log.info("  %d trades  win_rate=%.3f  return=%.2f%%  "
              "fees=%.4f%%  spread=%.4f%%  slippage=%.4f%%  funding=%.4f%%",
              result.n_trades, result.win_rate, result.total_return_pct,
              result.total_fees * 100, result.total_spread * 100,
              result.total_slippage * 100, result.total_funding * 100)

    log.info("STEP 6/6 — persist fills to the ledger, compute Kelly size")
    n_written = ledger.record_backtest_trades(result.trades, symbol, timeframe,
                                               source="backtest")
    log.info("  %d fills appended to %s", n_written, FILL_LOG)
    latest_score = float(scores.iloc[-1]) if len(scores) else None
    size = sizing.realized_payoff_kelly_size(symbol, timeframe,
                                              ml_score=latest_score, source="backtest")
    log.info("  Kelly size recommendation: %s", size)

    log.info("=" * 72)
    log.info("PIPELINE COMPLETE — %s/%s ran data -> features -> labels -> "
              "cv -> train -> backtest -> ledger -> sizing without a single "
              "crash.", symbol, timeframe)
    return 0


def run_portfolio_plan(
    symbols: list[str],
    timeframes: list[str],
    n_bars: int,
    live: bool,
    plan_file: Path | None = None,
) -> int:
    """Multi-symbol portfolio plan with portfolio-level risk gates.

    For each (symbol, tf):
      1. Fetch data (live or synthetic)
      2. Build features
      3. Load deployed champion (skip if none deployed — that's the point of
         champion/challenger: undeployed means we don't trade)
      4. Score the latest bar
      5. If score >= min_ml_score, build a Signal with Kelly-proposed size
    Then run manage_portfolio on all candidates → emit plan.
    """
    log.info("=" * 72)
    log.info("PORTFOLIO PLAN — symbols=%d timeframes=%d live=%s",
              len(symbols), len(timeframes), live)

    signals: list[Signal] = []
    returns_by_symbol: dict[str, pd.Series] = {}

    for sym in symbols:
        meta = get_meta(sym)
        if meta is None or meta.disabled:
            log.info("  skip %s (not in universe or disabled)", sym)
            continue
        for tf in timeframes:
            try:
                df = _fetch_data(sym, tf, n_bars, live)
                if len(df) < 250:
                    log.warning("  skip %s/%s — only %d bars", sym, tf, len(df))
                    continue
                # Build features for the latest bar's score.
                X, atr, regime = build_feature_matrix(df)
                if X.empty:
                    continue
                # Save returns for portfolio correlation/VaR.
                rets = np.log(df["close"] / df["close"].shift(1)).dropna()
                returns_by_symbol[sym] = rets

                champion = load_champion(sym, tf)
                if champion is None or not champion.is_valid:
                    log.info("  skip %s/%s — no deployed champion", sym, tf)
                    continue
                if abs(champion.avg_ic) < RISK.min_abs_ic:
                    log.info("  skip %s/%s — champion |IC|=%.4f below min_abs_ic=%.4f",
                             sym, tf, champion.avg_ic, RISK.min_abs_ic)
                    continue

                latest_features = X.iloc[-1]
                ml_score = float(champion.predict_proba(latest_features))
                if ml_score < MODEL.min_ml_score:
                    log.info("  skip %s/%s — ml_score=%.3f below min_ml_score=%.3f",
                             sym, tf, ml_score, MODEL.min_ml_score)
                    continue

                # Kelly-proposed size — pre-portfolio haircut
                size_rec = sizing.realized_payoff_kelly_size(
                    sym, tf, ml_score=ml_score, source="backtest",
                )
                proposed_size = float(size_rec["size_frac"])
                if proposed_size <= 0:
                    continue

                # Direction from labels.direction_signal at the latest bar.
                from .labels import direction_signal
                df_lbl = df.copy()
                df_lbl["atr_smoothed"] = atr
                direction = direction_signal(df_lbl, len(df_lbl) - 1)

                signals.append(Signal(
                    symbol=sym, timeframe=tf, direction=direction,
                    ml_score=ml_score, proposed_size_frac=proposed_size,
                    stop_atr=float(atr.iloc[-1]),
                    entry_price=float(df["close"].iloc[-1]),
                ))
                log.info("  + candidate %s/%s dir=%s score=%.3f proposed_size=%.4f",
                         sym, tf, direction, ml_score, proposed_size)
            except Exception as exc:
                log.warning("  failed %s/%s: %s", sym, tf, str(exc)[:120])
                continue

    if not signals:
        log.info("NO CANDIDATES — no plan emitted.")
        return 0

    log.info("PORTFOLIO RISK — managing %d candidates", len(signals))
    book = manage_portfolio(signals, returns_by_symbol=returns_by_symbol)
    log.info("  %s", audit_string(book))

    if not book.plan_emitted:
        log.warning("PLAN REFUSED: %s", "; ".join(book.refusal_reasons))
        return 1

    # Emit the plan to a CSV in PLAN_DIR.
    if plan_file is None:
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        plan_file = PLAN_DIR / f"plan_{ts}.csv"

    rows = []
    for p in book.positions:
        rows.append({
            "symbol": p.symbol, "timeframe": p.timeframe,
            "direction": p.direction, "ml_score": round(p.ml_score, 4),
            "proposed_size_frac": round(p.proposed_size_frac, 5),
            "approved_size_frac": round(p.approved_size_frac, 5),
            "adjustments": "; ".join(p.adjustments) or "none",
        })
    pd.DataFrame(rows).to_csv(plan_file, index=False)
    log.info("PLAN EMITTED — %d positions written to %s", len(rows), plan_file)
    log.info("  gross=%.3f  net_bias=%+.3f  VaR95=%.4f  avg_corr=%.3f",
             book.gross_exposure, book.net_bias, book.var_95, book.avg_pairwise_corr)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="vpofa6 end-to-end pipeline runner")
    subparsers = p.add_subparsers(dest="command", help="sub-command")

    # ── Default (no subcommand) — v6.1 backward-compat path ─────────────────
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--timeframe", default="1h",
                    choices=["5m", "15m", "1h", "4h", "1d"])
    p.add_argument("--bars", type=int, default=3000)
    p.add_argument("--no-optuna", action="store_true",
                    help="skip HPO, use config default hyperparameters")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--live", action="store_true",
                    help="use live exchange data (ccxt) instead of synthetic")
    p.add_argument("--portfolio", action="store_true",
                    help="run multi-symbol portfolio plan with risk gates "
                         "(overrides --symbol/--timeframe)")
    p.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE),
                    help="comma-separated symbol list for --portfolio mode")
    p.add_argument("--timeframes", default=",".join(DEFAULT_TIMEFRAMES),
                    help="comma-separated timeframe list for --portfolio mode")

    # ── backtest ────────────────────────────────────────────────────────────
    bt = subparsers.add_parser("backtest", help="run a backtest")
    bt.add_argument("--symbol", default="BTC/USDT")
    bt.add_argument("--timeframe", default="1h", choices=["5m", "15m", "1h", "4h", "1d"])
    bt.add_argument("--bars", type=int, default=5000)
    bt.add_argument("--live", action="store_true")
    bt.add_argument("--leverage", type=float, default=1.0)
    bt.add_argument("--use-historical-funding", action="store_true",
                    help="fetch + use historical funding rates (v7)")
    bt.add_argument("--v7", action="store_true",
                    help="use v7 backtester (next-bar execution, full metrics)")

    # ── train ───────────────────────────────────────────────────────────────
    tr = subparsers.add_parser("train", help="train + promote a champion model")
    tr.add_argument("--symbol", default="BTC/USDT")
    tr.add_argument("--timeframe", default="1h", choices=["5m", "15m", "1h", "4h", "1d"])
    tr.add_argument("--bars", type=int, default=3000)
    tr.add_argument("--live", action="store_true")
    tr.add_argument("--no-optuna", action="store_true")

    # ── plan ────────────────────────────────────────────────────────────────
    pl = subparsers.add_parser("plan", help="emit a portfolio trade plan")
    pl.add_argument("--portfolio", action="store_true", default=True)
    pl.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    pl.add_argument("--timeframes", default=",".join(DEFAULT_TIMEFRAMES))
    pl.add_argument("--bars", type=int, default=3000)
    pl.add_argument("--live", action="store_true")

    # ── emergency-flatten ──────────────────────────────────────────────────
    ef = subparsers.add_parser("emergency-flatten",
                                help="flatten all open positions and exit")
    ef.add_argument("--exchange", default="binance",
                     choices=["binance", "bybit", "okx", "kucoin"])
    ef.add_argument("--symbol", default=None,
                     help="flatten only this symbol (default: all)")
    ef.add_argument("--testnet", action="store_true")
    ef.add_argument("--live", action="store_true")

    args = p.parse_args(argv)

    # ── Subcommand dispatch ─────────────────────────────────────────────────
    if args.command == "backtest":
        return _cmd_backtest(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "plan":
        return run_portfolio_plan(
            [s.strip() for s in args.symbols.split(",") if s.strip()],
            [t.strip() for t in args.timeframes.split(",") if t.strip()],
            args.bars, args.live,
        )
    if args.command == "emergency-flatten":
        return _cmd_emergency_flatten(args)

    # ── Default (v6.1 backward-compat) ───────────────────────────────────────
    if args.portfolio:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]
        return run_portfolio_plan(syms, tfs, args.bars, args.live)
    return run_pipeline(args.symbol, args.timeframe, args.bars,
                         not args.no_optuna, args.seed, args.live)


def _cmd_backtest(args) -> int:
    """`vpofa6 backtest` — runs an honest backtest with v7 features."""
    log.info("BACKTEST: %s/%s bars=%d live=%s", args.symbol, args.timeframe,
              args.bars, args.live)
    df = _fetch_data(args.symbol, args.timeframe, args.bars, args.live)
    X, atr, regime = build_feature_matrix(df)
    if X.empty:
        log.error("not enough bars for feature warmup")
        return 1
    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, args.timeframe, symbol=args.symbol)
    common = X.index.intersection(labels_df.index)
    valid_mask = labels_df.loc[common, "y_valid"].values
    common = common[valid_mask]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]

    # Train a model so we have scores to backtest
    model, role = train_and_promote(X_c, y_c, args.symbol, args.timeframe,
                                      use_optuna=not args.no_optuna)
    scores = pd.Series(model.predict_proba(X_c), index=X_c.index)

    # Historical funding (v7)
    funding_history = None
    if args.use_historical_funding:
        try:
            from .funding import fetch_funding_rate_history
            funding_history = fetch_funding_rate_history(args.symbol)
            log.info("loaded %d historical funding rates", len(funding_history))
        except Exception as exc:
            log.warning("historical funding fetch failed: %s", exc)

    if args.v7:
        from .backtest_v7 import run_backtest_v7
        result = run_backtest_v7(
            df, scores, atr.loc[common], regime.loc[common],
            args.timeframe, args.symbol,
            leverage=args.leverage,
            funding_history=funding_history,
        )
        log.info("v7 RESULT: %s", result.summary_v7(args.timeframe))
    else:
        result = run_backtest(
            df, scores, atr.loc[common], regime.loc[common],
            args.timeframe, args.symbol, min_ml_score=MODEL.min_ml_score,
        )
        log.info("v6.1 RESULT: %s", result.summary(args.timeframe))

    n_written = ledger.record_backtest_trades(result.trades, args.symbol,
                                                args.timeframe, source="backtest")
    log.info("%d fills written to ledger", n_written)
    return 0


def _cmd_train(args) -> int:
    """`vpofa6 train` — train + promote a champion model."""
    log.info("TRAIN: %s/%s bars=%d live=%s", args.symbol, args.timeframe,
              args.bars, args.live)
    df = _fetch_data(args.symbol, args.timeframe, args.bars, args.live)
    X, atr, regime = build_feature_matrix(df)
    if X.empty:
        log.error("not enough bars for feature warmup")
        return 1
    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, args.timeframe, symbol=args.symbol)
    common = X.index.intersection(labels_df.index)
    valid_mask = labels_df.loc[common, "y_valid"].values
    common = common[valid_mask]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]
    model, role = train_and_promote(X_c, y_c, args.symbol, args.timeframe,
                                      use_optuna=not args.no_optuna)
    log.info("TRAIN COMPLETE: role=%s IC=%.4f acc=%.4f features=%d",
              role, model.avg_ic, model.avg_accuracy, len(model.feature_names))
    return 0


def _cmd_emergency_flatten(args) -> int:
    """`vpofa6 emergency-flatten` — flatten all positions and exit."""
    import os
    import asyncio
    if args.live:
        os.environ["VPOFA6_MODE"] = "live"
    else:
        os.environ["VPOFA6_MODE"] = "testnet"
        args.testnet = True
    os.environ["VPOFA6_EXCHANGE"] = args.exchange

    from .settings import reset_settings
    reset_settings()

    log.critical("EMERGENCY FLATTEN — exchange=%s symbol=%s",
                  args.exchange, args.symbol or "ALL")
    # Build a minimal engine just for the flatten
    symbols = [args.symbol] if args.symbol else ["BTC/USDT"]
    from .live.execution_engine import ExecutionEngine
    engine = ExecutionEngine(symbols=symbols, timeframe="1h")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def _flatten() -> list[str]:
        await engine.start()
        closed = await engine.emergency_flatten_all()
        await engine.stop()
        return closed

    try:
        closed = loop.run_until_complete(_flatten())
        log.info("flattened: %s", closed)
        return 0
    finally:
        loop.close()


if __name__ == "__main__":
    sys.exit(main())
