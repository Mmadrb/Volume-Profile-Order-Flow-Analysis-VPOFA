"""
vpofa6.live.live_cli — CLI entrypoint for `vpofa6-live`.

Supports modes:
  --testnet : exchange testnet (real API keys, no real money)
  --live     : REAL MONEY trading. Requires VPOFA6_CONFIRM_LIVE_TRADING=yes.

Usage:
    vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --testnet
    vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --live

Safety:
  - Default is --testnet (safer).
  - --live requires explicit env var confirmation.
  - On startup, verifies API key has no withdrawal permission (where supported).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from typing import Any

from ..observability.logging import configure_logging, get_logger
from ..observability.audit import audit
from ..settings import get_settings, OperatingMode, reset_settings
from .execution_engine import ExecutionEngine


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="vpofa6 live trading engine")
    p.add_argument("--exchange", default="binance",
                   choices=["binance", "bybit", "okx", "kucoin"])
    p.add_argument("--symbols", default="BTC/USDT",
                   help="comma-separated list")
    p.add_argument("--timeframe", default="1h",
                   choices=["5m", "15m", "1h", "4h", "1d"])
    p.add_argument("--testnet", action="store_true",
                   help="use exchange testnet (real API keys, no real money)")
    p.add_argument("--live", action="store_true",
                   help="REAL MONEY trading — requires VPOFA6_CONFIRM_LIVE_TRADING=yes")
    p.add_argument("--emergency-flatten", action="store_true",
                   help="flatten all open positions and exit")
    args = p.parse_args(argv)

    if args.testnet and args.live:
        print("ERROR: cannot specify both --testnet and --live", file=sys.stderr)
        return 1

    # Set mode
    if args.live:
        os.environ["VPOFA6_MODE"] = "live"
        # confirm_live_trading must already be set in env / .env
    elif args.testnet:
        os.environ["VPOFA6_MODE"] = "testnet"
    else:
        # Default to testnet for safety
        os.environ["VPOFA6_MODE"] = "testnet"
    os.environ["VPOFA6_EXCHANGE"] = args.exchange
    reset_settings()

    configure_logging()
    log = get_logger("vpofa6.live_cli")
    s = get_settings()

    # Emergency flatten shortcut
    if args.emergency_flatten:
        log.critical("EMERGENCY FLATTEN requested via CLI")
        # Build engine briefly just to flatten
        engine = ExecutionEngine(
            symbols=[x.strip() for x in args.symbols.split(",") if x.strip()],
            timeframe=args.timeframe,
        )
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

    # Safety gate for live mode
    if s.mode == OperatingMode.LIVE:
        if not s.confirm_live_trading:
            print(
                "LIVE MODE BLOCKED.\n"
                "Set VPOFA6_CONFIRM_LIVE_TRADING=yes in your environment or .env file\n"
                "to confirm you understand REAL MONEY will be traded.\n",
                file=sys.stderr,
            )
            return 1
        if not s.api_key.get_secret_value() or not s.api_secret.get_secret_value():
            print("LIVE MODE BLOCKED — API key/secret not set.", file=sys.stderr)
            return 1
        log.critical("=" * 72)
        log.critical("  LIVE TRADING MODE — REAL MONEY AT RISK")
        log.critical("  Exchange: %s, Symbols: %s", args.exchange, args.symbols)
        log.critical("  Press Ctrl+C to stop gracefully (positions remain open)")
        log.critical("=" * 72)

    symbols = [x.strip() for x in args.symbols.split(",") if x.strip()]
    audit("config_loaded", mode=s.mode.value, exchange=args.exchange,
          symbols=symbols, timeframe=args.timeframe)

    engine = ExecutionEngine(symbols=symbols, timeframe=args.timeframe)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run() -> int:
        await engine.start()
        stop_event = asyncio.Event()

        def _stop(*_: Any) -> None:
            log.info("shutdown signal received — stopping gracefully")
            stop_event.set()

        loop.add_signal_handler(signal.SIGINT, _stop)
        loop.add_signal_handler(signal.SIGTERM, _stop)

        await stop_event.wait()
        await engine.stop()
        return 0

    try:
        return loop.run_until_complete(run())
    except KeyboardInterrupt:
        loop.run_until_complete(engine.stop())
        return 0
    finally:
        loop.close()


if __name__ == "__main__":
    sys.exit(main())
