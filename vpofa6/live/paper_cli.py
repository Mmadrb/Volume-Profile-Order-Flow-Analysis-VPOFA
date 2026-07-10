"""
vpofa6.live.paper_cli — CLI entrypoint for `vpofa6-paper`.

Starts the ExecutionEngine in paper mode. No API keys required.

Usage:
    vpofa6-paper --exchange binance --symbols BTC/USDT,ETH/USDT --timeframe 1h
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from typing import Any

from ..observability.logging import configure_logging, get_logger
from ..observability.audit import audit
from ..settings import get_settings, OperatingMode, reset_settings
from .execution_engine import ExecutionEngine


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="vpofa6 paper trading engine")
    p.add_argument("--exchange", default="binance",
                   choices=["binance", "bybit", "okx", "kucoin"])
    p.add_argument("--symbols", default="BTC/USDT,ETH/USDT",
                   help="comma-separated list")
    p.add_argument("--timeframe", default="1h",
                   choices=["5m", "15m", "1h", "4h", "1d"])
    p.add_argument("--starting-equity", type=float, default=10_000.0,
                   help="simulated starting equity in USDT")
    p.add_argument("--bars", type=int, default=500,
                   help="historical bars to warm up features")
    args = p.parse_args(argv)

    # Force paper mode
    import os
    os.environ["VPOFA6_MODE"] = "paper"
    os.environ["VPOFA6_EXCHANGE"] = args.exchange
    reset_settings()

    configure_logging()
    log = get_logger("vpofa6.paper_cli")
    s = get_settings()
    if s.mode != OperatingMode.PAPER:
        log.error("paper CLI requires mode=paper, got %s", s.mode.value)
        return 1

    symbols = [x.strip() for x in args.symbols.split(",") if x.strip()]
    log.info("starting paper trading: %s on %s/%s", symbols, args.exchange, args.timeframe)
    audit("config_loaded", mode="paper", exchange=args.exchange,
          symbols=symbols, timeframe=args.timeframe)

    engine = ExecutionEngine(symbols=symbols, timeframe=args.timeframe)

    # Graceful shutdown on SIGINT/SIGTERM
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run() -> int:
        await engine.start()
        stop_event = asyncio.Event()

        def _stop(*_: Any) -> None:
            log.info("shutdown signal received")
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
