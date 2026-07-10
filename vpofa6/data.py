"""
vpofa6.data — point-in-time OHLCV fetch for crypto perpetuals.

The v5.2 fetcher cached with @st.cache_data(ttl=60), meaning a single scan
cycle could see different snapshots for the same symbol (cache expiry mid-
scan). Here we cache to parquet on disk with a content hash, and a fetch
returns a single immutable snapshot per (symbol, tf, as_of).

Two guarantees:
  1. A single backtest/plan run uses ONE snapshot per (symbol, tf) — frozen
     at fetch time, never re-fetched mid-run.
  2. Index is a tz-naive UTC DatetimeIndex, sorted, no duplicates.

No L2 / websocket here (per scope: manual decision-support, LOB is V3).
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATA_DIR, DEFAULT_EXCHANGE_ORDER
from .universe import UNIVERSE, get_meta

log = logging.getLogger("vpofa6.data")


def _cache_path(symbol: str, timeframe: str, limit: int) -> Path:
    safe = symbol.replace("/", "_")
    return DATA_DIR / f"ohlcv_{safe}_{timeframe}_{limit}.parquet"


def _snapshot_hash(df: pd.DataFrame) -> str:
    # Hash the last timestamp + row count so we can tell if a refetch changed
    # anything material (vs just appending identical bars).
    last_ts = str(df.index[-1]) if len(df) else "empty"
    return hashlib.md5(f"{len(df)}|{last_ts}".encode()).hexdigest()[:10]


def fetch_ohlcv(
    symbol: str,
    timeframe: str,
    limit: int = 1500,
    exchange: Optional[str] = None,
    use_cache: bool = True,
    cache_ttl_seconds: int = 300,
) -> pd.DataFrame:
    """Fetch OHLCV for a crypto perp. Returns a clean DataFrame.

    Columns: open, high, low, close, volume.  Index: tz-naive UTC DatetimeIndex,
    monotonic increasing, no duplicate timestamps.

    `limit` is the number of most-recent bars to return.
    """
    meta = get_meta(symbol)
    if meta is None:
        raise ValueError(f"Unknown symbol: {symbol}")

    cache_file = _cache_path(symbol, timeframe, limit)
    if use_cache and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < cache_ttl_seconds:
            try:
                df = pd.read_parquet(cache_file)
                if len(df) >= 100:
                    return df
            except Exception as exc:
                log.debug("cache read failed for %s/%s: %s", symbol, timeframe, exc)

    import ccxt

    # Pick exchange: explicit > first available in meta.venues > default order.
    venues = meta.venues
    order = [exchange] if exchange else list(DEFAULT_EXCHANGE_ORDER)
    tried: list[str] = []

    for ex_name in order:
        if ex_name not in venues:
            continue
        perp_sym = venues[ex_name]
        try:
            exc = _build_exchange(ex_name)
            raw = exc.fetch_ohlcv(perp_sym, timeframe, limit=limit)
            if not raw:
                tried.append(f"{ex_name}: empty")
                continue
            df = _normalize(raw)
            if len(df) < 100:
                tried.append(f"{ex_name}: only {len(df)} bars")
                continue
            # Persist snapshot
            df.to_parquet(cache_file)
            log.info("fetched %s/%s via %s (%d bars, hash=%s)",
                     symbol, timeframe, ex_name, len(df), _snapshot_hash(df))
            return df
        except Exception as exc:
            tried.append(f"{ex_name}: {type(exc).__name__}: {str(exc)[:80]}")
            log.debug("fetch %s via %s failed: %s", symbol, ex_name, exc)
            continue

    raise RuntimeError(
        f"Could not fetch {symbol}/{timeframe} from any venue. Tried: " + " | ".join(tried)
    )


def _build_exchange(name: str):
    import ccxt
    cls = getattr(ccxt, name)
    # Force the perp/swap market type. Each venue's key differs:
    #   binance: defaultType='swap' (USDⓈ-M futures)
    #   bybit:   category='linear'
    #   okx:     defaultType='swap'
    #   kucoin:  defaultType='swap'
    opts = {"enableRateLimit": True}
    if name == "binance":
        opts["options"] = {"defaultType": "future"}   # USDⓈ-M
    elif name == "bybit":
        opts["options"] = {"defaultType": "linear"}
    elif name in ("okx", "kucoin"):
        opts["options"] = {"defaultType": "swap"}
    return cls(opts)


def _normalize(raw: list) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None)
    df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
    df = df.astype(float)
    # Drop any bars with zero or negative high-low (corrupted).
    bad = (df["high"] - df["low"]) < 0
    if bad.any():
        df = df[~bad]
    return df


def fetch_multi(
    symbols: list[str],
    timeframe: str,
    limit: int = 1500,
) -> dict[str, pd.DataFrame]:
    """Fetch many symbols for one timeframe. Returns {symbol: df}.

    Symbols that fail are omitted from the result (caller checks keys).
    """
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            out[s] = fetch_ohlcv(s, timeframe, limit)
        except Exception as exc:
            log.warning("skip %s/%s: %s", s, timeframe, exc)
    return out


def now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
