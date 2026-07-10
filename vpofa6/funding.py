"""
vpofa6.funding — live funding rate fetch for crypto perpetual futures.

Phase-2 new module.

v6.0's funding model was correct in principle (paid every 8h, sign by side)
but used a fixed default rate of 0.0001 (1bp per 8h, ~11% APR) for every
backtest. Real funding rates swing wildly — at peak BTC bull runs the perp
premium has hit 0.10% per 8h (>100% APR), and in bear markets it has gone
sharply negative. A 1bp fixed estimate is wrong by an order of magnitude in
either direction.

This module fetches the CURRENT live funding rate from each exchange via
ccxt, with disk caching (5 min TTL — funding updates every 8h, so this is
plenty fresh). It falls back to the config default when the live fetch fails
or when no exchange access is available (sandbox, offline, etc.).

Use this from the live plan CLI to size funding-aware stop distances and to
report the actual carry cost of holding a position overnight. Backtest mode
can still use the config default (the live rate from one timestamp is not
representative of a multi-month backtest anyway — backtest should integrate
the historical funding series, which is a separate Phase-3 item).
"""

from __future__ import annotations

import logging
import time
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import ROOT_DIR, EXCHANGE_COSTS, DEFAULT_EXCHANGE_ORDER
from .universe import get_meta

log = logging.getLogger("vpofa6.funding")

# Cache file: a JSON dict keyed by "symbol|exchange" → {rate, fetched_at}.
_FUNDING_CACHE_FILE = ROOT_DIR / "vpofa6_data" / "funding_cache.json"
_FUNDING_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
_FUNDING_TTL_SECONDS = 300   # 5 min — funding updates 8h, 5 min is plenty fresh


def _load_cache() -> dict:
    try:
        if _FUNDING_CACHE_FILE.exists():
            return json.loads(_FUNDING_CACHE_FILE.read_text())
    except Exception as exc:
        log.debug("funding cache read failed: %s", exc)
    return {}


def _save_cache(cache: dict) -> None:
    try:
        _FUNDING_CACHE_FILE.write_text(json.dumps(cache, indent=2))
    except Exception as exc:
        log.warning("funding cache write failed: %s", exc)


def fetch_funding_rate(
    symbol: str,
    exchange: Optional[str] = None,
    use_cache: bool = True,
) -> float:
    """Live current funding rate for `symbol` on `exchange` (per funding period).

    Returns the rate as a fraction (0.0001 = 1bp per 8h). Falls back to the
    exchange's default_funding_8h from EXCHANGE_COSTS if the live fetch fails.
    """
    meta = get_meta(symbol)
    if meta is None:
        raise ValueError(f"Unknown symbol: {symbol}")

    venues = meta.venues
    order = [exchange] if exchange else list(DEFAULT_EXCHANGE_ORDER)
    ex_name = next((e for e in order if e in venues), None)
    if ex_name is None:
        log.warning("no exchange in %s supports %s — using config default funding",
                    order, symbol)
        return EXCHANGE_COSTS["binance"].default_funding_8h

    cache_key = f"{symbol}|{ex_name}"
    cache = _load_cache() if use_cache else {}
    if use_cache and cache_key in cache:
        entry = cache[cache_key]
        age = time.time() - entry.get("fetched_at", 0)
        if age < _FUNDING_TTL_SECONDS:
            return float(entry["rate"])

    # Live fetch — wrapped so any exchange-API quirk falls back gracefully.
    # We cache the FALLBACK too so we don't retry every call when offline.
    fallback_rate = EXCHANGE_COSTS[ex_name].default_funding_8h
    try:
        import ccxt
        exc = _build_exchange(ex_name)
        perp_sym = venues[ex_name]
        # Each exchange's ccxt API for funding differs slightly. Try the
        # unified fetchFundingRate first; fall back to the raw method if absent.
        if hasattr(exc, "fetch_funding_rate"):
            fr = exc.fetch_funding_rate(perp_sym)
            rate = float(fr.get("fundingRate", 0.0))
        elif hasattr(exc, "fetch_funding_rate_history"):
            hist = exc.fetch_funding_rate_history(perp_sym, limit=1)
            rate = float(hist[-1].get("fundingRate", 0.0)) if hist else fallback_rate
        else:
            rate = fallback_rate

        if not (abs(rate) < 0.01):  # sanity: funding rarely exceeds 1% per period
            log.warning("funding rate %s for %s looks insane (|r|>1%%) — using default",
                        rate, symbol)
            rate = fallback_rate

        if use_cache:
            cache[cache_key] = {
                "rate": rate,
                "fetched_at": time.time(),
                "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
                "exchange": ex_name,
                "live": rate != fallback_rate,
            }
            _save_cache(cache)
        log.info("live funding %s on %s = %.6f", symbol, ex_name, rate)
        return rate
    except Exception as exc:
        log.warning("live funding fetch failed for %s on %s (%s) — using default",
                    symbol, ex_name, str(exc)[:80])
        # Cache the fallback so we don't hammer a broken exchange on every call.
        if use_cache:
            cache[cache_key] = {
                "rate": fallback_rate,
                "fetched_at": time.time(),
                "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
                "exchange": ex_name,
                "live": False,
                "fallback_reason": str(exc)[:80],
            }
            _save_cache(cache)
        return fallback_rate


def _build_exchange(name: str):
    """Same as data._build_exchange — duplicated here to keep funding.py
    standalone-importable (the cli imports data anyway, but tests don't)."""
    import ccxt
    cls = getattr(ccxt, name)
    opts = {"enableRateLimit": True}
    if name == "binance":
        opts["options"] = {"defaultType": "future"}
    elif name == "bybit":
        opts["options"] = {"defaultType": "linear"}
    elif name in ("okx", "kucoin"):
        opts["options"] = {"defaultType": "swap"}
    return cls(opts)


def fetch_many(symbols: list[str], exchange: Optional[str] = None) -> dict[str, float]:
    """Fetch funding rates for many symbols. Failures fall back to default
    per-exchange, so the returned dict always contains every input symbol."""
    out: dict[str, float] = {}
    for s in symbols:
        try:
            out[s] = fetch_funding_rate(s, exchange=exchange)
        except Exception as exc:
            log.warning("funding fetch failed for %s: %s", s, str(exc)[:80])
            out[s] = EXCHANGE_COSTS["binance"].default_funding_8h
    return out


# ─────────────────────────────────────────────────────────────────────────────
# v7 NEW — Historical funding rate fetch + Parquet cache
# ─────────────────────────────────────────────────────────────────────────────

def fetch_funding_rate_history(
    symbol: str,
    exchange: Optional[str] = None,
    days: int = 90,
    use_cache: bool = True,
    cache_ttl_seconds: int = 3600,
) -> pd.DataFrame:
    """Fetch historical funding rates for `symbol`. Returns a clean DataFrame.

    Columns: timestamp (tz-aware UTC), funding_rate (fraction per 8h).
    Cached to Parquet in DATA_DIR/funding_history_<symbol>_<exchange>.parquet.

    Used by the v7 backtester (backtest_v7.run_backtest_v7) to integrate
    actual historical funding costs over each trade's hold period, instead
    of v6.1's flat-rate approximation.
    """
    import time as _time
    from pathlib import Path
    from .config import DATA_DIR
    from .universe import get_meta as _get_meta

    meta = _get_meta(symbol)
    if meta is None:
        raise ValueError(f"Unknown symbol: {symbol}")

    venues = meta.venues
    order = [exchange] if exchange else list(DEFAULT_EXCHANGE_ORDER)
    ex_name = next((e for e in order if e in venues), None)
    if ex_name is None:
        raise RuntimeError(f"no exchange in {order} supports {symbol}")

    safe = symbol.replace("/", "_")
    cache_file = Path(DATA_DIR) / f"funding_history_{safe}_{ex_name}.parquet"
    if use_cache and cache_file.exists():
        age = _time.time() - cache_file.stat().st_mtime
        if age < cache_ttl_seconds:
            try:
                df = pd.read_parquet(cache_file)
                if len(df) > 0:
                    return df
            except Exception as exc:
                log.debug("funding history cache read failed: %s", exc)

    try:
        exc = _build_exchange(ex_name)
        perp_sym = venues[ex_name]
        # Fetch last N days of funding history
        since_ms = int((_time.time() - days * 86400) * 1000)
        if hasattr(exc, "fetch_funding_rate_history"):
            raw = exc.fetch_funding_rate_history(perp_sym, since=since_ms, limit=500)
        else:
            raw = []
        if not raw:
            # Return empty frame with correct schema
            return pd.DataFrame(columns=["timestamp", "funding_rate"]).set_index("timestamp")

        df = pd.DataFrame([
            {"timestamp": pd.to_datetime(r.get("timestamp"), unit="ms", utc=True),
             "funding_rate": float(r.get("fundingRate", 0.0))}
            for r in raw
        ])
        df = df.drop_duplicates(subset="timestamp").set_index("timestamp").sort_index()

        # Sanity: reject insane rates
        df = df[df["funding_rate"].abs() < 0.01]

        # Cache
        try:
            df.to_parquet(cache_file)
        except Exception as exc:
            log.warning("funding history cache write failed: %s", exc)

        log.info("fetched %d historical funding rates for %s on %s",
                 len(df), symbol, ex_name)
        return df
    except Exception as exc:
        log.warning("funding history fetch failed for %s on %s: %s",
                    symbol, ex_name, str(exc)[:100])
        return pd.DataFrame(columns=["timestamp", "funding_rate"]).set_index("timestamp")


def funding_rate_at(df_history: pd.DataFrame, when: datetime) -> float:
    """Look up the funding rate effective at a point in time.

    Returns the most recent rate at or before `when`. Falls back to the
    exchange default if the history is empty.
    """
    from .config import EXCHANGE_COSTS
    if df_history.empty:
        return EXCHANGE_COSTS["binance"].default_funding_8h
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    mask = df_history.index <= pd.Timestamp(when)
    if not mask.any():
        return float(df_history.iloc[0]["funding_rate"])
    return float(df_history.loc[mask].iloc[-1]["funding_rate"])
