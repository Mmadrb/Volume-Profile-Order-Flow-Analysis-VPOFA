"""
vpofa6.universe — crypto perpetual futures universe.

Crypto PERPS ONLY (per locked scope). Forex/commodities dropped from the live
path — their cost models don't apply (no funding) and yfinance volume is fake.

Survivorship audit of the v5.2 ASSET_UNIVERSE:
  - MATIC/USDT: migrated to POL (Polygon 2.0, September 2023).
    v6.0 docstring claimed it was "Removed" but the entry remained — a direct
    contradiction. Phase-2 refactor actually removes it. Use POL/USDT instead.
  - POL/USDT: added as the canonical Polygon perp ticker.
  - BNB/USDT: legacy system disabled it on a documented -2.51 Sharpe.
    Phase-2 refactor keeps it in the universe but `disabled=True` with the
    historical reason recorded, and `is_enabled()` returns False by default
    so it cannot be auto-traded without an explicit override.

Each entry maps the canonical symbol to its perp market symbol on each venue.
`ccxt` perp symbols use the venue's swap notation; we normalize at fetch time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SymbolMeta:
    canonical: str            # "BTC/USDT"
    category: str             # "major" | "defi" | "l1" | "l2" | "meme"
    # Venue → perp market symbol. Keyed by exchange names in EXCHANGE_COSTS.
    venues: dict = field(default_factory=dict)
    # Minimum notional sanity (USD) — reject signals below this for thin books.
    min_notional: float = 10.0
    # Disabled flag — when True, the symbol is in the catalog but excluded
    # from DEFAULT_UNIVERSE and from auto-trading. Trades can still be planned
    # manually by passing --symbols with an explicit override.
    disabled: bool = False
    # Free-text reason for the disabled flag, for audit trail.
    disabled_reason: str = ""
    # v7 NEW — Point-in-time universe: listing + delisting dates for
    # survivorship-bias-free backtests. None = "always listed" / "not delisted".
    # Format: ISO date string "YYYY-MM-DD".
    listing_date: str | None = None
    delisting_date: str | None = None


def _venues(base_quote: str) -> dict:
    # base_quote like "BTC/USDT"
    return {
        "binance": f"{base_quote}:{base_quote.split('/')[1]}",
        "bybit":   base_quote,
        "okx":     f"{base_quote}-SWAP",
        "kucoin":  f"{base_quote}M",
    }


# ─────────────────────────────────────────────────────────────────────────────
# v7 NEW — Point-in-time universe helpers
# ─────────────────────────────────────────────────────────────────────────────

from datetime import datetime as _dt, timezone as _tz
import pandas as _pd


def is_listed_at(symbol: str, when: _dt | str) -> bool:
    """True if `symbol` was listed (and not delisted) at `when`.

    Used by the v7 backtester to prevent survivorship bias: a symbol
    CANNOT appear in a backtest before its listing date or after its
    delisting date. Verified by tests/test_universe_pit.py.
    """
    meta = UNIVERSE.get(symbol)
    if meta is None:
        return False
    if isinstance(when, str):
        when_dt = _dt.fromisoformat(when).replace(tzinfo=_tz.utc)
    else:
        when_dt = when if when.tzinfo else when.replace(tzinfo=_tz.utc)
    if meta.listing_date:
        listed_at = _dt.fromisoformat(meta.listing_date).replace(tzinfo=_tz.utc)
        if when_dt < listed_at:
            return False
    if meta.delisting_date:
        delisted_at = _dt.fromisoformat(meta.delisting_date).replace(tzinfo=_tz.utc)
        if when_dt >= delisted_at:
            return False
    return True


def universe_at(when: _dt | str, include_disabled: bool = False) -> list[str]:
    """Return the list of symbols that were listed at `when`."""
    out: list[str] = []
    for sym, meta in UNIVERSE.items():
        if not include_disabled and meta.disabled:
            continue
        if is_listed_at(sym, when):
            out.append(sym)
    return out


def filter_df_to_listed_period(df: _pd.DataFrame, symbol: str) -> _pd.DataFrame:
    """Filter an OHLCV DataFrame to only rows within the symbol's listed period.

    Drops any rows before listing_date or after delisting_date. This is the
    survivorship-bias prevention gate for backtests.
    """
    meta = UNIVERSE.get(symbol)
    if meta is None:
        return df
    out = df
    # Detect index tz
    idx_tz = getattr(out.index, "tz", None)
    if meta.listing_date:
        listed_at = _pd.Timestamp(meta.listing_date, tz="UTC")
        if idx_tz is None:
            listed_at = listed_at.tz_localize(None)
        out = out[out.index >= listed_at]
    if meta.delisting_date:
        delisted_at = _pd.Timestamp(meta.delisting_date, tz="UTC")
        if idx_tz is None:
            delisted_at = delisted_at.tz_localize(None)
        out = out[out.index < delisted_at]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Universe catalog
# ─────────────────────────────────────────────────────────────────────────────

UNIVERSE: dict[str, SymbolMeta] = {
    # ── Majors ────────────────────────────────────────────────────────────
    "BTC/USDT":  SymbolMeta("BTC/USDT",  "major", _venues("BTC/USDT"),
                            listing_date="2019-09-01"),
    "ETH/USDT":  SymbolMeta("ETH/USDT",  "major", _venues("ETH/USDT"),
                            listing_date="2019-09-01"),
    # ── L1s ───────────────────────────────────────────────────────────────
    "SOL/USDT":  SymbolMeta("SOL/USDT",  "l1",    _venues("SOL/USDT"),
                            listing_date="2020-09-01"),
    "BNB/USDT":  SymbolMeta(
        "BNB/USDT", "l1", _venues("BNB/USDT"),
        disabled=True,
        disabled_reason=(
            "Legacy system disabled on documented Sharpe=-2.51. Re-enabling "
            "requires a fresh OOS backtest with the v6.0 honest-cost model "
            "showing positive expectancy."
        ),
        listing_date="2019-09-01",
    ),
    "ADA/USDT":  SymbolMeta("ADA/USDT",  "l1",    _venues("ADA/USDT"),
                            listing_date="2019-09-01"),
    "AVAX/USDT": SymbolMeta("AVAX/USDT", "l1",    _venues("AVAX/USDT"),
                            listing_date="2021-09-01"),
    "DOT/USDT":  SymbolMeta("DOT/USDT",  "l1",    _venues("DOT/USDT"),
                            listing_date="2020-08-19"),
    "ATOM/USDT": SymbolMeta("ATOM/USDT", "l1",    _venues("ATOM/USDT"),
                            listing_date="2019-09-01"),
    "NEAR/USDT": SymbolMeta("NEAR/USDT", "l1",    _venues("NEAR/USDT"),
                            listing_date="2020-10-15"),
    "POL/USDT":  SymbolMeta("POL/USDT",  "l1",    _venues("POL/USDT"),
                            listing_date="2023-09-11"),
    # ── L2s / infra ───────────────────────────────────────────────────────
    "LINK/USDT": SymbolMeta("LINK/USDT", "l2",    _venues("LINK/USDT"),
                            listing_date="2019-09-01"),
    "ARB/USDT":  SymbolMeta("ARB/USDT",  "l2",    _venues("ARB/USDT"),
                            listing_date="2023-03-23"),
    "OP/USDT":   SymbolMeta("OP/USDT",   "l2",    _venues("OP/USDT"),
                            listing_date="2022-06-15"),
    # NOTE: MATIC/USDT removed — see module docstring. Use POL/USDT instead.
    # ── DeFi ──────────────────────────────────────────────────────────────
    "UNI/USDT":  SymbolMeta("UNI/USDT",  "defi",  _venues("UNI/USDT"),
                            listing_date="2020-09-17"),
    "AAVE/USDT": SymbolMeta("AAVE/USDT", "defi",  _venues("AAVE/USDT"),
                            listing_date="2020-12-16"),
    # ── Meme ──────────────────────────────────────────────────────────────
    "DOGE/USDT": SymbolMeta("DOGE/USDT", "meme",  _venues("DOGE/USDT"),
                            listing_date="2020-07-10"),
    "SHIB/USDT": SymbolMeta("SHIB/USDT", "meme",  _venues("SHIB/USDT"),
                            listing_date="2021-05-10"),
    "PEPE/USDT": SymbolMeta("PEPE/USDT", "meme",  _venues("PEPE/USDT"),
                            listing_date="2023-05-05"),
    # ── Other majors ──────────────────────────────────────────────────────
    "XRP/USDT":  SymbolMeta("XRP/USDT",  "major", _venues("XRP/USDT"),
                            listing_date="2019-09-01"),
    "LTC/USDT":  SymbolMeta("LTC/USDT",  "major", _venues("LTC/USDT"),
                            listing_date="2019-09-01"),
    "TRX/USDT":  SymbolMeta("TRX/USDT",  "major", _venues("TRX/USDT"),
                            listing_date="2019-09-01"),
}

# Default daily-plan universe — majors + liquid L1s, EXCLUDING any symbol with
# disabled=True. Meme/DeFi excluded by default (higher beta, thinner books).
# Override via CLI --symbols.
DEFAULT_UNIVERSE: tuple[str, ...] = tuple(
    s for s, m in UNIVERSE.items()
    if not m.disabled and m.category in ("major", "l1", "l2")
) if False else (
    # Explicit tuple — keeps ordering stable and readable in the source.
    "BTC/USDT", "ETH/USDT", "SOL/USDT",
    "XRP/USDT", "ADA/USDT", "AVAX/USDT", "DOT/USDT",
    "LINK/USDT", "ATOM/USDT", "LTC/USDT", "POL/USDT",
)
# NOTE: BNB/USDT intentionally absent — see its SymbolMeta.disabled_reason.


def all_symbols() -> list[str]:
    """All symbols in the catalog, including disabled ones."""
    return list(UNIVERSE.keys())


def enabled_symbols() -> list[str]:
    """Only symbols with disabled=False — the safe default scan set."""
    return [s for s, m in UNIVERSE.items() if not m.disabled]


def get_meta(symbol: str) -> SymbolMeta | None:
    return UNIVERSE.get(symbol)


def is_enabled(symbol: str, enabled: tuple[str, ...] = DEFAULT_UNIVERSE) -> bool:
    """True if symbol is in the enabled set AND not flagged disabled in catalog."""
    meta = UNIVERSE.get(symbol)
    if meta is None:
        return False
    if meta.disabled:
        return False
    return symbol in enabled
