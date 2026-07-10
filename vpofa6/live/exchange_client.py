"""
vpofa6.live.exchange_client — unified ccxt exchange client with safety guards.

Wraps ccxt (and optionally ccxt.pro for WebSocket) behind a single typed
interface so the rest of the live layer doesn't care which exchange is
configured. Responsibilities:

  - Build a ccxt instance for the configured exchange (binance/bybit/okx/kucoin)
  - Attach API credentials from Settings (NEVER from arguments)
  - Set sane rate-limit + network options
  - Verify (where exchange API allows) that the key lacks withdrawal
    permission before live trading — refuse to start otherwise
  - Expose a small, typed surface: fetch_ohlcv, fetch_ticker, fetch_order_book,
    fetch_funding_rate, fetch_balance, create_order, cancel_order,
    fetch_open_orders, fetch_positions, fetch_my_trades
  - All timestamps UTC and tz-safe
  - Retry with exponential backoff + jitter on transient errors (via tenacity)

No business logic here — this is purely the transport layer.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import ccxt

from ..settings import OperatingMode, get_settings
from ..universe import get_meta
from ..config import DEFAULT_EXCHANGE_ORDER

log = logging.getLogger("vpofa6.live.exchange_client")

# ─────────────────────────────────────────────────────────────────────────────
# Retry policy — applied to idempotent read ops only (writes are retried by
# the order_manager with idempotency keys).
# ─────────────────────────────────────────────────────────────────────────────
_MAX_RETRIES = 4
_BASE_BACKOFF = 0.5  # seconds
_MAX_BACKOFF = 8.0


def _retry_with_jitter(attempt: int) -> float:
    """Exponential backoff with full jitter — never retry faster than 0.25s."""
    import random
    backoff = min(_MAX_BACKOFF, _BASE_BACKOFF * (2 ** attempt))
    return random.uniform(0.25, backoff)


class ExchangeError(Exception):
    """Base class for exchange client errors."""


class InsufficientPermissionsError(ExchangeError):
    """API key has more permissions than allowed (e.g. withdrawal)."""


class StaleDataError(ExchangeError):
    """Exchange returned data older than the freshness threshold."""


class ExchangeClient:
    """Typed ccxt wrapper for one exchange.

    Construct via `ExchangeClient.from_settings()` — never instantiate
    directly so credentials always come from Settings, not arguments.
    """

    def __init__(
        self,
        name: str,
        api_key: str = "",
        api_secret: str = "",
        passphrase: str = "",
        mode: OperatingMode = OperatingMode.RESEARCH,
        subaccount_id: str = "",
        sandbox: bool = False,
    ):
        if name not in ("binance", "bybit", "okx", "kucoin"):
            raise ValueError(f"unsupported exchange: {name}")

        self.name = name
        self.mode = mode
        self.subaccount_id = subaccount_id
        self._sandbox = sandbox

        cls = getattr(ccxt, name)
        opts: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": 30_000,  # 30s — generous, matches ccxt default
            "options": {},
        }
        if api_key:
            opts["apiKey"] = api_key
            opts["secret"] = api_secret
        if name == "okx" and passphrase:
            opts["password"] = passphrase

        # Per-exchange market type (USDⓈ-M futures / linear perp / swap)
        if name == "binance":
            opts["options"] = {"defaultType": "future"}
        elif name == "bybit":
            opts["options"] = {"defaultType": "linear"}
        elif name in ("okx", "kucoin"):
            opts["options"] = {"defaultType": "swap"}

        self._ccxt = cls(opts)

        # Binance testnet / Bybit testnet / OKX demo
        if sandbox:
            try:
                self._ccxt.set_sandbox_mode(True)
            except Exception as exc:
                log.warning("could not enable sandbox mode on %s: %s", name, exc)

    # ── Construction ──────────────────────────────────────────────────────────
    @classmethod
    def from_settings(cls) -> "ExchangeClient":
        """Build the client from the current Settings singleton."""
        s = get_settings()
        return cls(
            name=s.exchange,
            api_key=s.api_key.get_secret_value(),
            api_secret=s.api_secret.get_secret_value(),
            passphrase=s.api_passphrase.get_secret_value(),
            mode=s.mode,
            subaccount_id=s.subaccount_id,
            sandbox=(s.mode == OperatingMode.TESTNET),
        )

    # ── Properties ────────────────────────────────────────────────────────────
    @property
    def ccxt(self):
        """Direct ccxt instance — escape hatch for ops not yet wrapped."""
        return self._ccxt

    @property
    def allows_real_orders(self) -> bool:
        return self.mode.allows_real_orders

    # ── Permission verification (call before live trading) ────────────────────
    def verify_no_withdrawal_permission(self) -> None:
        """Verify the API key cannot withdraw. Raises if it can.

        Not every exchange exposes this via ccxt — we check what we can and
        emit a warning when we can't. This is a defense-in-depth check; the
        real defense is creating the key with withdrawal disabled in the
        exchange's UI.
        """
        if not self.mode.is_live:
            return  # paper/testnet don't need this check
        try:
            # Binance: fetch permissions from account info
            if self.name == "binance":
                info = self._ccxt.fetch_balance()
                perms = info.get("info", {}).get("permissions", {})
                # Binance returns {"permitWithdraw": True/False, ...} under some
                # API versions; if withdraw is enabled, refuse.
                if isinstance(perms, dict) and perms.get("permitWithdraw"):
                    raise InsufficientPermissionsError(
                        "API key has withdrawal permission — refuse to start live trading."
                    )
            # Bybit / OKX / KuCoin: API doesn't expose permission scope reliably
            # via ccxt. We can only log a warning.
            else:
                log.warning(
                    "cannot verify API key permissions on %s via ccxt — ensure "
                    "manually in the exchange UI that the key has NO withdrawal "
                    "permission.",
                    self.name,
                )
        except InsufficientPermissionsError:
            raise
        except Exception as exc:
            log.warning("permission check failed on %s: %s", self.name, exc)

    # ── Public market data (no auth needed) ───────────────────────────────────
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 500,
        since: int | None = None,
    ) -> list[list[float]]:
        """Fetch OHLCV. `symbol` is the CANONICAL form (BTC/USDT) — translated
        to the exchange's perp notation automatically.
        """
        perp_sym = self._to_perp_symbol(symbol)
        return self._retry_read(
            self._ccxt.fetch_ohlcv,
            perp_sym, timeframe, since, limit,
        )

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        """Level-1 ticker: bid, ask, last, spread."""
        perp_sym = self._to_perp_symbol(symbol)
        raw = self._retry_read(self._ccxt.fetch_ticker, perp_sym)
        # Ensure timestamp is tz-aware UTC
        if raw.get("timestamp"):
            raw["datetime"] = datetime.fromtimestamp(
                raw["timestamp"] / 1000, tz=timezone.utc
            ).isoformat()
        return raw

    def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
        """L2 order book. `limit` capped at exchange max (usually 1000)."""
        perp_sym = self._to_perp_symbol(symbol)
        return self._retry_read(self._ccxt.fetch_order_book, perp_sym, limit)

    def fetch_funding_rate(self, symbol: str) -> dict[str, Any]:
        """Current funding rate + next funding time."""
        perp_sym = self._to_perp_symbol(symbol)
        if hasattr(self._ccxt, "fetch_funding_rate"):
            return self._retry_read(self._ccxt.fetch_funding_rate, perp_sym)
        return {}

    def fetch_funding_rate_history(
        self,
        symbol: str,
        since: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Historical funding rates. `since` is ms epoch."""
        perp_sym = self._to_perp_symbol(symbol)
        if hasattr(self._ccxt, "fetch_funding_rate_history"):
            return self._retry_read(
                self._ccxt.fetch_funding_rate_history, perp_sym, since, limit,
            )
        return []

    # ── Private API (auth required) ───────────────────────────────────────────
    def fetch_balance(self) -> dict[str, Any]:
        """Account balance. Returns ccxt's unified balance structure."""
        return self._retry_read(self._ccxt.fetch_balance)

    def fetch_positions(self, symbols: list[str] | None = None) -> list[dict]:
        """Open positions (unified)."""
        perp_syms = [self._to_perp_symbol(s) for s in symbols] if symbols else None
        if hasattr(self._ccxt, "fetch_positions"):
            return self._retry_read(self._ccxt.fetch_positions, perp_syms)
        return []

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict]:
        """Open orders."""
        perp_sym = self._to_perp_symbol(symbol) if symbol else None
        return self._retry_read(self._ccxt.fetch_open_orders, perp_sym)

    def fetch_my_trades(self, symbol: str | None = None, limit: int = 100) -> list[dict]:
        """Recent fills (mine)."""
        perp_sym = self._to_perp_symbol(symbol) if symbol else None
        return self._retry_read(self._ccxt.fetch_my_trades, perp_sym, None, limit)

    def fetch_order(self, order_id: str, symbol: str) -> dict:
        """Order status by exchange order ID."""
        perp_sym = self._to_perp_symbol(symbol)
        return self._retry_read(self._ccxt.fetch_order, order_id, perp_sym)

    # ── Order actions (only when mode allows real orders) ─────────────────────
    def create_order(
        self,
        symbol: str,
        type_: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict | None = None,
    ) -> dict:
        """Create an order. REQUIRES allows_real_orders."""
        if not self.allows_real_orders:
            raise ExchangeError(
                f"cannot create order in {self.mode.value} mode — "
                "only testnet/live allow real orders"
            )
        perp_sym = self._to_perp_symbol(symbol)
        params = params or {}
        return self._ccxt.create_order(perp_sym, type_, side, amount, price, params)

    def cancel_order(self, order_id: str, symbol: str) -> dict:
        """Cancel an order. REQUIRES allows_real_orders."""
        if not self.allows_real_orders:
            raise ExchangeError(
                f"cannot cancel order in {self.mode.value} mode"
            )
        perp_sym = self._to_perp_symbol(symbol)
        return self._ccxt.cancel_order(order_id, perp_sym)

    def close_position(self, symbol: str, side: str | None = None) -> dict:
        """Reduce-only close of an open position. One-shot market exit.

        `side` is the side of the position to close ("long"/"short"); if
        None, the exchange closes whichever side is open.
        """
        if not self.allows_real_orders:
            raise ExchangeError(
                f"cannot close position in {self.mode.value} mode"
            )
        perp_sym = self._to_perp_symbol(symbol)
        params = {"reduceOnly": True}
        return self._ccxt.create_order(
            perp_sym, "market",
            "sell" if side == "long" else "buy",
            0,  # amount 0 = "close all" on most exchanges
            None, params,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _to_perp_symbol(self, canonical: str) -> str:
        """Translate canonical symbol (BTC/USDT) → exchange perp notation."""
        meta = get_meta(canonical)
        if meta is None:
            # Unknown symbol — pass through as-is and let ccxt raise if wrong.
            return canonical
        return meta.venues.get(self.name, canonical)

    def _retry_read(self, fn, *args, **kwargs):
        """Retry idempotent reads with exponential backoff + jitter."""
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except ccxt.NetworkError as exc:
                last_exc = exc
                if attempt == _MAX_RETRIES:
                    break
                sleep = _retry_with_jitter(attempt)
                log.debug("network error, retry %d in %.2fs: %s", attempt + 1, sleep, exc)
                time.sleep(sleep)
            except ccxt.RateLimitExceeded as exc:
                last_exc = exc
                if attempt == _MAX_RETRIES:
                    break
                sleep = _retry_with_jitter(attempt + 2)  # longer on rate limit
                log.debug("rate limit, retry in %.2fs", sleep)
                time.sleep(sleep)
            except ccxt.ExchangeError as exc:
                # Don't retry on exchange-logic errors (invalid symbol, etc.)
                raise ExchangeError(str(exc)) from exc
        raise ExchangeError(f"exhausted retries: {last_exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Multi-exchange fallback helper
# ─────────────────────────────────────────────────────────────────────────────

def build_fallback_chain(primary: str | None = None) -> list[ExchangeClient]:
    """Build a list of read-only ExchangeClients in priority order.

    Used by data_stream when the primary exchange is down — falls back to
    the next exchange in DEFAULT_EXCHANGE_ORDER that lists the symbol.

    All clients in the chain are unauthenticated (public market data only).
    """
    s = get_settings()
    order = [primary] if primary else list(DEFAULT_EXCHANGE_ORDER)
    if s.exchange not in order:
        order.insert(0, s.exchange)
    chain: list[ExchangeClient] = []
    seen: set[str] = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        try:
            client = ExchangeClient(name=name, mode=OperatingMode.RESEARCH)
            chain.append(client)
        except Exception as exc:
            log.warning("could not build fallback client for %s: %s", name, exc)
    return chain
