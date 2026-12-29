"""Exchange access gateway (read-only, paper, testnet).

Stages:
  READ_ONLY - public market data and, with read-only API keys, account data.
  PAPER     - simulated orders live in execution_service.py (not here).
  TESTNET   - official exchange testnet orders live in execution_service.py.
  LIVE      - disabled by default and blocked here. Live trading needs
              explicit human approval and is not implemented in this build.

Secrets:
  API keys come only from environment variables VPOFA_API_KEY and
  VPOFA_API_SECRET. Withdrawal permission is never requested or used.
  No password or key is stored in source code or config files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from data_layer import DataQualityReport, prepare_ohlcv, timeframe_minutes, validate_ohlcv
from engine_contracts import ccxt_symbol

STAGE_READ_ONLY = "read_only"
STAGE_PAPER = "paper"
STAGE_TESTNET = "testnet"
STAGE_LIVE = "live"
STAGES = (STAGE_READ_ONLY, STAGE_PAPER, STAGE_TESTNET, STAGE_LIVE)

LIVE_TRADING_ENABLED = False  # hard block in this build


class LiveTradingDisabled(PermissionError):
    """Raised when live-money trading is requested."""


@dataclass
class ExchangeGateway:
    exchange_name: str = "binance"
    stage: str = STAGE_READ_ONLY
    api_key: str = ""
    api_secret: str = ""
    sandbox: bool = False
    market_type: str = ""

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"Unknown stage: {self.stage!r}")
        if not self.market_type:
            self.market_type = (os.environ.get("VPOFA_MARKET_TYPE") or "swap").strip().lower()
        # Keys come from the environment unless passed by the caller.
        if not self.api_key:
            self.api_key = os.environ.get("VPOFA_API_KEY", "")
        if not self.api_secret:
            self.api_secret = os.environ.get("VPOFA_API_SECRET", "")
        if self.stage in (STAGE_TESTNET, STAGE_LIVE):
            self.sandbox = True
        if self.stage == STAGE_LIVE:
            raise LiveTradingDisabled(
                "Live trading is disabled in this build. Use paper or testnet."
            )

    @property
    def has_keys(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def build_exchange(self) -> Any:
        """Create a ccxt exchange client. Public data works without keys."""
        import ccxt

        cls = getattr(ccxt, self.exchange_name)
        params: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": self.market_type},
        }
        if self.has_keys:
            params["apiKey"] = self.api_key
            params["secret"] = self.api_secret
        exc = cls(params)
        if self.sandbox:
            exc.set_sandbox_mode(True)
        return exc

    # ── Stage 1: read-only data ──────────────────────────────────────────
    def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int = 1000, since: Optional[int] = None
    ) -> pd.DataFrame:
        """Public OHLCV as a UTC-indexed raw frame. No account access needed.

        Pages through history when ``limit`` is above one exchange response.
        The same market type (swap = USDT-M perpetual by default) is used as
        the frozen/backtest data, so symbols never mix spot and perpetual.
        """
        exc = self.build_exchange()
        sym = ccxt_symbol(symbol, self.market_type)
        target = max(1, int(limit))
        page = 1000
        step_ms = int(timeframe_minutes(timeframe)) * 60 * 1000
        cur = since
        if cur is None and target > page:
            now_ms = int(pd.Timestamp.now(tz="UTC").value // 10**6)
            cur = max(0, now_ms - target * step_ms)
        frames: list[pd.DataFrame] = []
        fetched = 0
        while fetched < target:
            batch = min(page, target - fetched)
            raw = exc.fetch_ohlcv(sym, timeframe, since=cur, limit=batch)
            if not raw:
                break
            df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
            df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = df.set_index("ts")
            df.index.name = "timestamp"
            frames.append(df.astype(float))
            fetched += len(raw)
            nxt = int(raw[-1][0]) + step_ms
            if cur is not None and nxt <= cur:
                break
            cur = nxt
            if len(raw) < batch and since is None and target <= page:
                break
        if not frames:
            empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"], dtype=float)
            empty.index.name = "timestamp"
            return empty
        out = pd.concat(frames)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out.tail(target)

    def fetch_account(self) -> dict[str, Any]:
        """Account information (read-only). Requires API keys."""
        if not self.has_keys:
            raise PermissionError(
                "Read-only account access needs VPOFA_API_KEY and VPOFA_API_SECRET."
            )
        exc = self.build_exchange()
        return exc.fetch_balance()

    def instrument_specs(self, symbol: Optional[str] = None) -> Any:
        exc = self.build_exchange()
        markets = exc.load_markets()
        if symbol:
            return (markets.get(symbol) or markets.get(ccxt_symbol(symbol, self.market_type))
                    or markets.get(ccxt_symbol(symbol, "swap")) or {})
        return markets

    # ── Orders: never placed from this gateway ───────────────────────────
    def place_order(self, *args: Any, **kwargs: Any) -> None:
        """Orders are not placed here. Use execution_service (paper/testnet)."""
        if self.stage == STAGE_LIVE or not LIVE_TRADING_ENABLED:
            raise LiveTradingDisabled(
                "Live orders are blocked. Paper and testnet orders go through "
                "execution_service.py with hard risk limits."
            )
        raise PermissionError(
            "This gateway is read-only. Use execution_service.py for paper/testnet orders."
        )


def fetch_validated_ohlcv(
    symbol: str, timeframe: str, limit: int = 1000, *, gateway: Optional[ExchangeGateway] = None,
    now: Optional[pd.Timestamp] = None,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Fetch public OHLCV, validate it and return a feature-ready frame.

    The open candle is kept in the raw validation report (flagged as
    incomplete) and removed from the prepared frame so features never use an
    open candle.
    """
    gw = gateway or ExchangeGateway(stage=STAGE_READ_ONLY)
    raw = gw.fetch_ohlcv(symbol, timeframe, limit=limit)
    rep = validate_ohlcv(raw, timeframe, symbol, now=now)
    if not rep.ok:
        raise ValueError("Market data failed validation: " + "; ".join(rep.errors))
    if rep.checks.get("incomplete_last_bar"):
        raw = raw.iloc[:-1]
    return prepare_ohlcv(raw, timeframe), rep
