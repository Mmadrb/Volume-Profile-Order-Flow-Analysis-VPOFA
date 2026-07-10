"""
VPOFA6 V8 — Binance adapter (spot + USDT-M futures, REST + WebSocket).

Wraps the ``ccxt`` library (REST) and ``ccxt.pro`` (WebSocket). The third-party
imports are deferred to ``connect()`` so the V8 package imports cleanly even
when ``ccxt`` is not installed.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import pandas as pd

from vpofa6_v8.execution.adapters.base_adapter import (
    AccountBalance,
    BrokerAdapter,
    Order,
    OrderBookSnapshot,
    OrderState,
    OrderStatus,
    OrderType,
    Position,
    Side,
    TimeInForce,
)

logger = logging.getLogger(__name__)


def _to_ms(ts: str | datetime) -> int:
    """Normalise timestamps to epoch milliseconds (Binance convention)."""
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return int(ts.timestamp() * 1000)
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


class BinanceAdapter(BrokerAdapter):
    """Binance adapter supporting both spot (binance) and USDT-M futures
    (binanceusdm). Defaults to testnet/paper."""

    venue_name: str = "binance"
    supports_streaming: bool = True
    supports_l2: bool = True
    supports_historical_ticks: bool = True

    def __init__(
        self,
        *,
        paper: bool = True,
        live_confirm: bool = False,
        market: str = "spot",            # "spot" | "future"
    ) -> None:
        super().__init__(paper=paper, live_confirm=live_confirm)
        if market not in ("spot", "future"):
            raise ValueError(f"Unknown Binance market type: {market}")
        self.market: str = market
        self._rate_limit_last_call: float = 0.0
        self._rate_limit_min_interval: float = 0.05   # 20 req/s soft cap

    # ── connection lifecycle ─────────────────────────────────────────────
    def connect(self, credentials: dict) -> bool:
        try:
            import ccxt  # noqa: F401  (lazy)
        except ImportError as exc:
            raise ImportError(
                "BinanceAdapter requires the 'ccxt' package. Install: pip install ccxt"
            ) from exc

        market_type = self.market
        if market_type == "future":
            exchange_cls = ccxt.binanceusdm
        else:
            exchange_cls = ccxt.binance

        self._client = exchange_cls({
            "apiKey": credentials.get("api_key", ""),
            "secret": credentials.get("api_secret", ""),
            "enableRateLimit": True,
            "options": {"defaultType": market_type},
        })
        if self.paper:
            self._client.set_sandbox_mode(True)

        try:
            self._client.load_markets()
            self._connected = True
            self._audit("connect", paper=self.paper, market=self.market)
            return True
        except Exception as exc:  # pragma: no cover
            logger.error("Binance connect failed: %s", exc)
            self._connected = False
            return False

    def disconnect(self) -> None:
        if self._ws_client is not None:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.ensure_future(self._ws_client.close())
                else:
                    loop.run_until_complete(self._ws_client.close())
            except Exception as exc:  # pragma: no cover
                logger.warning("WS close failed: %s", exc)
            self._ws_client = None
        self._client = None
        self._connected = False
        self._audit("disconnect")

    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    # ── rate-limit helper ────────────────────────────────────────────────
    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._rate_limit_last_call
        if elapsed < self._rate_limit_min_interval:
            time.sleep(self._rate_limit_min_interval - elapsed)
        self._rate_limit_last_call = time.monotonic()

    # ── order management ─────────────────────────────────────────────────
    def _to_ccxt_type(self, order: Order) -> str:
        return {
            OrderType.MARKET: "market",
            OrderType.LIMIT: "limit",
            OrderType.STOP: "stop",
            OrderType.STOP_LIMIT: "stop_limit",
        }[order.order_type]

    def place_order(self, order: Order) -> str:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        params: dict[str, Any] = {"clientOrderId": order.client_order_id}
        if order.reduce_only:
            params["reduceOnly"] = True
        if order.post_only:
            params["postOnly"] = True
        if order.time_in_force != TimeInForce.GTC:
            params["timeInForce"] = order.time_in_force.value

        try:
            resp = self._client.create_order(
                symbol=order.symbol,
                type=self._to_ccxt_type(order),
                side=order.side.value,
                amount=order.quantity,
                price=order.limit_price,
                params=params,
            )
            broker_id = str(resp.get("id") or resp.get("clientOrderId") or order.client_order_id)
            self._audit("place_order", coid=order.client_order_id, broker_id=broker_id)
            return broker_id
        except Exception as exc:
            logger.error("place_order failed: %s", exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        try:
            self._client.cancel_order(broker_order_id)
            self._audit("cancel_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("cancel_order failed: %s", exc)
            return False

    def modify_order(self, broker_order_id: str, modifications: dict) -> bool:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        try:
            self._client.edit_order(
                broker_order_id,
                symbol=modifications.get("symbol"),
                type=modifications.get("type", "limit"),
                side=modifications.get("side"),
                amount=modifications.get("quantity"),
                price=modifications.get("limit_price"),
            )
            self._audit("modify_order", broker_id=broker_order_id)
            return True
        except Exception as exc:
            logger.error("modify_order failed: %s", exc)
            return False

    def get_order_status(self, broker_order_id: str) -> OrderStatus:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        try:
            info = self._client.fetch_order(broker_order_id, symbol=None) if False else \
                   self._client.fetch_order(broker_order_id)
            status_map = {
                "open": OrderState.NEW,
                "closed": OrderState.FILLED,
                "canceled": OrderState.CANCELLED,
                "cancelled": OrderState.CANCELLED,
                "expired": OrderState.EXPIRED,
                "rejected": OrderState.REJECTED,
            }
            raw = info.get("status", "open")
            state = status_map.get(raw, OrderState.PENDING)
            if info.get("filled", 0.0) > 0 and info.get("remaining", 0.0) > 0:
                state = OrderState.PARTIALLY_FILLED
            return OrderStatus(
                broker_order_id=str(info.get("id", broker_order_id)),
                client_order_id=str(info.get("clientOrderId", "")),
                status=state,
                filled_qty=float(info.get("filled", 0.0) or 0.0),
                avg_fill_price=float(info.get("average") or 0.0) or None,
                commission=float(info.get("fee", {}).get("cost", 0.0) or 0.0),
                timestamp=info.get("datetime", _utcnow_iso()),
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("get_order_status failed: %s", exc)
            return OrderStatus(
                broker_order_id=broker_order_id,
                status=OrderState.REJECTED,
                error_message=str(exc),
                venue=self.venue_name,
            )

    def get_positions(self) -> list[Position]:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        try:
            if self.market == "future":
                raw = self._client.fetch_positions()
                positions: list[Position] = []
                for p in raw:
                    qty = float(p.get("contracts", 0.0) or 0.0)
                    if qty == 0:
                        continue
                    positions.append(Position(
                        symbol=str(p.get("symbol", "")),
                        qty=qty,
                        avg_price=float(p.get("entryPrice") or p.get("entryPrice") or 0.0) or 0.0,
                        market_price=float(p.get("markPrice") or 0.0) or 0.0,
                        unrealized_pnl=float(p.get("unrealizedPnl", 0.0) or 0.0),
                        realized_pnl=float(p.get("realizedPnl", 0.0) or 0.0),
                        venue=self.venue_name,
                    ))
                return positions
            else:
                # Spot "positions" are just balances
                bal = self._client.fetch_balance()
                positions = []
                for coin, info in bal.get("total", {}).items():
                    total = float(info or 0.0)
                    if total > 0 and coin not in ("USD", "USDT"):
                        positions.append(Position(
                            symbol=coin,
                            qty=total,
                            avg_price=0.0,
                            market_price=0.0,
                            unrealized_pnl=0.0,
                            realized_pnl=0.0,
                            venue=self.venue_name,
                            currency=coin,
                        ))
                return positions
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> AccountBalance:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        try:
            bal = self._client.fetch_balance()
            return AccountBalance(
                cash=float(bal.get("free", {}).get("USDT", 0.0) or 0.0),
                equity=float(bal.get("total", {}).get("USDT", 0.0) or 0.0),
                margin=float(bal.get("used", {}).get("USDT", 0.0) or 0.0),
                margin_available=float(bal.get("free", {}).get("USDT", 0.0) or 0.0),
                currency="USDT",
                venue=self.venue_name,
            )
        except Exception as exc:
            logger.error("get_account_balance failed: %s", exc)
            return AccountBalance(venue=self.venue_name)

    # ── market data ──────────────────────────────────────────────────────
    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        since = _to_ms(start)
        end_ms = _to_ms(end)
        all_rows: list[list[Any]] = []
        while since < end_ms:
            ohlcv = self._client.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            all_rows.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            if len(ohlcv) < 1000:
                break
            self._throttle()
        df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df[df["ts"] <= pd.Timestamp(end_ms, unit="ms", tz="UTC")]
        return df.reset_index(drop=True)

    def get_historical_ticks(
        self,
        symbol: str,
        start: str | datetime,
        end: str | datetime,
    ) -> pd.DataFrame:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        since = _to_ms(start)
        end_ms = _to_ms(end)
        all_rows: list[list[Any]] = []
        while since < end_ms:
            trades = self._client.fetch_trades(symbol, since=since, limit=1000)
            if not trades:
                break
            for t in trades:
                all_rows.append([
                    t.get("timestamp"),
                    float(t.get("price", 0.0)),
                    float(t.get("amount", 0.0)),
                    t.get("side", "unknown"),
                ])
            since = trades[-1].get("timestamp", since) + 1
            if len(trades) < 1000:
                break
            self._throttle()
        df = pd.DataFrame(all_rows, columns=["ts", "price", "volume", "side"])
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df

    def get_order_book(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        if not self.is_connected():
            raise RuntimeError("BinanceAdapter not connected")
        self._throttle()
        ob = self._client.fetch_order_book(symbol, limit=depth)
        return OrderBookSnapshot(
            symbol=symbol,
            bids=[(float(p), float(q)) for p, q in ob.get("bids", [])],
            asks=[(float(p), float(q)) for p, q in ob.get("asks", [])],
            venue=self.venue_name,
        )

    async def _watch_order_book(self, symbol: str) -> None:
        """Async L2 stream — caller is responsible for running an event loop."""
        try:
            import ccxt.pro as ccxtpro  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Binance WS streaming requires 'ccxt' with pro support"
            ) from exc
        if self._ws_client is None:
            kwargs = {
                "apiKey": getattr(self._client, "apiKey", ""),
                "secret": getattr(self._client, "secret", ""),
                "enableRateLimit": True,
                "options": {"defaultType": self.market},
            }
            self._ws_client = ccxtpro.binance(kwargs)
        if self.paper:
            self._ws_client.set_sandbox_mode(True)
        while True:
            try:
                ob = await self._ws_client.watch_order_book(symbol)
                cb = self._md_callbacks.get(symbol)
                if cb:
                    cb(ob)
            except Exception as exc:  # pragma: no cover
                logger.warning("Binance WS error: %s", exc)
                await asyncio.sleep(1)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


__all__ = ["BinanceAdapter"]
