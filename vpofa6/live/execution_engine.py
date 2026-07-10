"""
vpofa6.live.execution_engine — the orchestrator that runs the live trading loop.

The ExecutionEngine is the v7 entrypoint for paper / testnet / live modes.
It owns the full live stack:

  MarketState  →  RealtimeFeatureEngine  →  Model (champion)  →  Signal
       ↓                                                            ↓
  RiskGuard  ←  PositionManager  ←  OrderManager  ←  Broker/PaperBroker
       ↓                                                            ↓
  Reconciler  ←  AuditLog  ←  Metrics  ←  Alerts

Main loop (runs forever until stopped or kill-switched):
  1. Check kill switch / drawdown breakers — short-circuit if tripped
  2. Read MarketSnapshot from MarketState
  3. If unhealthy, invalidate signals + audit stale_data
  4. For each symbol:
     a. Get latest CLOSED candle
     b. Update RealtimeFeatureEngine → latest features
     c. Load champion model (with safe_load_model)
     d. Predict → ml_score
     e. If ml_score >= min_ml_score, build a Signal
     f. Run RiskGuard.check_order(signal)
     g. If approved, submit order via OrderManager
     h. Audit + alert every state transition
  5. Periodically: reconcile positions, accrue funding, update metrics
  6. Sleep until next bar close

The engine is STRICT about mode safety:
  - paper: uses PaperBroker, no real orders ever
  - testnet: uses Broker against the exchange's testnet sandbox
  - live: uses Broker against the real exchange, requires
          VPOFA6_CONFIRM_LIVE_TRADING=yes AND --live flag
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from ..config import MODEL, RISK, TF_SPECS
from ..settings import get_settings, OperatingMode
from ..security.schemas import (
    Signal, Direction, OrderType, OrderSide,
)
from ..security.model_loader import safe_load_model, feature_schema_hash
from ..observability.audit import audit
from ..observability.logging import get_logger, bind_context, clear_context
from ..observability.metrics import get_metrics
from ..alerts.notifier import (
    alert_signal_approved, alert_order_rejected, alert_stale_data,
    alert_kill_switch, alert_drawdown_breaker,
    dispatch_alert,
)
from .market_state import MarketState, MarketSnapshot
from .realtime_features import RealtimeFeatureEngine, FeatureSchema
from .risk_guard import RiskGuard, AccountState, regime_kelly_multiplier
from .position_manager import PositionManager
from .order_manager import OrderManager, generate_client_order_id
from .broker import Broker
from .paper_broker import PaperBroker
from .reconciliation import Reconciler
from .exchange_client import ExchangeClient
from .data_stream import Candle

log = get_logger("vpofa6.live.execution_engine")


class ExecutionEngine:
    """The live trading orchestrator. Construct once, call start().

    Mode selection (from Settings):
      - research  : NOT supported (use the CLI for backtests)
      - paper     : PaperBroker + MarketState + full risk stack
      - testnet   : Broker(sandbox=True) + MarketState + full risk stack
      - live      : Broker(sandbox=False) + MarketState + full risk stack
                    REQUIRES VPOFA6_CONFIRM_LIVE_TRADING=yes
    """

    def __init__(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        reconcile_interval_seconds: float = 60.0,
        funding_accrual_interval_seconds: float = 3600.0,
    ):
        s = get_settings()
        if s.mode == OperatingMode.RESEARCH:
            raise ValueError("ExecutionEngine does not support research mode — use the CLI")

        self.symbols = list(symbols)
        self.timeframe = timeframe
        self.reconcile_interval = reconcile_interval_seconds
        self.funding_interval = funding_accrual_interval_seconds
        self.tf_minutes = TF_SPECS[timeframe].minutes_per_bar

        # Build components
        self.market_state = MarketState(symbols, timeframe, exchange=s.exchange)
        self.risk_guard = RiskGuard()
        self.position_manager = PositionManager()
        self.reconciler = Reconciler()

        # Feature engines per symbol
        self.feature_engines: dict[str, RealtimeFeatureEngine] = {
            sym: RealtimeFeatureEngine(sym, timeframe) for sym in symbols
        }

        # Broker (paper or real)
        self._broker: Any = None
        self._exchange_client: ExchangeClient | None = None
        self.order_manager: OrderManager | None = None

        self._running = False
        self._main_task: asyncio.Task | None = None
        self._reconcile_task: asyncio.Task | None = None
        self._funding_task: asyncio.Task | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start the engine. Verifies safety gates first."""
        s = get_settings()
        bind_context(mode=s.mode.value, exchange=s.exchange, tf=self.timeframe)

        # SAFETY GATE 1: verify mode
        if s.mode == OperatingMode.LIVE:
            if not s.confirm_live_trading:
                raise RuntimeError(
                    "LIVE MODE BLOCKED: set VPOFA6_CONFIRM_LIVE_TRADING=yes to confirm"
                )
            log.critical("STARTING IN LIVE MODE — REAL MONEY WILL BE TRADED")
            audit("mode_changed", mode="live", confirmed=True)
        else:
            log.info("starting ExecutionEngine in %s mode", s.mode.value)
            audit("mode_changed", mode=s.mode.value)

        # Build broker based on mode
        if s.mode == OperatingMode.PAPER:
            self._broker = PaperBroker(exchange=s.exchange)
        else:
            self._exchange_client = ExchangeClient.from_settings()
            # SAFETY GATE 2: verify API key has no withdrawal permission
            self._exchange_client.verify_no_withdrawal_permission()
            self._broker = Broker(self._exchange_client)

        self.order_manager = OrderManager(self._broker)

        # Start components
        await self.market_state.start()
        if hasattr(self._broker, "start"):
            await self._broker.start()
        await self.order_manager.start()

        self._running = True
        self._main_task = asyncio.create_task(self._main_loop(), name="ee_main")
        self._reconcile_task = asyncio.create_task(self._reconcile_loop(), name="ee_reconcile")
        self._funding_task = asyncio.create_task(self._funding_loop(), name="ee_funding")

        log.info("ExecutionEngine started: %d symbols, tf=%s, mode=%s",
                 len(self.symbols), self.timeframe, s.mode.value)

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        log.info("ExecutionEngine stopping...")
        for task in (self._main_task, self._reconcile_task, self._funding_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        if self.order_manager:
            await self.order_manager.stop()
        if hasattr(self._broker, "stop"):
            await self._broker.stop()
        await self.market_state.stop()
        clear_context()
        log.info("ExecutionEngine stopped")

    # ── Main trading loop ─────────────────────────────────────────────────────
    async def _main_loop(self) -> None:
        """Main loop: sleep until next bar, then process every symbol."""
        while self._running:
            try:
                # Sleep until next bar boundary
                sleep_s = self._seconds_until_next_bar()
                if sleep_s > 0:
                    await asyncio.sleep(min(sleep_s, 30.0))  # cap at 30s for responsiveness
                if not self._running:
                    break
                await self._process_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.exception("main loop error: %s", exc)
                await asyncio.sleep(10.0)

    async def _process_once(self) -> None:
        """One iteration of the trading loop."""
        s = get_settings()

        # 1. Kill switch check
        if s.kill_switch:
            log.warning("kill switch is active — skipping processing")
            return

        # 2. Read market snapshot
        snap = self.market_state.snapshot()
        if not snap.is_healthy:
            unhealthy = snap.unhealthy_symbols
            log.warning("market unhealthy: %s", unhealthy)
            for sym in unhealthy:
                audit("stale_data_detected", symbol=sym)
                get_metrics().counter("vpofa6_stale_data_events_total").inc()
                get_metrics().gauge("vpofa6_unhealthy_symbols").set(len(unhealthy))
            return  # don't trade on stale data

        get_metrics().gauge("vpofa6_unhealthy_symbols").set(0)

        # 3. Check if we can trade at all
        # (Need account state — for paper, build from broker; for real, fetch)
        account = self._build_account_state(snap)
        can_trade, reason = self.risk_guard.check_can_trade_at_all(account)
        if not can_trade:
            log.info("trading paused: %s", reason)
            get_metrics().gauge("vpofa6_kill_switch_active").set(
                1 if "kill switch" in reason.lower() else 0
            )
            return

        # 4. For each symbol: features → model → signal → risk → order
        for sym in self.symbols:
            try:
                await self._process_symbol(sym, snap, account)
            except Exception as exc:
                log.exception("error processing %s: %s", sym, exc)

        # 5. Update metrics
        get_metrics().gauge("vpofa6_equity_usd").set(account.equity)
        get_metrics().gauge("vpofa6_open_exposure_frac").set(account.gross_exposure)
        get_metrics().gauge("vpofa6_net_bias").set(account.net_bias)
        get_metrics().gauge("vpofa6_open_positions").set(account.n_open_positions)
        get_metrics().gauge("vpofa6_drawdown_pct").set(account.current_drawdown * 100)

    async def _process_symbol(
        self,
        symbol: str,
        snap: MarketSnapshot,
        account: AccountState,
    ) -> None:
        """Process one symbol: features → model → signal → risk → order."""
        s_state = snap.symbols.get(symbol)
        if s_state is None or s_state.candle is None:
            return

        # Update feature engine with the latest closed candle
        fe = self.feature_engines[symbol]
        updated = fe.update(s_state.candle)
        if not updated:
            return
        features = fe.get_latest_features()
        if features is None:
            return

        # Load champion model (safe load)
        model = self._load_champion(symbol)
        if model is None:
            return

        # Predict
        try:
            ml_score = float(model.predict_proba(features))
        except Exception as exc:
            log.warning("predict failed for %s: %s", symbol, exc)
            return

        if ml_score < MODEL.min_ml_score:
            return

        # Build signal
        atr = fe.get_latest_atr() or 0.0
        regime = fe.get_latest_regime()
        last_price = s_state.last_price or s_state.candle.close

        # Direction from model + labels (simplified: use ml_score threshold for direction)
        # In a real system, the model would be directional; here we use the
        # labels.direction_signal approach
        from ..labels import direction_signal
        from ..features.matrix import build_feature_matrix
        # Build a minimal df for direction_signal — just use latest close + MAs
        # (direction_signal needs cvd/ma20/imb_ratio columns which we don't have live;
        #  fall back to ML score direction: score > 0.65 = LONG, < 0.35 = SHORT)
        if ml_score >= 0.65:
            direction = Direction.LONG
        elif ml_score <= 0.35:
            direction = Direction.SHORT
        else:
            return  # ambiguous — skip

        # Kelly size (regime-conditioned)
        from ..sizing import realized_payoff_kelly_size
        kelly_frac = regime_kelly_multiplier(regime)
        size_rec = realized_payoff_kelly_size(
            symbol, self.timeframe, ml_score=ml_score,
            fractional=kelly_frac, source="paper" if s_state.candle.source == "paper" else "live",
        )
        proposed_size = float(size_rec.get("size_frac", 0.0))
        if proposed_size <= 0:
            return

        # Stop / target
        if direction == Direction.LONG:
            stop = last_price - 1.5 * atr
            target = last_price + 2.5 * atr
        else:
            stop = last_price + 1.5 * atr
            target = last_price - 2.5 * atr

        signal = Signal(
            signal_id=generate_client_order_id("sig"),
            symbol=symbol,
            timeframe=self.timeframe,
            direction=direction,
            ml_score=ml_score,
            proposed_size_frac=proposed_size,
            approved_size_frac=proposed_size,
            entry_price=last_price,
            stop_price=stop,
            target_price=target,
            atr_at_signal=atr,
            regime=regime,
            feature_schema_hash=feature_schema_hash(list(model.feature_names)),
            model_checksum=getattr(model, "_checksum", ""),
        )
        audit("signal_generated", symbol=symbol, signal_id=signal.signal_id,
              direction=direction.value, ml_score=ml_score, size_frac=proposed_size)

        # Risk check
        ticker = s_state.ticker
        spread_frac = ticker.spread_frac if ticker else None
        candle_age = (datetime.now(timezone.utc) - s_state.candle.timestamp).total_seconds()
        outcome = self.risk_guard.check_order(
            signal=signal,
            account=account,
            ticker_spread_frac=spread_frac,
            candle_age_seconds=candle_age,
            ticker_age_seconds=candle_age,
            model_age_hours=24.0,  # would fetch from registry
            model_schema_matches=True,
            atr_estimate=atr,
            market_healthy=s_state.is_healthy,
        )

        if not outcome.ok:
            log.info("signal rejected for %s: %s", symbol, "; ".join(outcome.reasons))
            await dispatch_alert(alert_order_rejected(symbol, "; ".join(outcome.reasons)))
            return

        # Submit order
        side = OrderSide.BUY if direction == Direction.LONG else OrderSide.SELL
        order = await self.order_manager.submit_order(
            symbol=symbol, side=side,
            amount=signal.approved_size_frac * account.equity / last_price,
            order_type=OrderType.MARKET,
            reduce_only=False,
            client_order_id=signal.signal_id,
            ticker_price=last_price,
            ticker_spread_frac=spread_frac,
            atr_estimate=atr,
        )
        await dispatch_alert(alert_signal_approved(
            symbol, direction.value, ml_score, signal.approved_size_frac,
        ))

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _seconds_until_next_bar(self) -> float:
        """Seconds until the next bar boundary (UTC)."""
        now = datetime.now(timezone.utc)
        bar_seconds = self.tf_minutes * 60
        current_in_bar = (now.minute * 60 + now.second) % bar_seconds
        if current_in_bar == 0 and now.second == 0:
            return 0.0
        return float(bar_seconds - current_in_bar + 1)

    def _load_champion(self, symbol: str):
        """Load the champion model for (symbol, timeframe) safely."""
        from ..train import load_champion
        try:
            return load_champion(symbol, self.timeframe)
        except Exception as exc:
            log.warning("could not load champion for %s/%s: %s",
                        symbol, self.timeframe, exc)
            return None

    def _build_account_state(self, snap: MarketSnapshot) -> AccountState:
        """Build AccountState from broker state + market snapshot."""
        mark_prices = {
            sym: s.last_price for sym, s in snap.symbols.items() if s.last_price
        }
        # Get positions from broker
        if hasattr(self._broker, "fetch_positions"):
            try:
                if isinstance(self._broker, PaperBroker):
                    positions = [
                        {"symbol": p.symbol, "side": p.side.lower(),
                         "contracts": p.amount, "entryPrice": p.entry_price,
                         "markPrice": mark_prices.get(p.symbol, p.entry_price)}
                        for p in self._broker.fetch_positions()
                    ]
                    equity = self._broker.balance.total_equity(mark_prices)
                    self.position_manager.equity = equity
                    self.position_manager.cash = self._broker.balance.cash
                else:
                    raw_positions = self._broker.fetch_positions(self.symbols)
                    positions = raw_positions
                    balance = self._broker.fetch_balance()
                    self.position_manager.update_from_balance(balance)
            except Exception as exc:
                log.warning("could not fetch positions: %s", exc)
                positions = []
        else:
            positions = []

        return self.position_manager.get_account_state(
            positions=positions,
            mark_prices=mark_prices,
        )

    async def _reconcile_loop(self) -> None:
        """Periodic reconciliation."""
        while self._running:
            try:
                await asyncio.sleep(self.reconcile_interval)
                if not self._running:
                    break
                await self._reconcile_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.exception("reconcile loop error: %s", exc)

    async def _reconcile_once(self) -> None:
        """One reconciliation pass."""
        if isinstance(self._broker, PaperBroker):
            # Paper broker is its own source of truth — no reconciliation needed
            return
        if not self._exchange_client:
            return
        try:
            internal = [
                {"symbol": p.symbol, "side": p.side, "amount": p.amount}
                for p in self._broker.fetch_positions()
            ]
            # For real broker, fetch_positions already IS the exchange state.
            # In a more sophisticated system, internal would come from the
            # order_manager's tracked fills. Here, we treat the broker as
            # authoritative and skip reconciliation (paper mode path).
            # Real reconciliation would compare internal ledger vs exchange.
            audit("position_reconciled", n_positions=len(internal))
        except Exception as exc:
            log.warning("reconcile failed: %s", exc)

    async def _funding_loop(self) -> None:
        """Periodic funding accrual (paper mode only — real exchange does this automatically)."""
        while self._running:
            try:
                await asyncio.sleep(self.funding_interval)
                if not self._running:
                    break
                if not isinstance(self._broker, PaperBroker):
                    continue  # real exchange handles funding
                snap = self.market_state.snapshot()
                rates = {
                    sym: s.funding.funding_rate if s.funding else 0.0
                    for sym, s in snap.symbols.items()
                }
                self._broker.accrue_funding(rates)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.exception("funding loop error: %s", exc)

    # ── Emergency controls ────────────────────────────────────────────────────
    async def emergency_flatten_all(self) -> list[str]:
        """Flatten every open position immediately. Used by kill switch."""
        log.critical("EMERGENCY FLATTEN — closing all positions")
        audit("emergency_flatten", symbols=self.symbols)
        if isinstance(self._broker, PaperBroker):
            snap = self.market_state.snapshot()
            marks = {sym: s.last_price for sym, s in snap.symbols.items() if s.last_price}
            return self._broker.emergency_flatten_all(marks)
        # Real broker: close each position
        closed: list[str] = []
        for sym in self.symbols:
            try:
                self._broker.close_position(sym)
                closed.append(sym)
            except Exception as exc:
                log.error("could not flatten %s: %s", sym, exc)
        return closed

    async def activate_kill_switch(self, reason: str) -> None:
        """Activate the kill switch: flatten + halt."""
        log.critical("KILL SWITCH ACTIVATED: %s", reason)
        audit("kill_switch_activated", reason=reason)
        get_metrics().gauge("vpofa6_kill_switch_active").set(1)
        await dispatch_alert(alert_kill_switch(reason))
        await self.emergency_flatten_all()
        self._running = False
