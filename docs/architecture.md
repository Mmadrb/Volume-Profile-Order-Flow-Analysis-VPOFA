# Architecture

vpofa6 v7 is a layered system. This document describes the layers, their
responsibilities, and how they interact.

## High-level diagram

```
                    ┌─────────────────────────────────────────┐
                    │            Settings (env vars)            │
                    │  mode / exchange / risk limits / keys    │
                    └────────────────────┬─────────────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────┐
        │                                │                            │
        ▼                                ▼                            ▼
  ┌──────────┐                  ┌─────────────────┐          ┌──────────────┐
  │ MarketState│                 │ ExecutionEngine │          │  AuditLog    │
  │ (DataStream│ ◄────────────── │  (orchestrator) │ ───────► │  Metrics     │
  │  Ticker    │                 │                  │          │  Alerts      │
  │  Funding)  │                 └────────┬─────────┘          └──────────────┘
  └─────┬──────┘                          │
        │                                  ▼
        │                  ┌───────────────────────────────────────┐
        │                  │ RiskGuard ← PositionManager            │
        │                  │             ↑                          │
        ▼                  │ OrderManager ← Broker / PaperBroker    │
  ┌──────────────┐         │             ↑                          │
  │ RealtimeFeat │ ───────►│ Reconciler                                │
  │ Engine       │         └───────────────────────────────────────┘
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │ Champion     │ ───► predict_proba ───► Signal ───► RiskGuard ───► Order
  │ Model (safe) │
  └──────────────┘
```

## Module responsibilities

### `vpofa6.settings` (v7 NEW)
Typed runtime configuration from environment variables via pydantic-settings.
Owns: mode, exchange, API keys, risk limit overrides, alert config, model
security config.

### `vpofa6.config`
Static constants that don't change per-run: exchange fee tables, timeframe
specs (label horizons, slippage multipliers), strategy constants (ATR
multipliers, direction weights), model training defaults. Risk limits are
seeded from Settings but accessed via `config.RISK` for backward compat.

### `vpofa6.universe`
Point-in-time crypto perp universe with listing/delisting dates. Survivorship
bias prevention: `is_listed_at(symbol, when)` returns False before listing
date or after delisting date.

### `vpofa6.features`
Causal feature engineering. Three sub-modules:
- `vp_rolling`: rolling volume profile (the v6.0 leakage fix)
- `orderflow`: CVD, imbalance, toxicity
- `technical`: ATR, ADX, regime detection, RSI, Bollinger

`matrix.build_feature_matrix` combines them into the canonical feature set.

### `vpofa6.labels`
Triple-barrier labels with cost-adjusted entry. Direction from a multi-factor
rule (CVD slope + MA signal + imbalance). Per-timeframe label horizons.

### `vpofa6.cv`
Purged walk-forward CV with in-fold feature selection (no test-set leakage
in feature selection). HPO uses a dedicated split, excluded from final
training.

### `vpofa6.model`
CatBoost + isotonic calibration. Per-fold metrics. GPU auto-detection.

### `vpofa6.train`
Champion/challenger promotion with IC margin gate. First-model promotion
requires `min_abs_ic` to prevent noise-fit models from becoming champion.
Drift-triggered retrain (PSI with Bonferroni correction + IC decay).
**v7**: signs model files with HMAC-SHA256 manifest. Writes model cards.

### `vpofa6.costs`
Fee + spread + slippage + funding cost model. Per-exchange fee tables.
Per-timeframe slippage multipliers. Per-category spread multipliers.

### `vpofa6.backtest`
v6.1 backtester. Same-bar execution. Kept for backward compat.

### `vpofa6.backtest_v7` (v7 NEW)
v7 backtester with realistic execution:
- Next-bar open execution (not same-bar close)
- Size-dependent slippage (square-root impact model)
- TP slippage (limit fills at or better)
- Partial fill simulation
- Liquidation engine (maintenance margin check)
- Maker/taker execution modes
- Historical funding integration
- Full performance metrics: Sortino, Calmar, Profit Factor, IR, Deflated Sharpe

### `vpofa6.portfolio`
Portfolio-level risk manager. Applies correlation haircut, gross cap, net
bias cap, VaR cap, drawdown breakers to a set of candidate signals.
**v7 NEW**: source-aware drawdown aggregation (paper fills don't halt live).

### `vpofa6.sizing`
Realized-payoff Kelly sizing using actual trade outcomes from the ledger.
Hard-capped at `max_risk_per_trade`. **v7 NEW**: regime-conditioned
fractional Kelly (0.25 / 0.50 / 0.75 by regime).

### `vpofa6.ledger`
Persistent trade ledger (CSV). **v7 NEW**: Pydantic-validated writes —
malformed fills are rejected, not silently NaN'd.

### `vpofa6.funding`
Live funding rate fetch with 5-min cache. **v7 NEW**: historical funding
fetch with Parquet cache + `funding_rate_at(history, when)` lookup.

### `vpofa6.live` (v7 NEW — the entire live stack)

#### `exchange_client`
Unified ccxt wrapper. Multi-exchange. Rate-limit aware. Retry with jitter.
Verifies API key lacks withdrawal permission before live trading.

#### `data_stream`
Streaming OHLCV / ticker / funding. Reconnect with backoff. Outlier candle
rejection (10× ATR). Gap detection. Stale-data detection. Multi-exchange
fallback. Persists to Parquet.

#### `market_state`
Aggregates per-symbol streams into one `MarketSnapshot`. `is_healthy` flag
flips to False if ANY symbol's data is stale. The ExecutionEngine reads
this before every order.

#### `realtime_features`
Incremental feature builder. Verifies batch == streaming output (causality
test). Schema-checks against the model's expected features. Rejects
incomplete candles by default.

#### `paper_broker`
Simulated broker. Order lifecycle: submitted → accepted → [partial] → filled.
Realistic fees, spread, slippage, funding. Ledger integration. Emergency
flatten.

#### `broker`
Real-exchange broker. Wraps `ExchangeClient` for typed order actions.
Only constructed in testnet/live mode.

#### `order_manager`
Idempotent order lifecycle. Unique client order IDs (timestamp + random).
Tracks every order in memory + on disk (JSONL). Retries safely (no
duplicate orders). Polls order status every 5s.

#### `position_manager`
Tracks open positions. Computes `AccountState` for the risk guard.
Tracks realized PnL today / this week / trailing 30d. Peak equity for
drawdown calculation.

#### `reconciliation`
Compares internal ledger with exchange state every 60s. Halts on mismatch.
NEVER auto-corrects — manual review required.

#### `risk_guard`
Pre-trade risk checker. 18+ checks (see [risk_management.md](risk_management.md)).
NO ORDER BYPASSES THIS.

#### `execution_engine`
The orchestrator. Owns the full live stack. Main loop:
1. Check kill switch + drawdown breakers
2. Read MarketSnapshot
3. For each symbol: features → model → signal → risk → order
4. Periodically: reconcile, accrue funding, update metrics

Constructs Broker (real/testnet) or PaperBroker based on mode.

### `vpofa6.security` (v7 NEW)

#### `schemas`
Pydantic models for every persisted/traded object: LedgerFill, RegistryEntry,
Order, Fill, Signal, ModelManifest. Atomic write helpers. Validated CSV/JSON
loaders (reject malformed data instead of NaN-ing).

#### `model_loader`
Safe model loading with checksum + signature verification. Refuses unsigned
or tampered models. `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes` bypasses (dev only).

### `vpofa6.observability` (v7 NEW)

#### `logging`
Structured JSON logging via structlog. Automatic secret redaction. Contextual
binding (every log line carries mode/exchange/symbol).

#### `audit`
Append-only JSONL audit log. One file per UTC day. Every trade-related event
written here. Exhaustive event-type set (typos detected at write time).

#### `metrics`
Prometheus-style counters / gauges / histograms. In-memory. Prometheus text
exposition format exporter (when `VPOFA6_METRICS_ENABLED=true`).

### `vpofa6.alerts` (v7 NEW)
Multi-channel alert dispatcher. Telegram, Discord, Slack, email. All optional.
Async send (doesn't block the trading loop). Convenience constructors for
common alert events.

## Data flow

### Training (research mode)
```
fetch_ohlcv → build_feature_matrix → generate_labels →
purged_walk_forward_splits → train_calibrated_model →
save_model (with manifest) → update_registry → write_model_card
```

### Backtesting (research mode)
```
fetch_ohlcv → build_feature_matrix → generate_labels →
train_calibrated_model → predict_proba →
run_backtest_v7 (next-bar execution, full metrics) →
record_backtest_trades (to ledger)
```

### Paper trading (paper mode)
```
DataStream (live OHLCV) → RealtimeFeatureEngine →
load_champion (safe_load_model) → predict_proba →
build Signal → RiskGuard.check_order →
PaperBroker.submit_order (simulated fill) →
audit + metrics + alerts
```

### Live trading (live mode)
```
DataStream (live OHLCV) → RealtimeFeatureEngine →
load_champion (safe_load_model) → predict_proba →
build Signal → RiskGuard.check_order →
OrderManager.submit_order → Broker.create_order (real exchange) →
audit + metrics + alerts
                                ↓
                        Reconciler (every 60s) → halt on mismatch
```

## Safety invariants

These are enforced everywhere and cannot be bypassed without explicit
flag/consent:

1. Default mode is research.
2. Live mode requires `--live` AND `VPOFA6_CONFIRM_LIVE_TRADING=yes`.
3. No order may bypass `RiskGuard.check_order()`.
4. All orders use idempotent client order IDs.
5. Reconciliation halts trading on mismatch.
6. Kill switch is always available (manual + automatic).
7. Stale data / stale model / volatility halts block new entries.
8. Model files are checksummed + signed; untrusted loads require explicit flag.
9. No secret is ever logged.
10. No corrupted CSV/JSON may silently introduce NaNs.

## Performance considerations

- Feature computation: ~50ms per bar (rolling VP is the bottleneck)
- RiskGuard.check_order: ~1ms (pure Python, no I/O)
- Reconciler: ~500ms (one exchange API call per symbol)
- Audit log write: ~1ms (fsync is the bottleneck)
- Metrics update: ~0.1ms (in-memory)

The main loop sleeps until the next bar close, so CPU usage is minimal
between bars. During a bar close, the per-symbol processing is parallelizable
but currently sequential.

## Extending the system

### Add a new exchange
1. Add to `EXCHANGE_COSTS` in `config.py`
2. Add to `DEFAULT_EXCHANGE_ORDER`
3. Add perp symbol mapping in `universe._venues()`
4. Test via paper mode

### Add a new feature
1. Add the feature function to the appropriate `features/` submodule
2. Add the column name to the relevant `*_COLUMNS` tuple
3. Add to `ALL_FEATURE_COLUMNS` in `matrix.py` if new
4. Run `tests/test_causality.py` to verify no leakage
5. Run `tests/live/test_realtime_features.py::test_batch_equals_streaming_*`
   to verify batch == streaming

### Add a new risk check
1. Add the check to `RiskGuard.check_order()` in `live/risk_guard.py`
2. Add to `checks_passed` or `checks_failed` based on result
3. Add a unit test in `tests/live/test_risk_guard.py`
4. Document in [risk_management.md](risk_management.md)

### Add a new alert event
1. Add the event to `AUDIT_EVENTS` in `observability/audit.py`
2. Add a convenience constructor in `alerts/notifier.py`
3. Wire it into the engine at the appropriate point
4. Add a test in `tests/alerts/test_alerts.py`
