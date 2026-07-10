# API Reference

This document covers the most-used public APIs. For the full surface, see
the source docstrings.

## `vpofa6.settings`

### `Settings` (pydantic BaseSettings)
```python
from vpofa6.settings import get_settings, Settings, OperatingMode

s = get_settings()
s.mode              # OperatingMode.RESEARCH | PAPER | TESTNET | LIVE
s.exchange          # "binance" | "bybit" | "okx" | "kucoin"
s.api_key           # SecretStr — call .get_secret_value() to access
s.max_risk_per_trade  # float, fraction of equity
s.kill_switch       # bool — True halts all trading
```

### `OperatingMode`
```python
class OperatingMode(str, Enum):
    RESEARCH = "research"
    PAPER = "paper"
    TESTNET = "testnet"
    LIVE = "live"

    @property
    def is_live(self) -> bool: ...
    @property
    def allows_real_orders(self) -> bool: ...
    @property
    def needs_api_keys(self) -> bool: ...
```

## `vpofa6.security.schemas`

### `Signal`
```python
from vpofa6.security.schemas import Signal, Direction

sig = Signal(
    signal_id="v7-1736342400000-abc123",
    symbol="BTC/USDT",
    timeframe="1h",
    direction=Direction.LONG,
    ml_score=0.7,                # in [0, 1]
    proposed_size_frac=0.01,
    approved_size_frac=0.01,
    entry_price=50000.0,
    stop_price=49000.0,          # must be < entry for LONG
    target_price=52000.0,        # must be > entry for LONG
    atr_at_signal=500.0,
    regime="RANGING",
)
```

### `Order`
```python
from vpofa6.security.schemas import Order, OrderSide, OrderType, OrderStatus

order = Order(
    client_order_id="v7-1736342400000-abc123",  # required, must be unique
    symbol="BTC/USDT",
    type=OrderType.MARKET,
    side=OrderSide.BUY,
    amount=0.1,                  # base currency, must be > 0
    reduce_only=False,
)
```

### `LedgerFill`, `RegistryEntry`, `Fill`, `ModelManifest`
See `vpofa6/security/schemas.py` for full field lists.

### Atomic writes
```python
from vpofa6.security.schemas import atomic_write_json, atomic_write_text, atomic_write_bytes

atomic_write_json(path, {"a": 1})
atomic_write_text(path, "hello")
atomic_write_bytes(path, b"\x00\x01")
```

### Validated loaders
```python
from vpofa6.security.schemas import load_ledger_csv, load_registry_json

fills = load_ledger_csv(Path("fills.csv"))  # raises on malformed row
registry = load_registry_json(Path("registry.json"))  # raises on invalid entry
```

## `vpofa6.security.model_loader`

### `safe_load_model`
```python
from vpofa6.security.model_loader import safe_load_model

model = safe_load_model(Path("champion_BTC_USDT_1h.joblib"))
# Verifies: trusted dir, manifest exists, checksum matches, signature verifies
# Raises UnsafeModelLoadError (or subclass) on any failure
```

### `sign_model_file`
```python
from vpofa6.security.model_loader import sign_model_file

manifest = sign_model_file(
    model_path,
    manifest_data={
        "created_at": datetime.now(timezone.utc),
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "role": "champion",
        "feature_names": [...],
        "feature_schema_hash": "...",
        "avg_ic": 0.05,
        "avg_accuracy": 0.55,
        "avg_brier": 0.24,
        "n_training_bars": 2000,
    },
)
```

### Hashing helpers
```python
from vpofa6.security.model_loader import sha256_file, sha256_bytes, feature_schema_hash

h = sha256_file(Path("model.joblib"))
h = sha256_bytes(b"hello")
schema_hash = feature_schema_hash(["feature1", "feature2", ...])
```

## `vpofa6.live`

### `ExchangeClient`
```python
from vpofa6.live import ExchangeClient

client = ExchangeClient.from_settings()  # uses Settings
client.verify_no_withdrawal_permission()  # call before live trading
ohlcv = client.fetch_ohlcv("BTC/USDT", "1h", limit=500)
ticker = client.fetch_ticker("BTC/USDT")
book = client.fetch_order_book("BTC/USDT", limit=50)
funding = client.fetch_funding_rate("BTC/USDT")
balance = client.fetch_balance()
positions = client.fetch_positions(["BTC/USDT"])
order = client.create_order("BTC/USDT", "market", "buy", 0.1)  # requires allows_real_orders
```

### `DataStream`, `TickerStream`, `FundingStream`
```python
from vpofa6.live import DataStream, TickerStream, FundingStream

ds = DataStream("BTC/USDT", "1h")
await ds.start()
latest = ds.get_latest_closed()  # Candle or None
recent = ds.get_recent(n=200)
df = ds.to_dataframe(n=500)
print(ds.health)  # StreamHealth
await ds.stop()
```

### `MarketState`
```python
from vpofa6.live import MarketState

ms = MarketState(symbols=["BTC/USDT", "ETH/USDT"], timeframe="1h")
await ms.start()
snap = ms.snapshot()  # MarketSnapshot
print(snap.is_healthy)
print(snap.unhealthy_symbols)
df = ms.get_ohlcv_history("BTC/USDT", n=500)
await ms.stop()
```

### `RealtimeFeatureEngine`
```python
from vpofa6.live import RealtimeFeatureEngine, FeatureSchema

schema = FeatureSchema.from_feature_names(["feat1", "feat2", ...])
eng = RealtimeFeatureEngine("BTC/USDT", "1h", schema=schema)
eng.warm_up_from_history(historical_df)

# On every new closed candle:
updated = eng.update(candle)
if updated:
    features = eng.get_latest_features()  # pd.Series
    atr = eng.get_latest_atr()
    regime = eng.get_latest_regime()
```

### `RiskGuard`
```python
from vpofa6.live import RiskGuard, AccountState
from vpofa6.security.schemas import Signal

guard = RiskGuard()
outcome = guard.check_order(
    signal=sig,
    account=account_state,
    ticker_spread_frac=0.0002,
    candle_age_seconds=10,
    model_age_hours=24,
    model_schema_matches=True,
    market_healthy=True,
)
if outcome.ok:
    # submit order
else:
    print("rejected:", outcome.reasons)
```

### `PaperBroker`
```python
from vpofa6.live import PaperBroker
from vpofa6.security.schemas import OrderSide, OrderType

broker = PaperBroker(starting_equity=10_000.0)
await broker.start()

order = broker.submit_order(
    symbol="BTC/USDT",
    side=OrderSide.BUY,
    amount=0.1,
    ticker_price=50000.0,
    ticker_spread_frac=0.0002,
    atr_estimate=500.0,
    adv_estimate=1_000_000_000.0,
)

positions = broker.fetch_positions()
balance = broker.fetch_balance()
trades = broker.fetch_my_trades()

# Emergency controls
broker.close_position("BTC/USDT", market_price=51000)
broker.emergency_flatten_all(mark_prices={"BTC/USDT": 51000})

await broker.stop()
```

### `OrderManager`
```python
from vpofa6.live import OrderManager, generate_client_order_id

om = OrderManager(broker)
await om.start()

cid = generate_client_order_id("v7")
order = await om.submit_order(
    symbol="BTC/USDT", side=OrderSide.BUY, amount=0.1,
    client_order_id=cid,
)
# Idempotent: same cid → same order, no duplicate

await om.cancel_order(cid)
open_orders = om.get_open_orders()
await om.stop()
```

### `Reconciler`
```python
from vpofa6.live import Reconciler

rec = Reconciler(size_tolerance_frac=0.01, halt_on_mismatch=True)
result = rec.reconcile(internal_positions, exchange_positions)
if not result.ok:
    print("mismatches:", result.mismatches)
    print("halted:", result.halted)
# Clear after manual resolution:
# rec.clear_halt()
```

### `ExecutionEngine`
```python
from vpofa6.live import ExecutionEngine

engine = ExecutionEngine(
    symbols=["BTC/USDT", "ETH/USDT"],
    timeframe="1h",
)
await engine.start()
# ... runs forever until stopped or kill-switched
await engine.stop()

# Emergency
await engine.emergency_flatten_all()
await engine.activate_kill_switch("manual")
```

## `vpofa6.backtest_v7`

### `run_backtest_v7`
```python
from vpofa6.backtest_v7 import run_backtest_v7

result = run_backtest_v7(
    df=ohlcv_df,
    scores=model_predictions,
    atr=atr_series,
    regime=regime_series,
    timeframe="1h",
    symbol="BTC/USDT",
    exchange="binance",
    initial_capital=10_000.0,
    size_frac=0.01,
    leverage=1.0,
    funding_history=funding_rate_series,  # v7 NEW
    partial_fill_probability=0.0,
    maker_taker_mode="taker",
    n_trials_for_dsr=1,
)

print(result.summary_v7("1h"))
# Includes: sharpe, sortino, calmar, profit_factor, information_ratio,
#           deflated_sharpe, n_liquidations, n_partial_fills
```

### Performance metrics (standalone)
```python
from vpofa6.backtest_v7 import (
    sortino_ratio, calmar_ratio, profit_factor,
    information_ratio, deflated_sharpe_ratio,
    size_dependent_slippage, check_liquidation,
)
```

## `vpofa6.observability`

### `configure_logging`
```python
from vpofa6.observability import configure_logging, get_logger, bind_context

configure_logging()  # call once at process start
log = get_logger("vpofa6.my_module")
log.info("event_name", symbol="BTC/USDT", size=0.01)
bind_context(mode="live", exchange="binance")  # adds to every subsequent log line
```

### `audit`
```python
from vpofa6.observability import audit

audit("signal_generated", symbol="BTC/USDT", ml_score=0.7)
audit("order_submitted", symbol="BTC/USDT", client_order_id="v7-...",
      side="buy", amount=0.1)
audit("kill_switch_activated", reason="manual")
```

### `get_metrics`
```python
from vpofa6.observability import get_metrics

m = get_metrics()
m.gauge("vpofa6_equity_usd").set(10_000.0)
m.counter("vpofa6_orders_submitted_total").inc()
m.histogram("vpofa6_order_latency_seconds").observe(0.25)

# Export
print(m.to_prometheus_text())
print(m.to_dict())  # JSON-friendly
```

## `vpofa6.alerts`

### `dispatch_alert`
```python
import asyncio
from vpofa6.alerts import dispatch_alert, alert_kill_switch, alert_drawdown_breaker

asyncio.run(dispatch_alert(alert_kill_switch("manual")))
asyncio.run(dispatch_alert(alert_drawdown_breaker("daily", -0.025, 0.02)))
```

### Convenience constructors
```python
from vpofa6.alerts import (
    alert_signal_approved, alert_order_rejected,
    alert_drawdown_breaker, alert_kill_switch,
    alert_stale_data, alert_model_drift,
    alert_exchange_disconnect, alert_reconciliation_mismatch,
)
```

## CLI entry points

| Command          | Description                                |
|------------------|--------------------------------------------|
| `vpofa6`         | Default: end-to-end pipeline + subcommands |
| `vpofa6 backtest`| Run a backtest                             |
| `vpofa6 train`   | Train + promote a champion model           |
| `vpofa6 plan`    | Emit a portfolio trade plan                |
| `vpofa6 emergency-flatten` | Flatten all positions           |
| `vpofa6-monitor` | Read-only state monitor                    |
| `vpofa6-paper`   | Paper trading engine                       |
| `vpofa6-live`    | Live/testnet trading engine                |

See `vpofa6 <command> --help` for full options.
