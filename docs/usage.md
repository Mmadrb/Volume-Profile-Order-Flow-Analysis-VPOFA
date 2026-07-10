# Usage Guide

This guide covers the common workflows in vpofa6 v7. For installation see
[INSTALL.md](../INSTALL.md). For configuration see [configuration.md](configuration.md).

## Operating modes

vpofa6 has four modes, in strictly increasing risk:

| Mode      | Description                                  | Orders       | Real money |
|-----------|----------------------------------------------|--------------|------------|
| research  | Backtests, training, offline analysis (default) | None      | No         |
| paper     | Live data + simulated execution              | Simulated    | No         |
| testnet   | Exchange testnet with real API keys          | Real (testnet) | No       |
| live      | Real exchange, real money                    | Real         | **Yes**    |

Set the mode via `VPOFA6_MODE` env var or the `--mode` CLI flag.

## Research mode

### Train a champion model

```bash
# Train BTC/USDT 1h model using live OHLCV
vpofa6 train --symbol BTC/USDT --timeframe 1h --bars 3000 --live
```

This runs:
1. Fetch OHLCV (live or synthetic)
2. Build causal features (rolling volume profile, orderflow, technical)
3. Generate triple-barrier labels (cost-adjusted)
4. Walk-forward CV (5 folds, purged, embargoed)
5. Optional Optuna HPO (2-fold dedicated split)
6. Train final CatBoost on HPO-excluded train indices
7. Calibrate (isotonic) on out-of-fold predictions
8. Compare challenger vs champion; promote if IC margin met
9. Save model with signed manifest + write model card

### Run a backtest

```bash
# v6.1 backtester (same-bar execution, basic metrics)
vpofa6 backtest --symbol BTC/USDT --timeframe 1h --bars 5000

# v7 backtester (next-bar execution, full metrics, historical funding)
vpofa6 backtest --symbol BTC/USDT --timeframe 1h --bars 5000 \
    --v7 --use-historical-funding --leverage 2.0
```

The v7 backtester reports:
- Sharpe, **Sortino**, **Calmar**, **Profit Factor**, **Information Ratio**
- **Deflated Sharpe** (adjusted for multiple testing)
- Number of liquidations, partial fills, max leverage used
- Full cost breakdown (fees, spread, slippage, funding)

### Emit a portfolio trade plan

```bash
vpofa6 plan --portfolio --live
```

Scans every symbol in the default universe, scores the latest bar with the
deployed champion, builds candidate signals, runs them through the portfolio
risk manager (correlation haircut, gross/net caps, VaR cap, drawdown breakers),
and writes the approved plan to `vpofa6_plans/plan_YYYYMMDD_HHMM.csv`.

## Paper trading

```bash
vpofa6-paper --exchange binance --symbols BTC/USDT,ETH/USDT --timeframe 1h
```

Paper trading:
- Fetches live market data (no API keys needed)
- Computes features in real-time as new candles close
- Loads the deployed champion model (with safe_load_model)
- Generates signals on every bar close
- Runs each signal through the full RiskGuard
- Submits simulated orders to PaperBroker (with fees, spread, slippage, funding)
- Writes closed trades to the ledger with `source=paper`
- Emits audit events + updates metrics

The paper ledger is separate from the live ledger by the `source` column,
so reports can aggregate across both without double-counting.

## Testnet trading

```bash
# Set testnet API keys in .env
export VPOFA6_MODE=testnet
export VPOFA6_API_KEY=your-testnet-key
export VPOFA6_API_SECRET=your-testnet-secret

vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --testnet
```

Testnet mode uses the exchange's testnet sandbox:
- Real API keys (create them on the exchange's testnet site)
- Real order submission (against the testnet)
- No real money at risk
- Full risk guard + reconciliation + audit trail

This is the recommended final step before going live.

## Live trading

> ⚠️ **REAL MONEY AT RISK.** Read [live_trading.md](live_trading.md) before proceeding.

```bash
# 1. Configure .env
cp .env.example .env
# Edit .env:
#   VPOFA6_MODE=live
#   VPOFA6_CONFIRM_LIVE_TRADING=yes
#   VPOFA6_API_KEY=...  (TRADE-ONLY, NO WITHDRAWAL permission)
#   VPOFA6_API_SECRET=...
#   VPOFA6_MODEL_SIGNING_KEY=...  (random 32+ char string)

# 2. Start
vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --live
```

The system will:
1. Verify `VPOFA6_CONFIRM_LIVE_TRADING=yes` (refuse to start otherwise)
2. Verify API keys are present
3. Verify (where possible) that the API key lacks withdrawal permission
4. Load champion models (verifying checksums + signatures)
5. Start MarketState (live data streams)
6. Start OrderManager (idempotent order tracking)
7. Start Reconciler (60s cadence)
8. Enter the main loop:
   - Wait for next bar close
   - For each symbol: features → model → signal → risk → order
   - Update metrics + audit log

## Monitoring

```bash
# Human-readable monitor (refresh with `watch`)
vpofa6-monitor

# JSON output for dashboards
vpofa6-monitor --json --metrics --audit 50

# Show last 20 audit events
vpofa6-monitor --audit 20
```

The monitor shows:
- Deployed champion models (with age, IC, accuracy)
- Recent fills (last N)
- Realized stats per (symbol, timeframe)
- Drift / retrain status
- Live metrics (equity, exposure, PnL, drawdown)
- Recent audit events

## Emergency controls

```bash
# Flatten all open positions immediately
vpofa6 emergency-flatten --exchange binance

# Or via the live CLI
vpofa6-live --exchange binance --emergency-flatten

# Or set the kill switch env var (halts engine on next check)
export VPOFA6_KILL_SWITCH=yes
```

The kill switch:
- Flattens every open position via reduce-only market orders
- Halts the engine main loop
- Writes an audit event
- Sends a critical alert to all configured channels
- Requires manual reset (clear `VPOFA6_KILL_SWITCH` and restart)

## Jupyter examples

See `examples/`:
- `quickstart.ipynb` — end-to-end on synthetic data
- `backtest.ipynb` — backtesting with v7 metrics
- `portfolio_plan.ipynb` — multi-symbol portfolio planning
- `paper_trading.ipynb` — paper trading walkthrough

## Common pitfalls

### "not enough bars for feature warmup"
The feature pipeline needs at least 250 bars. Increase `--bars`.

### "no deployed champion"
No model has been trained yet. Run `vpofa6 train --symbol X --timeframe Y --live` first.

### "feature schema mismatch"
The live feature schema doesn't match the model's training schema. This
usually means the feature pipeline changed after training. Retrain the model.

### "stale data detected"
The market data stream hasn't updated in > 60s (default). Check:
- Internet connection
- Exchange status
- Rate limit (lower the polling frequency)

### "reconciliation mismatch"
The internal ledger disagrees with the exchange. The system halts trading.
Manually verify positions on the exchange UI, then call `reconciler.clear_halt()`
from a Python shell after resolving the discrepancy.
