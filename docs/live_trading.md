# Live Trading Guide

> ⚠️ **READ THIS ENTIRE DOCUMENT BEFORE GOING LIVE.**
> Real money is at risk. Mistakes cannot be undone.

## Pre-flight checklist

Before going live, complete EVERY item on this checklist:

### Setup
- [ ] Read [SECURITY.md](../SECURITY.md) end-to-end
- [ ] Read [risk_management.md](risk_management.md) end-to-end
- [ ] Install vpofa6 in a clean environment
- [ ] Copy `.env.example` to `.env` and configure
- [ ] Test the install: `pytest tests/ -v`
- [ ] Smoke test: `vpofa6 --help`, `vpofa6-monitor --help`

### Training
- [ ] Train a champion model on at least 3000 bars of live data per symbol
- [ ] Verify the model's IC > 0.04 (RISK.min_abs_ic)
- [ ] Verify the model card looks reasonable (top features, fold metrics)
- [ ] Verify the model's manifest verifies: `python -c "from vpofa6.security.model_loader import safe_load_model; safe_load_model('vpofa6_models/champion_BTC_USDT_1h.joblib')"`

### Backtesting
- [ ] Run a v7 backtest for every symbol you plan to trade
- [ ] Verify positive expectancy after costs
- [ ] Verify max drawdown is acceptable
- [ ] Verify Deflated Sharpe > 0 (skill, not luck)
- [ ] Test with the leverage you plan to use live

### Paper trading
- [ ] Run paper trading for at least 1 week per symbol
- [ ] Verify the engine doesn't crash on exchange disconnects
- [ ] Verify risk gates fire correctly (intentionally trigger each one)
- [ ] Verify the audit log captures every event
- [ ] Verify alerts fire to your configured channels

### Testnet
- [ ] Create testnet API keys on the exchange
- [ ] Run testnet trading for at least 3 days per symbol
- [ ] Verify orders actually execute on the testnet
- [ ] Verify reconciliation passes (no false mismatches)
- [ ] Verify emergency flatten works

### Exchange setup
- [ ] Create LIVE API keys with **TRADE-ONLY** permission
- [ ] Verify the keys have **NO WITHDRAWAL** permission (check the exchange UI)
- [ ] Set IP whitelist if the exchange supports it
- [ ] Set subaccount if available (recommended — isolates trading capital)

### Alerting
- [ ] Configure at least one alert channel (Telegram recommended)
- [ ] Send a test alert: `python -c "import asyncio; from vpofa6.alerts import dispatch_alert, alert_kill_switch; asyncio.run(dispatch_alert(alert_kill_switch('test')))"`
- [ ] Verify the alert arrives

### Risk limits
- [ ] Set `VPOFA6_MAX_RISK_PER_TRADE` to a value you can stomach losing per trade
- [ ] Set `VPOFA6_DAILY_LOSS_LIMIT` to a value that would make you stop for the day
- [ ] Set `VPOFA6_TRAILING_30D_DRAWDOWN_LIMIT` to your maximum acceptable drawdown
- [ ] Set `VPOFA6_MAX_GROSS_EXPOSURE` to your maximum acceptable leverage
- [ ] Set `VPOFA6_KILL_SWITCH=no` (default — should be off)

### Operational
- [ ] Set up monitoring (Grafana / Prometheus if possible)
- [ ] Set up log aggregation (ELK / Loki / Splunk)
- [ ] Document your recovery procedure if the system crashes
- [ ] Document your escalation procedure if something looks wrong
- [ ] Have a phone with alert channel installed for critical alerts

## Going live

Once every checkbox is ticked:

### 1. Set the env vars

Edit `.env`:
```ini
VPOFA6_MODE=live
VPOFA6_CONFIRM_LIVE_TRADING=yes
VPOFA6_API_KEY=your-trade-only-key
VPOFA6_API_SECRET=your-secret
VPOFA6_MODEL_SIGNING_KEY=your-signing-key
```

### 2. Start small

```bash
# Start with ONE symbol and SMALL size
vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --live
```

Set `VPOFA6_MAX_RISK_PER_TRADE=0.001` (0.1%) for the first day. You can
increase it later once you've verified everything works.

### 3. Watch the first hour

- [ ] Engine starts without errors
- [ ] Market data is fresh (no stale-data alerts)
- [ ] No reconciliation mismatches
- [ ] First signal is generated and risk-checked
- [ ] First order (if any) is submitted and filled
- [ ] Audit log captures every event
- [ ] Metrics update correctly

### 4. Daily review

Every day:
- [ ] Review the audit log for any unexpected events
- [ ] Review realized PnL vs expectations
- [ ] Verify reconciliation never flagged a mismatch
- [ ] Verify the kill switch was never auto-triggered
- [ ] Check for any "stale_data_detected" or "model_drift_detected" events

## What can go wrong

### Exchange disconnect
**Symptoms**: `exchange_disconnect` audit events, alert fires.
**Impact**: Engine can't submit/cancel orders. Existing positions remain open.
**Action**: Wait for reconnect. If reconnect fails after 5 minutes, manually
flatten via the exchange UI.

### Reconciliation mismatch
**Symptoms**: `position_mismatch` audit event, alert fires, trading halts.
**Impact**: New orders blocked. Existing positions remain open.
**Action**:
1. Check the exchange UI for actual positions
2. Compare to the engine's reported positions
3. If the engine is wrong: investigate why (lost fill notification? bug?)
4. If the exchange is wrong: investigate (manual trade? liquidation?)
5. Resolve the discrepancy
6. Call `reconciler.clear_halt()` from a Python shell
7. Restart the engine

### Model drift
**Symptoms**: `model_drift_detected` audit event, alert fires.
**Impact**: New entries may be of lower quality (but not blocked by default).
**Action**:
1. Verify the drift is real (not a false positive from Bonferroni threshold)
2. Retrain the model: `vpofa6 train --symbol X --timeframe Y --live`
3. Verify the new model promotes over the old one
4. If the new model is worse, keep the old one (champion/challenger handles this)

### Stale data
**Symptoms**: `stale_data_detected` audit events.
**Impact**: Signals invalidated until fresh data arrives. No new orders.
**Action**: Check exchange status, internet connection, rate limits.

### Kill switch triggered
**Symptoms**: `kill_switch_activated` audit event, critical alert, positions flattened.
**Impact**: All trading halted. Positions closed.
**Action**:
1. Investigate the trigger reason (drawdown breaker? reconciliation? manual?)
2. Address the root cause
3. Clear the kill switch: `export VPOFA6_KILL_SWITCH=no`
4. Review the audit log to confirm positions were actually flattened
5. Restart the engine only when confident

## Emergency procedures

### "I need to stop trading NOW"
```bash
vpofa6 emergency-flatten --exchange binance
```
This flattens all positions and exits. Use this when you spot something wrong.

### "The engine crashed but positions are still open"
1. Don't panic. Positions are still managed by the exchange.
2. Check the exchange UI for actual positions.
3. If you want to flatten manually, use the exchange UI or:
   ```bash
   vpofa6 emergency-flatten --exchange binance --live
   ```
4. Investigate the crash (check `vpofa6_logs/audit_YYYYMMDD.jsonl`)
5. Fix the bug, restart only when ready.

### "I think I found a bug in the risk guard"
1. Set `VPOFA6_KILL_SWITCH=yes` immediately.
2. Flatten manually.
3. Open a GitHub issue with the audit log snippet.
4. DO NOT restart until the bug is fixed and reviewed.

## What NOT to do

- **DO NOT** set `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes` in production.
- **DO NOT** create API keys with withdrawal permission.
- **DO NOT** increase risk limits without a backtest verifying it's safe.
- **DO NOT** ignore reconciliation mismatches.
- **DO NOT** restart the engine immediately after a crash without investigating.
- **DO NOT** run live trading on a machine you don't control.
- **DO NOT** share your `.env` file or API keys.
- **DO NOT** modify the risk guard to bypass checks you don't understand.

## How to lose money (avoid these)

1. **Going live without paper trading first** — the engine has bugs you'll only find in production.
2. **Setting risk limits too high** — Kelly is aggressive; use fractional.
3. **Ignoring drift alerts** — a stale model will lose money silently.
4. **Not configuring alerts** — you won't know something's wrong until you check.
5. **Running on a flaky network** — disconnects during volatile periods are costly.
6. **Trusting backtests blindly** — past performance ≠ future results.
7. **Over-leveraging** — liquidations wipe accounts.
8. **Not having a kill plan** — when do you stop? Decide BEFORE starting.
