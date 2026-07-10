# Risk Management Reference

vpofa6 v7 enforces risk at multiple layers. This document describes every
risk control, its rationale, and how to configure it.

## Risk philosophy

1. **Default to safety.** The default mode is `research`. Live requires
   explicit confirmation.
2. **No order bypasses the risk guard.** Every order — paper or live —
   passes through `RiskGuard.check_order()`.
3. **Fail closed.** When in doubt, reject. When data is stale, invalidate signals.
4. **Conservative sizing.** Kelly is fractional (0.25–0.75), capped at
   `max_risk_per_trade`.
5. **Layered defenses.** Mode gate → API permissions → pre-trade checks →
   reconciliation → kill switch. Each layer must pass.
6. **Audit everything.** Every decision is logged with reasons.

## Risk limits (configurable via env vars)

| Env var                                | Default  | Description                                    |
|----------------------------------------|----------|------------------------------------------------|
| `VPOFA6_MAX_RISK_PER_TRADE`            | 0.01     | Max fraction of equity risked per trade (1%)   |
| `VPOFA6_MAX_GROSS_EXPOSURE`            | 2.0      | Max sum(|position|) / equity (200%)            |
| `VPOFA6_MAX_NET_BIAS`                  | 0.80     | Max |longs - shorts| / gross                  |
| `VPOFA6_MAX_VAR_95`                    | 0.03     | Max 1-day 95% historical VaR as equity fraction|
| `VPOFA6_DAILY_LOSS_LIMIT`              | 0.02     | Daily realized loss → halt (2%)                |
| `VPOFA6_WEEKLY_LOSS_LIMIT`             | 0.05     | Weekly realized loss → halt (5%)               |
| `VPOFA6_TRAILING_30D_DRAWDOWN_LIMIT`   | 0.10     | Trailing 30d drawdown → halt (10%)             |
| `VPOFA6_MAX_OPEN_POSITIONS`            | 10       | Max simultaneous open positions                |
| `VPOFA6_MAX_ORDER_NOTIONAL`            | 50,000   | Max notional per order (USD)                   |
| `VPOFA6_MAX_LEVERAGE`                  | 3.0      | Max position size as fraction of equity        |
| `VPOFA6_MAX_SPREAD`                    | 0.001    | Max acceptable spread (10 bps)                 |
| `VPOFA6_MAX_SLIPPAGE`                  | 0.002    | Max acceptable estimated slippage (20 bps)     |
| `VPOFA6_PER_SYMBOL_EXPOSURE_CAP`       | 0.30     | Max exposure per single symbol (30%)           |
| `VPOFA6_PER_CATEGORY_EXPOSURE_CAP`     | 0.60     | Max exposure per category (major/l1/defi/...)  |
| `VPOFA6_STALE_DATA_SECONDS`            | 60       | Signal invalidation threshold (60s)            |
| `VPOFA6_STALE_MODEL_HOURS`             | 168      | Model age threshold (7 days)                   |

## Pre-trade risk checks (Layer 3)

`RiskGuard.check_order()` runs every one of these checks. ANY failure
rejects the order. The order is then logged to the audit trail with the
specific reasons.

1. **Kill switch not active** — `VPOFA6_KILL_SWITCH=no` AND account.kill_switch_active=False
2. **Daily drawdown breaker** — realized_pnl_today > -daily_loss_limit
3. **Weekly drawdown breaker** — realized_pnl_this_week > -weekly_loss_limit
4. **Trailing 30d drawdown breaker** — current_drawdown < trailing_30d_drawdown_limit
5. **Symbol is valid** — exists in UNIVERSE
6. **Symbol is enabled** — not flagged disabled (e.g. BNB/USDT)
7. **Position size valid** — > 0 and <= max_risk_per_trade
8. **Gross exposure cap** — post-order gross <= max_gross_exposure
9. **Net bias cap** — post-order |net|/gross <= max_net_bias
10. **Per-symbol exposure cap** — post-order symbol exposure <= per_symbol_exposure_cap
11. **Per-category exposure cap** — post-order category exposure <= per_category_exposure_cap
12. **Max open positions** — post-order count <= max_open_positions
13. **Max order notional** — order_notional <= max_order_notional
14. **Max leverage** — size_frac <= max_leverage
15. **Spread not excessive** — ticker.spread_frac <= max_spread
16. **Slippage estimate not excessive** — estimated slippage <= max_slippage
17. **Volatility halt not active** — account.volatility_halt_active == False
18. **Data freshness valid** — candle age <= stale_data_seconds AND market_healthy
19. **Model freshness valid** — model age <= stale_model_hours
20. **Model schema matches** — live feature schema == training schema
21. **Exchange not in maintenance** — account.exchange_in_maintenance == False

## Regime-conditioned Kelly sizing

Position sizing uses a regime-aware fractional Kelly:

| Regime        | Kelly fraction | Rationale                                |
|---------------|----------------|------------------------------------------|
| VOLATILE      | 0.25           | Cut size — vol is high, edges degrade    |
| RANGING       | 0.50           | Standard half-Kelly                      |
| TRENDING_UP   | 0.75           | Trend is your friend — size up           |
| TRENDING_DOWN | 0.75           | (Symmetric for shorts)                   |
| UNKNOWN       | 0.25           | Conservative when regime unclear         |

The Kelly fraction is applied to the realized-payoff Kelly formula
(`f* = p - (1-p)/b`) using realized win-rate and payoff ratio from the
ledger. The result is then hard-capped at `max_risk_per_trade`.

## Source-aware drawdown aggregation (v7 NEW)

In live mode, only `source=live` fills count toward the drawdown breakers.
In paper mode, only `source=paper` fills count. This prevents:
- A paper-trade drawdown from halting live trading
- A live-trade drawdown from halting paper trading (during testing)
- Backtest fills from affecting either

## Manual kill switch

Set `VPOFA6_KILL_SWITCH=yes` to immediately:
1. Halt the engine main loop
2. Flatten all open positions (via reduce-only market orders)
3. Write `kill_switch_activated` to the audit log
4. Send a critical alert to all configured channels

Clear with `VPOFA6_KILL_SWITCH=no` and restart the engine.

## Automatic kill switch triggers

The engine auto-activates the kill switch on:
- Reconciliation mismatch (internal ledger disagrees with exchange)
- Trailing 30d drawdown limit hit
- Daily loss limit hit
- Weekly loss limit hit

## Emergency flatten

`vpofa6 emergency-flatten --exchange binance` flattens every open position
and exits. This is the panic button — use it when you spot something wrong
and want out immediately.

## Portfolio-level risk (existing from v6.1)

The portfolio risk manager (`portfolio.py`) applies these gates to a set of
candidate signals before any individual risk check:

1. **Drawdown breakers** — refuse the entire plan if tripped
2. **Correlation haircut** — if avg pairwise |corr| > 0.50, shrink all sizes proportionally
3. **Gross exposure cap** — trim all sizes proportionally if sum > max_gross_exposure
4. **Net bias cap** — trim the larger side if |net|/gross > max_net_bias
5. **VaR cap** — trim all sizes proportionally if 1-day historical VaR > max_var_95

Sizes are NEVER increased — only ever trimmed or refused.

## Risk metrics reported

The monitor reports these metrics in real-time:
- `vpofa6_equity_usd` — current account equity
- `vpofa6_open_exposure_frac` — gross exposure / equity
- `vpofa6_net_bias` — (longs - shorts) / gross
- `vpofa6_daily_pnl_frac` — today's realized PnL / equity
- `vpofa6_drawdown_pct` — current drawdown from peak
- `vpofa6_open_positions` — number of open positions
- `vpofa6_unhealthy_symbols` — symbols with stale market data
- `vpofa6_kill_switch_active` — 1 if kill switch is active
- `vpofa6_signals_rejected_total` — cumulative rejected signals
- `vpofa6_signals_approved_total` — cumulative approved signals
- `vpofa6_orders_submitted_total` — cumulative submitted orders
- `vpofa6_orders_filled_total` — cumulative filled orders
- `vpofa6_orders_rejected_total` — cumulative rejected orders
- `vpofa6_stale_data_events_total` — cumulative stale-data events
- `vpofa6_exchange_errors_total` — cumulative exchange errors
- `vpofa6_reconciliation_mismatches_total` — cumulative reconciliation mismatches
- `vpofa6_order_latency_seconds` — submit → accept latency histogram

## Backtesting risk realism (v7 NEW)

The v7 backtester adds:
- **Next-bar execution** — signals at bar i execute at bar i+1's open, not i's close
- **Size-dependent slippage** — `slip = k * ATR * sqrt(notional / ADV)`
- **TP slippage** — take-profits fill at or better (limit order behavior)
- **Partial fill simulation** — configurable probability
- **Liquidation engine** — leveraged positions that breach maintenance margin are liquidated
- **Historical funding integration** — actual funding rates over each hold period
- **Maker/taker execution modes** — maker uses limit orders with rebates

These make backtests more conservative and closer to live performance.

## Deflated Sharpe Ratio (v7 NEW)

The Deflated Sharpe Ratio (Bailey & López de Prado, 2014) adjusts the
Sharpe for multiple-testing bias. If you tested N strategy variants and
picked the best, the DSR tells you whether the best Sharpe is statistically
significant or just the result of trying many things.

```python
from vpofa6.backtest_v7 import deflated_sharpe_ratio
dsr = deflated_sharpe_ratio(sharpe=2.0, n_trials=10, n_returns=500)
```

A DSR > 0 suggests skill; DSR < 0 suggests the Sharpe is explained by
multiple testing.
