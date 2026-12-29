# VPOFA Engine Communication Contract

Status: **accepted**, 27 December 2026. The accepted decisions are in
[ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) (ADR-001 to ADR-010).
The concrete fields, functions, endpoints and tables are in
[DATA_API_CONTRACTS.md](DATA_API_CONTRACTS.md).
Applies to: v4.4 codebase in `VPOFA v4.0/`.

This document is the agreement between the three engines and the shared Data
Engine. It fixes what each engine receives, what it sends, what it may decide,
and what it may never do. Implementation starts only after this contract is
accepted.

Simple terms used below:

- **schema**: the agreed list of fields in a message.
- **fail-closed**: when in doubt, do not trade.
- **idempotency key**: a unique ID that stops a repeated message from creating
  a second order.
- **champion**: the model that is active in production.
- **challenger**: a new candidate model.
- **purged walk-forward**: time-ordered train/test splits with a gap (embargo)
  between train end and test start, so nearby bars do not leak.
- **calibration**: predicted confidence matches real frequency.

---

## 1. Why this contract exists

The problems you listed are real, and they share one cause: the data, the ML
model, the strategy and the feedback step do not speak through one fixed
interface.

| Problem you listed | Where it lives | What this contract decides |
|---|---|---|
| One data path is missing: dashboard uses CCXT, `LiveInferenceEngine` uses Yahoo Finance | `ml_dashboard.py`, `ml_system.py` | **One shared Data Engine.** Every engine consumes the same `MarketSnapshot`. Yahoo Finance is not allowed in any runtime path. |
| ML does not learn market regimes; it mostly scores trade quality | `detect_regime` in `ml_pipeline.py`; `RefitEngine` in `ml_system.py` | **ML Engine output is only `RegimeContext`** (market condition and confidence). A trade-quality score is not part of the production path. |
| `RefitEngine` scales data before the time split; promotion needs only IC > 0 | `ml_system.py` | **Learning Engine rules:** all scaling, calibration and feature choice fit inside the training fold only. Promotion needs a full gate (section 7), never one metric. |
| `TradingSystem` runs a daily Yahoo cycle with `PaperTrader`; no live crypto execution loop | `ml_system.py` | **Trading Engine rules:** run on each closed bar from `MarketSnapshot`; orders go only through `execution_service.py` (paper or testnet). Live stays disabled. |

### Note on `ml_system.py`

`ml_system.py` (with `RefitEngine`, `TradingSystem`, `LiveInferenceEngine`,
`PaperTrader`) is **not in this workspace**. The current codebase contains
`ml_pipeline.py`, `regime_engine.py`, `strategy_engine.py`,
`research_engine.py`, `research_agent.py`, `exchange_gateway.py`,
`data_layer.py`, `execution_service.py` and `ml_dashboard.py`.

So there are two options for `ml_system.py`:

1. Retire it. Move any useful parts into the engines below. **Proposed.**
2. Keep it as a thin runtime wrapper that only calls the engines below.

Either way, its Yahoo data path, pre-split scaling and "IC > 0" promotion
condition must not be used.

---

## 2. Engine roles and authority

```
                 ┌──────────────────────────────┐
                 │          DATA ENGINE         │
                 │  data_layer.py               │
                 │  exchange_gateway.py (CCXT)  │
                 │  fetch_binance_data.py       │
                 └──────────────┬───────────────┘
                                │ MarketSnapshot (one per symbol/timeframe/bar)
                 ┌──────────────┴───────────────┐
                 ▼                              ▼
        ┌──────────────────┐          ┌──────────────────────┐
        │    ML ENGINE     │          │   TRADING ENGINE     │
        │ regime_engine.py │──Regime──▶ strategy_engine.py    │
        │                  │ Context  │ risk, cost, sizing   │
        └────────▲─────────┘          └──────────┬───────────┘
                 │                               │ TradeDecision
                 │                               ▼
                 │                    ┌──────────────────────┐
                 │                    │ EXECUTION SERVICE    │
                 │                    │ paper / testnet only │
                 │                    └──────────┬───────────┘
                 │                               │ TradeOutcome
                 │      ┌────────────────────────▼───────────┐
                 └──────│          LEARNING ENGINE           │
             Candidate  │ research_engine.py (offline now)   │
             Model      │ research_agent.py (offline now)    │
                        └──────────────────┬─────────────────┘
                                           │ PromotionRequest
                                           ▼
                        ┌────────────────────────────────────┐
                        │ HUMAN CONTROL (approvals, admin)   │
                        └────────────────────────────────────┘
```

| Engine | Owns | May read | May never do |
|---|---|---|---|
| **Data Engine** | Fetch, validate, version, store market data. | Public exchange data; frozen files. | Repair or fill bad data silently. Return an open candle as closed. |
| **ML Engine** | Market regime detection and confidence. | `MarketSnapshot`; its own model files. | Set entry, stop, target, size; read account balance to change its output; place orders; change rules. |
| **Trading Engine** | Strategy signals, cost check, risk limits, position size, entries/exits/stop/target. | `MarketSnapshot`, `RegimeContext`, its own risk state and rules. | Let confidence change size; change ML model; place orders itself. |
| **Execution Service** | Order lifecycle, protective orders, reconciliation, hard broker-side limits. | `TradeDecision`/order request; its own account state; exchange (testnet). | Accept live orders in this build. Increase a size beyond the request. |
| **Learning Engine** | Study outcomes, train challengers, compare, recommend. | Outcomes, decision journal, snapshots, experiments. | Promote a model itself; change production rules; enable live trading; place orders. |
| **Human (admin)** | Approve or reject promotions and sensitive actions. | All reports and approvals. | — |

**Hard rules**

1. **ML has no authority over money.** Regime only permits or blocks a
   direction. Entry, stop, target and size come only from the Trading
   Engine's own rules and risk config.
2. **Position size never scales with confidence.** `qty` depends only on
   equity, risk percent and stop distance.
3. **Trading rules and capital rules change only by a human-approved release.**
   The Learning Engine may propose; it cannot deploy.
4. **Live trading is off.** Enabling it needs a separate explicit human
   approval. This build does not implement it.
5. **Secrets stay in environment variables.** No key in files, messages or
   logs.

---

## 3. Common envelope (every message)

Every message between engines carries these fields, plus the fields in its
own section.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | `"1.0"` for this contract. |
| `message_id` | string | Unique ID of this message. |
| `created_at` | ISO-8601 UTC | When the message was made. |
| `symbol` | string | CCXT form, e.g. `"BTC/USDT"`. |
| `timeframe` | string | `"15m"`, `"1h"`, `"4h"`. |
| `as_of` | ISO-8601 UTC | Open time of the last closed bar used. |
| `mode` | `"backtest"`, `"paper"`, `"testnet"`, `"live"` | Live is blocked in this build. |

**Time rule.** One bar = one decision. A bar is usable only after its close
time (`open time + timeframe`). All features, regime values and decisions for
bar `t` use data up to bar `t` only. The earliest order is at the open of bar
`t+1`.

**Version chain.** Every downstream record keeps the upstream IDs:
`snapshot_id` and `data_version` -> `regime_id` and `model_version` ->
`decision_id` and `rules_version` -> `trade_id`/`order_id` -> `outcome_id`.
This chain is how the Learning Engine finds which model caused which result.

---

## 4. Message 1 — `MarketSnapshot` (Data Engine -> ML and Trading)

One snapshot per symbol and timeframe, produced at each bar close.

| Field | Type | Rule |
|---|---|---|
| `snapshot_id` | string | `<symbol>:<timeframe>:<as_of>:<data_version short>` |
| `exchange` | string | `"binance"` by default. |
| `source` | string | `"ccxt:<exchange>"` or `"frozen:<path>"`. |
| `bars` | table | Index = bar open time, UTC. Columns: `open, high, low, close, volume`, plus `taker_buy_volume` when available. Ascending, no duplicates. Closed bars only. |
| `data_version` | string | Content hash of the prepared bars plus symbol and timeframe (`dataset_version`). |
| `quality` | object | `ok` (bool), `errors` (list), `warnings` (list), counts (gaps, duplicates, invalid OHLC, stale bars, jumps, incomplete last bar). |
| `provenance` | object | Per order-flow field: `TRADE_DERIVED`, `OHLCV_PROXY` or `UNAVAILABLE`. |
| `fetched_at` | ISO-8601 UTC | Fetch time. |
| `bar_seconds` | integer | Timeframe length in seconds. |

**Rules**

- **One snapshot, all engines.** ML and Trading in the same cycle use the
  same `snapshot_id` and `data_version`. No engine fetches its own candles.
- **Closed bars only.** An open candle is flagged and removed before the
  snapshot is sent.
- **No silent repair.** Bad rows, gaps and duplicates are reported. They are
  never filled or changed without a recorded rule. Processed data is a
  separate stored copy from raw data.
- **Data quality fails closed.** If `quality.ok` is false, Trading sends no
  order for that bar. ML may return `UNCERTAIN` with the data reason.
- **Stale check.** If the last closed bar is older than one timeframe plus a
  small grace period, the snapshot is stale and Trading sends no order.
- **Same code for research and live.** Frozen files, backtests and live CCXT
  data go through `data_layer.prepare_ohlcv` and `validate_ohlcv`.

**Current state:** `exchange_gateway.fetch_validated_ohlcv` returns
`(prepared_df, DataQualityReport)`. `data_layer.dataset_version` makes the
hash. `prepare_ohlcv` adds provenance.
**Gap:** no `MarketSnapshot` envelope, no `snapshot_id`, no stale rule for
live cycles, and `ml_system.py` still uses a different source.

---

## 5. Message 2 — `RegimeContext` (ML Engine -> Trading Engine)

The **only** output of the ML Engine.

| Field | Type | Rule |
|---|---|---|
| `regime_id` | string | Unique ID for this detection. |
| `regime` | enum | `TRENDING_UP`, `TRENDING_DOWN`, `RANGING`, `HIGH_VOLATILITY`, `UNCERTAIN`. |
| `probabilities` | map enum -> float | Five values, each >= 0, sum = 1 (within 1e-6). |
| `confidence` | float | Highest probability, 0 to 1. |
| `uncertain` | bool | True when confidence is below the threshold or a required input is missing. |
| `reasons` | list of strings | Human-readable causes, e.g. "Confidence 0.41 is below 0.45: uncertain." |
| `previous_regime` | enum or null | Regime at the prior bar. |
| `transition` | bool | True when the regime changed. |
| `model_id` | string | For example `regime-lightgbm-2026-12-27`. |
| `model_type` | enum | `rule`, `lightgbm`, `hmm`. |
| `model_version` | string | Version set at training. |
| `artifact_sha256` | string | Hash of the model file. Empty for `rule`. |
| `trained_until` | ISO-8601 UTC or null | Last training bar. |
| `feature_set_version` | string | Version of the feature list. |
| `snapshot_id`, `data_version` | string | The snapshot this result came from. |
| `valid_until` | ISO-8601 UTC | Close time of bar `t+1`. After this, the context is stale. |

**Rules**

- **Causal only.** The result uses bars up to and including `as_of`. It uses
  the same feature code as training (`regime_engine.build_regime_features`).
- **Uncertain means no trade.** If `regime == "UNCERTAIN"` or `uncertain` is
  true, Trading sends NO_TRADE with that reason.
- **Missed or late message means no trade.** If Trading has no
  `RegimeContext`, or it is older than `valid_until`, Trading treats the
  regime as `UNCERTAIN`. It does not guess.
- **Probability is not size.** `confidence` appears in reasons and logs
  only. It is never a sizing input and never skips a risk limit.
- **The ML Engine does not see the account.** It does not read balance,
  positions or open orders. Its output for the same snapshot is always the
  same.
- **Direction policy belongs to Trading.** The map from regime to allowed
  directions (for example, TRENDING_UP allows LONG only) is a Trading rule
  config with its own version. ML only names the condition.
- **Confidence is trusted only after calibration.** A regime model may be
  used with permissions only after its confidence is calibrated on
  out-of-sample folds (section 7).

**Current state:** `regime_engine.RegimeResult` already has `regime`,
`probabilities`, `confidence`, `uncertain`, `reasons`, `previous_regime`,
`transition`. Rule, LightGBM and HMM detectors implement it.
**Gap:** `regime_id`, `as_of`, `valid_until`, model provenance fields,
`feature_set_version`, and a saved production regime model with a hash. The
production `min_confidence` threshold is not yet a stored config.

---

## 6. Message 3 — `TradeDecision` (Trading Engine -> Execution Service)

One decision per bar with a strategy signal. No trade is also recorded.

| Field | Type | Rule |
|---|---|---|
| `decision_id` | string | Unique. Doubles as the idempotency key for execution (`client_order_id`). |
| `bar_open_ts` | ISO-8601 UTC | Signal bar. In both the backtest and the paper runner, entry is at the next bar close (the price visible when that bar closes); the entry bar is not used for stop/target. |
| `symbol`, `side` | string, enum | `side`: `LONG`, `SHORT`, `NO_TRADE`. |
| `action` | enum | Same as `side`. |
| `entry` | float | Reference price at the signal bar close. |
| `stop` | float | From the strategy rule only. |
| `take_profit` | float | From the strategy rule only. |
| `qty` | float | Fixed-fractional size, zero for NO_TRADE. |
| `notional` | float | `qty * entry`. |
| `risk_amount` | float | `qty * |entry - stop|`. |
| `time_exit_bars` | integer | Max holding time in bars. |
| `regime_id` | string or null | Regime context used. |
| `regime`, `regime_confidence` | as in `RegimeContext` | Copied for the audit trail only. |
| `policy_version` | string | Version of the regime-permission map. |
| `rules_version` | string | Version of the strategy rule set. |
| `risk_config_version` | string | Version of the risk limits. |
| `cost_model` | object | Round-trip cost percent used for the reward/cost check. |
| `account` | object | Equity, balance, open positions, drawdown at decision time. |
| `reasons` | list of strings | One line per check: level, R:R, cost ratio, regime permission, risk limits, sizing. |
| `mode` | enum | `paper` or `testnet` only in this build. |
| `approval_id` | integer or null | Required for live. Not accepted while live is disabled. |

**Rules**

- **Rule order is fixed:** strategy signal -> cost check -> regime permission
  -> risk limits -> size. Any failed check gives NO_TRADE and keeps all
  reasons.
- **Size formula.** `qty = equity * risk_per_trade_pct / |entry - stop|`,
  capped by the exposure limit. Confidence is not an input.
- **No averaging down, no martingale.** The risk config forbids it.
- **Execution may reject or reduce. It may never enlarge.** Execution checks
  its own hard limits (max risk, max position, max open positions, daily
  loss, price deviation, rate limit, symbol allow-list).
- **Duplicate safety.** A repeated `decision_id` returns the first result and
  does not create a new order.
- **One open position per symbol** (configurable in risk limits, default 1).
  The runner also enforces an account-wide cap across all streams
  (`max_account_positions`, default 1) and a total account risk cap
  (`max_account_risk_pct`, default 2% of total capital).
- **Protective orders.** After a fill, the stop (and take-profit when
  supported) is placed and checked on every cycle, including after a
  restart. In testnet mode a trade row is closed only after the exchange
  confirms the protective order fill (or the reduce-only close fill); a
  candle high/low never closes a testnet row in the database.
- **Position events go back to Trading.** Fill, reject, close, stop hit,
  take-profit hit and kill switch must update the Trading Engine risk state
  (`RiskState`) and be visible in the decision journal.
- **Kill switch wins.** If the execution kill switch or account halt is on,
  new orders are rejected and Trading sees the halt.

**Current state:** `strategy_engine.TradeDecision` and `decide_trade` produce
the fields above, except `decision_id`, `bar_open_ts`, version strings and
`approval_id`. `execution_service` exposes `POST /orders` with
`client_order_id`, `qty` or `risk_fraction`, `source`, and its own
`RiskEngine` and kill switch.
**Gap:** no automated runner that produces one decision per closed bar; no
`decision_id` link stored in execution trades; no regime snapshot stored
with the order; no event channel back to a running Trading Engine.

---

## 7. Message 4 — `TradeOutcome` and `DecisionRecord` (Trading/Execution -> Learning Engine)

### 7.1 `TradeOutcome` (one per closed trade)

| Field | Type | Rule |
|---|---|---|
| `outcome_id`, `trade_id` | string | Unique IDs. |
| `decision_id` | string | Link to the decision that opened it. |
| `symbol`, `side`, `qty` | basic | From the filled order. |
| `entry_ts`, `entry_price`, `planned_entry` | UTC, float | Fill versus plan. |
| `exit_ts`, `exit_price`, `exit_reason` | UTC, float, enum | `stop`, `take_profit`, `time_exit`, `manual`, `kill_switch`, `risk_halt`. |
| `gross_pnl`, `fees`, `slippage_cost`, `funding`, `net_pnl` | float | All in quote currency. `net = gross - fees - funding`. |
| `r_multiple` | float | `net_pnl / risk_amount` at entry. |
| `holding_bars` | integer | Bars held. |
| `mae`, `mfe` | float or null | Worst and best unrealised excursion (optional). |
| `regime_id`, `regime`, `regime_confidence`, `probabilities` | snapshot at entry | Copied, not recomputed. |
| `snapshot_id`, `data_version` | string | Data used. |
| `model_id`, `model_version`, `rules_version`, `policy_version` | string | Versions in force. |
| `mode` | enum | `backtest`, `paper`, `testnet`. |
| `approval_id` | integer or null | Needed when live exists. |

### 7.2 `DecisionRecord` (decision journal, one per signal bar)

Every bar where the strategy rule found at least one candidate signal is
logged, including NO_TRADE decisions, with: `decision_id`, bar time, signal
level and direction, `RegimeContext` used, final action, failed check and
reason. **Why:** a filter can only be judged if we also see the trades it
blocked. Without this, a model that blocks all losing trades looks good and
the Learning Engine cannot tell.

### 7.3 Error separation rule

The Learning Engine must report two separate result groups:

1. **Model error (regime quality).** Did the regime label match what
   happened next? Use a future window to build the ex-post regime label for
   evaluation only (after the fact, offline). Measure accuracy, confusion,
   log-loss and calibration against the trailing label and against realized
   forward return and volatility. **Never use this future label as a live
   input.**
2. **Strategy error (rule quality).** For trades taken when the regime was
   correct: net PnL after costs, expectancy, R multiple, MAE/MFE. A stop-out
   in a correctly detected uptrend is a strategy result, not a model error.
3. **Execution error.** Difference between plan and fill (slippage in bps),
   rejects, late orders, downtime, missing protective orders, and any
   planned trade that was not opened.

A losing trade never relabels the regime by itself. The regime training
labels stay defined in advance (section 7 of `STRATEGY_SPEC.md` and
`regime_engine.label_regime`), so the model does not learn to predict its
own strategy's losses.

**Current state:** `execution_service` trades table stores open/close
prices, PnL, fee, exit reason, mode, order IDs and `client_order_id`.
Backtest trade logs store regime, reasons, fees, funding and equity.
**Gap:** no `decision_id`/regime snapshot/funding/`r_multiple` in execution
trades; no decision journal; no attribution fields; `client_order_id` is the
only link.

---

## 8. Message 5 — `CandidateModel` and `PromotionRequest` (Learning Engine -> Human -> ML Engine)

The Learning Engine trains and compares candidates on its own. It sends a
`PromotionRequest`; a human decides. Nothing becomes champion without an
approval record in the `approvals` table.

### 8.1 `PromotionRequest` fields

`request_id`, `candidate_id`, `created_at`, `requested_by` (engine user),
model type, feature set version, hyperparameters, `data_version` list,
training window, validation scheme (fold count, train/test sizes, embargo),
metrics table, comparison table (candidate vs champion vs rule baseline),
calibration table, per-symbol and per-timeframe results, paper-trading
comparison, known risks, proposed activation time, rollback target,
`status` (`draft`, `validated`, `awaiting_approval`, `approved`, `rejected`,
`active`, `rolled_back`), `approval_id`.

### 8.2 Promotion gate (all conditions required)

| Gate | Condition | Why |
|---|---|---|
| **G1 Reproducible** | Data version, code/config hash, seed and feature list are recorded. The same inputs give the same model hash. | Results must be repeatable. |
| **G2 No leakage** | Scaling, imputation, calibration and feature selection are fit on the training fold only. Splits are purged walk-forward with embargo. The final holdout is used once. HMM filtering is causal. | Direct fix for the `RefitEngine` scaling-before-split bug. A scaler fit on all data carries future distribution into training. That alone can make a useless model look good. |
| **G3 Beats baselines out of sample** | On identical data and folds, the candidate beats the rule baseline (and the champion when comparable) on regime quality: macro-F1 higher with a 95% block-bootstrap interval above zero, and log-loss lower with the interval below zero. | "IC > 0" is one number on one sample. It does not prove a better model. |
| **G3b Calibration** | ECE is at most **0.05** (absolute cap), and at most **0.02** above the current model's ECE (relative cap). ECE = expected calibration error from the reliability bins. | A fixed 0.02 absolute cap is too tight. It depends on sample size and bin method. |
| **G4 Stable** | The gain is not from one fold, one regime class or one symbol/timeframe. Share of non-UNCERTAIN bars stays within the agreed range. | A model that says UNCERTAIN 99% of the time has no value. |
| **G5 Paper-trading evidence** | At least **4 weeks** of paper trading, at least **30 closed trades in each stream** and at least **100 closed trades in total** across the four streams (BTC/USDT 1h, 4h; ETH/USDT 1h, 4h). If the trade minimums are not met after 4 weeks, extend the paper run. 30 total trades may start an initial evaluation, but they are not enough for promotion. | Out-of-sample accuracy is still not trading evidence. Per-stream minimums stop one busy stream from hiding a weak stream. |
| **G5b Shadow evidence** | The candidate ran in Shadow Mode (next to the champion arm, same forward bars, same rule, capital, risk config and costs, no orders) with at least 100 closed challenger shadow trades and at least 30 closed champion-arm shadow trades, and the challenger has higher net PnL and higher expectancy per trade after costs. | Regime accuracy is not trading evidence. The challenger must prove a forward, after-cost trading edge on the same bars as the champion. If the regime filter adds no value over the baseline, the evidence shows it. |
| **G6 Human approval** | `deploy_production_model` approval is approved by a human admin. The activation is a separate step that writes the active model ID and keeps the old artifact for rollback. | The model must not promote itself. |
| **G7 Live is separate** | `enable_live_trading` is a separate approval and is not available in this build. | Capital safety. |

### 8.3 Learning Engine autonomy

**May do without approval:** fetch and validate data, build features, train
candidates inside the fold pipeline, run backtests and experiments from the
approved templates, run paper comparisons, write reports, create a
`PromotionRequest` in `awaiting_approval`.

**Must stop and ask:** anything in `SENSITIVE_ACTIONS`:
`change_production_rules`, `deploy_production_model`,
`connect_trading_account`, `enable_live_trading`, `place_real_money_order`.
The agent creates a pending approval and refuses the action. Its retraining
schedule never touches the active model file.

**Accepted defaults (ADR-006 to ADR-009):** 5 walk-forward folds with a
10-bar embargo; four paper streams (BTC/USDT 1h, BTC/USDT 4h, ETH/USDT 1h,
ETH/USDT 4h); paper run at least 4 weeks; promotion needs 30 closed trades
in each stream and 100 in total; initial evaluation may start at 30 closed
trades in total; ECE at most 0.05 and at most 0.02 above the current model;
approver role is admin (owner account or role `admin`).

**Current state (v4.6):** `storage` has `approvals`, `request_approval` /
`decide_approval`, the model registry (`candidate|shadow|champion|retired`),
`learning_runs`, `promotion_requests`, `shadow_trades` and
`equity_snapshots`; `learning_jobs.py` trains a challenger with purged
walk-forward, applies the gates, creates an approval request only when all
gates pass, and needs an admin for `shadow` and `activate`. A systemd timer
(`deploy/vpofa-learning.timer`) schedules one training run per week. The
Trading Runner reloads a new champion and a new shadow model, records the
champion arm and the challenger arm on the same forward bars without orders
(Shadow Mode), and writes one paper equity snapshot per cycle.
**Remaining gap:** a challenger model's forward shadow evidence and the
4-week paper minimum take months to collect; a full 24/7 CCXT paper run and
a real testnet session were not executed in this environment.

---

## 9. Failure modes and required behavior

| Event | Data Engine | ML Engine | Trading Engine | Execution Service |
|---|---|---|---|---|
| Data invalid or source down | `quality.ok = false`, errors listed | `UNCERTAIN` with reason | NO_TRADE | No new order |
| Data stale (older than one bar + grace) | Flag stale | `UNCERTAIN` with reason | NO_TRADE | No new order |
| Regime missing or expired | — | — | Treat as UNCERTAIN, NO_TRADE | No new order |
| Model file missing or hash mismatch | — | Fail closed: no `RegimeContext` | NO_TRADE | No new order |
| Cost or reward check fails | — | — | NO_TRADE, reason logged | — |
| Risk limit hit | — | — | NO_TRADE, reason logged | Reject |
| Duplicate `decision_id` | — | — | — | Return first order; no duplicate |
| Exchange error on order | — | — | Mark order unknown; no retry with new ID | Retry with the same ID; reconcile |
| Service restart | — | Reload active model by version | Rebuild risk state from outcomes | Reconcile open orders and positions; place missing protective orders |
| Kill switch or halt | — | — | Halt new entries; `RiskState.halted` | Close all if requested; reject new orders |
| Clock or timezone mismatch | UTC only; reject non-UTC index | — | Compare `as_of` with bar close | Use UTC for all times |

The default in every unclear case is **NO_TRADE** and a logged reason.

---

## 10. Proposed build order (after this contract is agreed)

1. **Shared Data Engine first.** Add the `MarketSnapshot` envelope and one
   access function (CCXT or frozen file) used by ML, Trading, dashboard and
   Learning. Remove all Yahoo Finance use. Decide the fate of `ml_system.py`.
2. **Regime engine becomes the ML Engine.** Wrap `RegimeResult` in
   `RegimeContext` (provenance, IDs, `valid_until`). Save the active regime
   model with a hash and version. Stored regime snapshots per bar.
3. **24/7 Trading runner.** A scheduler on bar close (not a daily job):
   Data -> ML -> Trading -> Execution. Add `decision_id`, decision journal
   and position events back to the Trading state. Paper first.
4. **Feedback loop.** Add outcome fields, `r_multiple`, funding, regime
   snapshot and execution error. Build model-error and strategy-error
   reports.
5. **Learning Engine.** Scheduled challenger training with the fold-safe
   pipeline, champion/challenger comparison, side-by-side paper test and a
   `PromotionRequest` with human approval and rollback.
6. **Testnet, then live only with separate approval.** Live remains disabled
   in this build.

---

## 11. Accepted decisions (27 December 2026)

1. **`ml_system.py`**: retire it gradually. Keep a compatibility wrapper
   only (ADR-001).
2. **Runtime shape**: separate Trading Runner process, independent
   Execution Service, scheduled Learning Jobs outside the trading loop
   (ADR-002 to ADR-004).
3. **Promotion defaults**: see section 8.3 and ADR-007 to ADR-009.
4. **Approver role**: admin only (owner account or role `admin`) (ADR-005).
5. **First paper run**: four streams, one account-wide position cap
   (`max_account_positions=1`), no live orders (ADR-006).
6. **Shadow Mode** for one challenger at a time, no orders (ADR-011).
7. **Paper equity snapshot** after every runner cycle (ADR-012).

Implementation follows [DATA_API_CONTRACTS.md](DATA_API_CONTRACTS.md).
