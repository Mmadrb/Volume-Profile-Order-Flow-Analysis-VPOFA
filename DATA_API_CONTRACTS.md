# VPOFA Data and API Contracts (v1.0)

Status: accepted 27 December 2026. See [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md)
and [ENGINE_CONTRACT.md](ENGINE_CONTRACT.md).

This file is the build contract. It names every module, function, message,
HTTP endpoint and database table that joins the engines.

**Simple terms**
- `MarketSnapshot`: one validated set of closed candles for one stream.
- `RegimeContext`: the market condition result from the ML Engine.
- `stream`: one symbol + timeframe pair, ID like `BTC/USDT:1h`.
- `pending order`: an approved decision that waits for the next bar close.
- `champion`: the model in use. `challenger`: a candidate model.
- ECE: expected calibration error (predicted confidence vs real accuracy).

---

## 1. Build map

| Process | File | Job |
|---|---|---|
| Data (library) | `engine_contracts.py`, `data_layer.py`, `exchange_gateway.py` | Make `MarketSnapshot` from CCXT or local files. |
| ML (library) | `ml_engine.py`, `regime_engine.py` | Make `RegimeContext`. Load/save regime models. |
| Trading Runner (process) | `trading_runner.py` | One cycle per closed bar: data -> ML -> rule -> decision -> Execution Service -> outcomes. |
| Execution Service (process) | `execution_service.py` | Paper/testnet orders, protective stops, trade state, hard limits. |
| Learning Jobs (process) | `learning_jobs.py` | Paper evidence, challenger training, promotion gates, requests. |
| Storage (library) | `storage.py` | Registry tables for regimes, decisions, outcomes, models, learning runs, promotions. |
| Dashboard | `ml_dashboard.py` | Show results, wait for admin approval. |
| Legacy wrapper | `ml_system.py` | Old names forward to the modules above. Deprecated. |

Message flow and the version chain:

```
MarketSnapshot --snapshot_id, data_version-->
  RegimeContext --regime_id, model_id/model_version-->
    TradeDecision --decision_id-->
      Execution trade (client_order_id = decision_id, trade_id)-->
        TradeOutcome --outcome_id, trade_id, decision_id-->
          learning_runs / promotion_requests / approvals
```

---

## 2. Constants and shared helpers (`engine_contracts.py`)

| Name | Value | Use |
|---|---|---|
| `SCHEMA_VERSION` | `"1.0"` | Envelope version. |
| `RULES_VERSION` | `"vp-rules-v1"` | Strategy rule set version. |
| `POLICY_VERSION` | `"regime-permissions-v1"` | Regime permission map version. |
| `RISK_CONFIG_VERSION` | `"risk-v1"` | Default risk limits version. |
| `FEATURE_SET_VERSION` | `"regime-features-v1"` | Regime feature list version. |
| `PAPER_STREAMS` | 4 entries: `BTC/USDT` 1h, 4h; `ETH/USDT` 1h, 4h | First paper run. |
| `is_admin_role(role)` | True for `admin` and `owner` | Promotion approval. |
| `stream_of(symbol, timeframe)` | `"BTC/USDT:1h"` | Stream ID. |

Literal model IDs: `regime-rule-v1` (type `rule`, version `1.0`) is the
default champion when no model was promoted. Primitive rule detector:
`RuleRegimeDetector(min_confidence=0.45)`.

Time rule: `as_of` is the **open time** of the last closed bar, UTC. The
bar closes at `as_of + bar_seconds`. A `RegimeContext` for that bar is
valid until `as_of + 2 * bar_seconds` (the close of the next bar).

---

## 3. Data contract

### 3.1 `MarketSnapshot` (`engine_contracts.py`)

| Field | Type | Rule |
|---|---|---|
| `snapshot_id` | string | `<symbol>:<timeframe>:<as_of ISO>:<hash12>` |
| `symbol` | string | CCXT form, e.g. `BTC/USDT`. |
| `timeframe` | string | `15m`, `1h`, `4h`. |
| `exchange` | string | `binance`. |
| `source` | string | `ccxt:binance`, `frozen:<file>`, `processed:<file>`. |
| `as_of` | pandas Timestamp UTC | Open time of the last closed bar. |
| `fetched_at` | string ISO UTC | Build time. |
| `bars` | DataFrame | Prepared bars: open/high/low/close/volume + derived columns. Closed bars only, ascending, UTC index. |
| `data_version` | string | `dataset_version(bars, timeframe, symbol)` (SHA-256 based). |
| `quality` | dict | Output of `DataQualityReport.to_dict()` plus `prepared_rows`. |
| `provenance` | dict | Order-flow provenance labels. |
| `bar_seconds` | int | 60 x timeframe minutes. |

Methods: `ok` (True when `quality["ok"]` and bars not empty),
`is_stale(now=None, grace_seconds=60)` (True when now is later than
`as_of + 2 * bar_seconds + grace`), `to_dict(include_bars=False)`.

### 3.2 Function: `fetch_market_snapshot`

```python
fetch_market_snapshot(symbol, timeframe, *, source="auto", limit=600,
                      frozen_dir=None, processed_dir=None, gateway=None, now=None)
    -> MarketSnapshot
```

- `source="processed"`: load prepared CSV from the processed folder.
- `source="frozen"`: load raw frozen CSV (`open_time` in ms), validate, trim
  an incomplete last bar, prepare.
- `source="ccxt"`: read-only CCXT OHLCV through `ExchangeGateway`, validate,
  trim the open candle, prepare.
- `source="auto"`: processed if present, else frozen if present, else ccxt.
- Default folders: `data/processed/binance/` and `data/binance/frozen/um/`.
- Invalid data returns `snapshot.ok == False` with errors. It does not raise
  and does not repair the data.
- `make_snapshot_fetcher(source, ...)` returns `fetch(symbol, timeframe)`.

---

## 4. ML contract

### 4.1 `RegimeContext` (`engine_contracts.py`)

| Field | Type | Rule |
|---|---|---|
| `schema_version` | string | `"1.0"`. |
| `regime_id` | string | `reg_<stream>_<as_of compact>_<hash8>`. |
| `symbol`, `timeframe` | string | From the snapshot. |
| `as_of`, `valid_until` | string ISO UTC | `as_of + 2 * bar_seconds`. |
| `regime` | enum | 5 regimes; `UNCERTAIN` blocks trades. |
| `probabilities` | map enum -> float | 5 values, sum 1. |
| `confidence` | float | Highest probability. |
| `uncertain` | bool | Below threshold or missing input. |
| `reasons` | list of strings | Plain explanations. |
| `previous_regime`, `transition` | enum/null, bool | From the last stored context of the stream. |
| `model_id`, `model_type`, `model_version` | string | For example `regime-rule-v1`, `rule`, `1.0`. |
| `artifact_sha256` | string | Model file hash (empty for rule). |
| `trained_until` | string or null | Last training bar. |
| `feature_set_version` | string | `regime-features-v1`. |
| `snapshot_id`, `data_version` | string | Upstream IDs. |

Methods: `to_dict()`, `from_dict(d)`, `is_expired(now=None)`,
`is_valid(now=None)` (`not is_expired and regime != "UNCERTAIN" and not uncertain`).

### 4.2 Functions (`ml_engine.py`)

```python
detect_regime(snapshot, detector=None, model_meta=None, *, previous_regime=None,
              min_confidence=0.45, now=None) -> RegimeContext
```

- Builds regime features from `snapshot.bars` with
  `regime_engine.build_regime_features` (causal).
- Rule and LightGBM detectors predict the last row. The HMM detector
  predicts the feature series (forward filter only) and takes the last row.
- If the snapshot is not valid (`ok == False`), returns an UNCERTAIN context
  with the data errors as reasons.
- If `detector` is None, uses the champion from `storage.get_champion_model()`,
  or the rule detector when there is no champion.
- A model file that cannot be loaded or fails its SHA-256 check fails
  closed: returns no usable context (UNCERTAIN with the reason).

```python
load_champion() -> (detector_or_None, meta_dict)
save_regime_model(detector, *, model_id, model_type, version, trained_until,
                  feature_set_version, data_version, metrics=None, models_dir=None) -> meta_dict
load_regime_model(meta, models_dir=None) -> detector
```

- Artifacts go to `vpofa_models/regime/<model_id>.joblib` and
  `<model_id>.json`. `meta_dict` has `artifact_path`, `artifact_sha256`.

---

## 5. Trading contract

### 5.1 `TradeDecision` extensions (`strategy_engine.py`)

`decide_trade` keeps its signature and adds keyword-only fields:
`decision_id`, `bar_open_ts`, `stream`, `regime_id`, `policy_version`,
`rules_version`, `risk_config_version`, `account`. `TradeDecision` gains
the same fields plus `cost_model` and methods `to_contract_dict()` and
`to_order_body()`.

Order body sent to the Execution Service:

```json
{"symbol": "BTC/USDT", "side": "BUY", "price": 100.0, "reference_price": 100.0,
 "stop": 98.5, "take_profit": 105.0, "qty": 0.25,
 "client_order_id": "dec_...", "stream": "BTC/USDT:1h",
 "source": "trading_runner:BTC/USDT:1h"}
```

### 5.2 Trading Runner (`trading_runner.py`)

```
TradingRunner(streams=PAPER_STREAMS, snapshot_fetcher=None, source="auto",
              execution_client=None, detector=None, model_meta=None,
              min_confidence=0.45, costs=None, risk=None, total_capital=10000.0,
              enforce_freshness=None, now_fn=None,
              shadow_detector=None, shadow_meta=None)
runner.run_cycle(now=None, force=False) -> summary dict
```

One cycle:
1. For each stream: get snapshot; detect regime; save `RegimeContext`.
2. Submit pending orders from the previous signal bar at the current bar
   close (the price visible when the cycle runs). Cancel when the fill price
   is outside stop/target, when the next bar was missed, when one position
   is already open in the same stream, when the same symbol is already open
   in another stream, when the account position cap is reached
   (`max_account_positions`, default 1 for all streams), or when total open
   risk plus the new risk would exceed the account risk cap
   (`max_account_risk_pct`, default 2% of total capital).
3. At the bar close: run the rule (ATR, VP, `strategy_signals`, best R:R).
   The VP window must be full (default 200 valid closed bars) and the ATR
   must be valid; before that, NO_TRADE. Then `decide_trade` with the
   account risk state (all streams), and save a `DecisionRecord`. An
   approved decision becomes a pending order for the next bar.
3b. Shadow Mode (only when a model with registry status `shadow` exists,
   or a test passes `shadow_detector`/`shadow_meta`): for the champion arm
   and the challenger arm, fill pending shadow entries at this bar close
   (same stale check, account cap and stop/target gap check), decide at
   this bar close for the next bar with the same rule, separate shadow
   risk state, capital and cost model, mark open shadow trades with this
   bar's high/low (entry bar skipped, stop first) and apply the time exit.
   Rows go to `shadow_trades` (PENDING → OPEN → CLOSED/CANCELLED). No
   order is sent to the Execution Service. The runner reloads the shadow
   model when the registry changes.
4. Mark open positions with the bar high/low/close (`POST /mark`, stop
   checked before target). The entry bar is excluded (`exclude_ids`), so a
   new position is managed only from the following bar. Close time-exit
   positions (`POST /close` with `reason="TIME_EXIT"`).
5. Sync closed trades to `TradeOutcome` records.
6. Save one equity snapshot (`equity_snapshots`) for the Paper Equity
   chart: as_of, mode, equity, balance, realized/unrealized PnL, open
   positions, open risk, model ID and execution equity.

Account risk state (one state for all streams): capital = total capital
(10000 by default); equity = capital + all closed net PnL + unrealized PnL
of open positions; open positions, exposure, open risk and `open_symbols`
cover every stream; `halted` comes from the Execution Service. The runner
reloads the champion model when the registry champion changes.

Market type: `VPOFA_MARKET_TYPE` defaults to `swap` (Binance USDT-M
perpetual), the same market as the frozen data. CCXT symbols use the
`:USDT` suffix (BTC/USDT:USDT).

Decision ID (idempotency key): `dec_` + first 20 hex of SHA-256 of
`stream|symbol|timeframe|signal_bar_iso|RULES_VERSION|POLICY_VERSION`.

CLI:

Shadow arms: `champion` (the current champion detector, or the rule
baseline when none is promoted) and `challenger` (the shadow model). Each
arm keeps its own ledger and its own risk state (capital, realized PnL,
unrealized PnL, open positions, open risk). Shadow fills copy the paper
cost model: entry at the next bar close with adverse slippage, commission
on entry and exit, no exit slippage, no funding. Shadow trades never touch
the paper account, the paper outcomes or the decision records.

```bash
# 1) Execution Service (separate terminal), paper mode, ONE account-wide
#    position slot (same as StrategyRiskConfig.max_account_positions=1)
VPOFA_EXEC_MODE=paper VPOFA_EXEC_MAX_OPEN_POSITIONS=1 \
VPOFA_EXEC_MAX_POSITION_USD=10000 VPOFA_EXEC_MAX_RISK_USD=100 \
VPOFA_EXEC_MAX_ORDERS_PER_MIN=30 VPOFA_EXEC_SYMBOLS="BTC/USDT,ETH/USDT" \
.venv/bin/python "VPOFA v4.0/execution_service.py"

# 2) Trading Runner (separate terminal): one cycle, or 24/7 loop
.venv/bin/python "VPOFA v4.0/trading_runner.py" --once --source auto
.venv/bin/python "VPOFA v4.0/trading_runner.py" --loop --source ccxt
```

- The runner reads `VPOFA_EXEC_URL` (default `http://127.0.0.1:8787`) and
  the token from `VPOFA_EXEC_TOKEN` or `data/execution_token.txt`.
- `--source frozen` skips the freshness check (data replay). `ccxt` data
  must be fresh, or the stream gives no trade.
- `--streams "BTC/USDT:1h,BTC/USDT:4h,ETH/USDT:1h,ETH/USDT:4h"` selects
  streams. Default = all four.

### 5.3 Execution Service edits (`execution_service.py`)

- New optional `stream` field on `POST /orders`. Open positions are unique
  per `(symbol, stream)`. With no `stream`, the old rule (one per symbol)
  stays.
- `trades` table gets a `stream` column (migration adds it).
- `POST /mark` accepts optional `bars`:
  `{"bars": {"BTC/USDT:1h": {"high": 1, "low": 1, "close": 1}}}`.
  For each open trade, the bar for its stream is used. If `low` hits the
  stop, the trade closes at the stop price with reason `SL` (stop checked
  first). Else if `high` hits the target, it closes at the target with
  reason `TP`. Without a bar, the old close-price check runs.
- Testnet `POST /mark` ignores `bars` for closing. It reads the exchange
  protective stop/take-profit orders and closes a row only when the
  exchange reports the order as filled, using the exchange fill price.
  If the exchange does not confirm a fill, the row stays `OPEN`.
- Testnet `POST /close` and `POST /kill` (`close_all`) send a reduce-only
  market close and store the close only after the exchange confirms the
  fill. On an unconfirmed close the row stays `OPEN` and the call fails.
- `POST /close` accepts optional `reason` in
  `MANUAL | TIME_EXIT | RISK_HALT | SIGNAL_EXIT` (default `MANUAL`).
- Trade response rows now include `stream`.

### 5.4 Decision record and outcome storage (`storage.py`)

Tables added (all under `VPOFA_DB_PATH`):

- `regime_snapshots`: `regime_id` unique, `stream`, symbol, timeframe, as_of,
  regime, confidence, uncertain, model IDs, data version, `context_json`.
- `decision_records`: `decision_id` unique, `stream`, symbol, timeframe,
  `bar_open_ts`, action, `execution_status`, `trade_id`, levels, qty,
  notional, risk, regime IDs, reasons, `payload_json`.
- `pending_orders`: `decision_id` unique, stream, symbol, timeframe,
  `signal_bar_ts`, status (`pending|submitted|rejected|cancelled`),
  `payload_json`, trade_id, note.
- `trade_outcomes`: `outcome_id` unique, `trade_id` unique, `decision_id`,
  stream, side, prices, exit reason, gross/fees/slippage/funding/net,
  `r_multiple`, holding bars, regime and model versions, `payload_json`.
- `model_registry`: `model_id` unique, type, version, artifact path/hash,
  trained_until, feature set, data version, status
  (`candidate|shadow|champion|retired|rejected`), metrics, approval ID.
- `learning_runs`: `run_id` unique, status, config, results, report.
- `promotion_requests`: `request_id` unique, `candidate_id`, `model_id`,
  status (`awaiting_approval|approved|rejected|active|superseded`),
  `approval_id`, gates JSON, details JSON, decided_by/at.
- `equity_snapshots`: `id`, `created_at`, `as_of`, `mode`, equity, balance,
  realized/unrealized PnL, open positions, open risk, `model_id`,
  `payload_json`. One row per Trading Runner cycle.
- `shadow_trades`: `decision_id` unique (`shd_` + hash), `arm`
  (`champion|challenger`), `model_id`, stream, symbol, timeframe,
  `signal_bar_ts`, status (`PENDING|OPEN|CLOSED|CANCELLED`), action, entry,
  stop, take_profit, qty, notional, risk_amount, `time_exit_bars`,
  `entry_ts`, `entry_price`, `exit_ts`, `exit_price`, `exit_reason`, fees,
  `slippage_cost`, gross/net PnL, `r_multiple`, holding bars, regime,
  `note`, `payload_json`.

Outcome mapping from an Execution Service closed trade:
`net_pnl = pnl`; `fees = fee`; `gross_pnl = pnl + fee`;
`slippage_cost = |entry - planned_price| * qty` (entry side only; paper
exits at the stop/target price with no extra slippage); `funding = 0.0`
(paper service); `r_multiple = net_pnl / risk_amount`;
`holding_bars` from fill time to close time in bar units.
Exit reasons map: `SL -> stop`, `TP -> take_profit`, `TIME_EXIT -> time_exit`,
`MANUAL -> manual`, `KILL -> kill_switch`, `RISK_HALT -> risk_halt`.

**Paper and backtest execution rule (same in both):** the signal is made at
the close of bar `i`. The entry fills at the close of bar `i+1`, the price
visible when that bar closes, plus slippage. The entry bar is not used to
mark stop or target. Exit fees are charged; flat funding in outcomes is 0.
Paper results are simulations.

---

## 6. Learning contract (`learning_jobs.py`)

### 6.1 Promotion gates (all must pass)

| Gate key | Rule |
|---|---|
| `reproducible` | Model artifact hash, data versions, config hash and seed are recorded. |
| `no_leakage` | Purged walk-forward with embargo. Scaling/medians, calibration and feature choice fit inside the training fold only. Recorded, not tunable per run. |
| `beats_baselines` | On the same folds and rows, candidate macro-F1 is higher than the rule baseline with a 95% block-bootstrap interval above 0, and log-loss is lower with the 95% interval below 0. Also candidate pooled macro-F1 and log-loss must both be better than the baseline point values. |
| `calibration` | ECE at most **0.05** and at most **0.02** above the current model (baseline = champion when it has stored ECE, else the rule baseline). |
| `stable` | In every stream, candidate macro-F1 is at most 0.02 below baseline, and uncertain rate differs from baseline by at most 0.10. |
| `paper_evidence` | At least **4 weeks** of paper outcomes, at least **30** closed trades in each stream, at least **100** in total. Counts only outcomes linked to the candidate `model_id` and `mode="paper"`. |
| `shadow_evidence` | The candidate ran in Shadow Mode on forward bars next to the champion arm, without orders. Requires at least **100** closed challenger shadow trades, at least **30** closed champion-arm shadow trades, and higher net PnL **and** higher expectancy per trade for the challenger after costs (same costs for both arms). |

Human approval (`deploy_production_model` by an admin) is a separate step:
the job creates a pending approval request and a `PromotionRequest` with
status `awaiting_approval` only when all gates pass. It never changes the
champion.

### 6.2 Functions and CLI

```python
compute_ece(metrics) -> float | None
paper_readiness(outcomes, streams=None, *, now=None, model_id=None, mode=None) -> dict
ece_gate(candidate_ece, baseline_ece, cap=0.05, delta_cap=0.02) -> dict
evaluate_challenger(snapshots_or_streams, ...) -> dict
shadow_evaluation(model_id, *, champion_id=None, initial_capital=10000.0) -> dict
run_learning_job(*, streams=PAPER_STREAMS, source="auto", n_folds=5, embargo=10,
                 min_train=200, min_test=50, min_confidence=0.45,
                 snapshot_fetcher=None, created_by="learning_job", now=None) -> dict
activate_shadow(model_id, *, activated_by, role) -> dict
activate_promotion(request_id, *, activated_by, role) -> dict
```

CLI:

```bash
.venv/bin/python "VPOFA v4.0/learning_jobs.py" run --source auto
.venv/bin/python "VPOFA v4.0/learning_jobs.py" paper-status
.venv/bin/python "VPOFA v4.0/learning_jobs.py" shadow <model_id> --by owner --role owner
.venv/bin/python "VPOFA v4.0/learning_jobs.py" activate <request_id> --by owner --role owner
```

`activate_shadow` needs `role` in `admin`/`owner` and a registered model
with status `candidate` (or the current `shadow`). It sets the model to
`shadow` and returns the previous shadow model to `candidate`. Only one
model is in Shadow Mode at a time. It never changes the champion and
never sends an order.

`activate_promotion` needs `role` in `admin`/`owner`, an existing
`PromotionRequest` with `awaiting_approval`, and its linked approval record
with status `approved`. It sets the champion in `model_registry` and keeps
the old champion as `retired`. Live trading is not touched.

**Shadow evidence:** `run_learning_job` calls `shadow_evaluation` and puts
the result in the `shadow` gate and in the run results. Until the runner has
collected 100 closed challenger shadow trades and 30 closed champion-arm
shadow trades with a better after-cost result, `shadow_evidence` stays
closed and promotion is blocked. Training runs on a fixed schedule
(`deploy/vpofa-learning.timer`, weekly); the data collection (runner) is
continuous. `paper_evidence` counts only outcomes linked to the candidate
model version and paper mode. The admin reviews the walk-forward and shadow
comparison before approving.

Validate ECE helper:
`compute_ece` uses the reliability bins from `regime_metrics`:
ECE = sum over bins of `(n_bin / n) * |mean_confidence - accuracy|`.

---

## 7. Storage API additions (`storage.py`)

```
init_db()
save_regime_snapshot(ctx: dict) -> None
latest_regime_snapshot(stream) -> dict | None
list_regime_snapshots(stream=None, limit=100) -> list[dict]
save_decision_record(rec: dict) -> None
get_decision_record(decision_id) -> dict | None
update_decision_execution(decision_id, execution_status, trade_id=None) -> None
list_decision_records(stream=None, limit=200) -> list[dict]
save_pending_order(order: dict) -> None
list_pending_orders(stream=None, status="pending") -> list[dict]
update_pending_order(decision_id, status, trade_id=None, note="") -> None
save_trade_outcome(outcome: dict) -> None
get_trade_outcome_by_trade(trade_id) -> dict | None
list_trade_outcomes(stream=None, limit=1000) -> list[dict]
register_model(entry: dict) -> int
get_model(model_id) -> dict | None
list_models(limit=50) -> list[dict]
get_champion_model() -> dict | None
set_champion_model(model_id, approval_id=None) -> None
save_learning_run(entry: dict) -> int
list_learning_runs(limit=50) -> list[dict]
save_promotion_request(entry: dict) -> None
get_promotion_request(request_id) -> dict | None
list_promotion_requests(limit=50) -> list[dict]
update_promotion_request(request_id, *, status=None, approval_id=None, decided_by=None) -> None
get_approval(approval_id) -> dict | None
# v4.6
get_shadow_model() -> dict | None
set_shadow_model(model_id) -> None
save_equity_snapshot(entry: dict) -> int
list_equity_snapshots(limit=5000, mode=None) -> list[dict]
save_shadow_trade(entry: dict) -> bool
get_shadow_trade(decision_id) -> dict | None
update_shadow_trade(decision_id, **fields) -> None
list_shadow_trades(model_id=None, arm=None, stream=None, status=None, limit=20000) -> list[dict]
shadow_engine.entry_fill(close, action, costs) -> float
shadow_engine.entry_fee(qty, price, costs) -> float
shadow_engine.close_pnl(trade, exit_price, exit_reason, costs) -> dict
shadow_engine.summarize(trades, initial_capital=10000.0, *, include_curve=False) -> dict
shadow_engine.compare(*, model_id, champion_id, challenger_trades, champion_trades,
                      initial_capital=10000.0, min_trades=100, min_baseline_trades=30) -> dict
```

Tables use `CREATE TABLE IF NOT EXISTS`, so existing databases upgrade on
`init_db()`. JSON fields are stored as text in `*_json` columns and parsed
by the getters/lister helpers where noted.

---

## 8. Definition of done for this step

- `tests/test_v45_engines.py` covers: snapshot build and validation, causal
  regime context and expiry, four-stream execution, next-bar pending entry,
  outcome mapping, rule/Ece gates, paper readiness rules, admin-only
  activation, and the deprecated `ml_system` wrapper.
- v4.6 additions: Shadow Mode (both arms on the same bars, no orders, same
  fill bar, entry bar not marked, TP close and costs), the shadow gate
  (100/30 trades, net PnL and expectancy deltas, admin-only start), equity
  snapshots (storage and one per runner cycle), and one account position
  cap (`max_open_positions` is only an alias).
- All earlier tests still pass.
- No live order path is added.
