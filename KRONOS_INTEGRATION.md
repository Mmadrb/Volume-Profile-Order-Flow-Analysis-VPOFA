# VPOFA x Kronos — Integration Notes (v4.3.1)

> **RED LINE: Testnet only. Do not use Auto Execute with real funds. Use paper mode first.**

Date: 2026-12-26
Scope: `VPOFA v4.0/` (v4.2 code base) plus the new Kronos forecast engine.
Code version 4.3.1 applies phases 1–4 of `V4.3.1_FIX_PLAN.md`: one shared
decision rule, net PnL, no test-fold leakage, honest Kronos numbers, and
exchange-side protective orders with a restart reconcile. See section 10.
No profit or win rate is promised. The goal is to measure the Kronos
forecast after transaction costs, not to assume it has an edge.

## 1. What was added

| File | Purpose |
| --- | --- |
| `kronos_engine.py` | Runs Kronos (vendored in `vendor/kronos`, MIT), builds 12 forecast features, caches forecasts per bar, builds causal historical feature rows, evaluates forecasts against realized bars. |
| `decision_engine.py` | Turns VP signals + LightGBM score + Kronos forecast into explicit `LONG` / `SHORT` / `NO_TRADE` decisions with reasons and final size. Sends approved decisions to the existing paper/testnet execution service when enabled. |
| `storage.py` | New `kronos_forecasts` table and helpers (record forecast, fill realized return, list). |
| `execution_service.py` | Optional `risk_fraction` in `(0, 1]` on `POST /orders`. It scales the configured max risk per trade so decision size reaches the service. All hard limits still apply. |
| `ml_pipeline.py` | New `kronos` feature group (12 features), optional `kronos_df` in `build_feature_matrix` / `run_backtest`, optional `kronos_features` in `engineer_features` / `apply_ml_filter`, `round_trip_cost_pct()`. `MODEL_VERSION = "4.3"`. |
| `ml_dashboard.py` | Sidebar Kronos settings, live forecast card, decision cards with reasons, optional auto-execute, Kronos features in training/backtest/monitor, new **🔮 Kronos** tab with forecast chart and stored-forecast evaluation. |
| `tests/test_kronos.py` | 19 tests using a fake deterministic predictor (no PyTorch or network needed). |

Existing behaviour is preserved: `use_kronos=False` by default, and with
Kronos off `build_decisions` approves candidates on the ML score alone,
with the same sizing as v4.2.

## 2. Forecast features (12)

All are computed from forecast paths made with **past bars only**
(`lookback` bars up to and including the decision bar):

- `kronos_exp_ret_pct` — mean sampled close at horizon vs current close (%)
- `kronos_ret_1_pct` — first forecast bar close vs current close (%)
- `kronos_up_prob` — share of sampled paths with a positive horizon
  return (v4.3.1). It is a **path share**, not a calibrated probability.
  It is NaN (missing) when fewer than 8 paths were sampled. The normal-CDF
  estimate is removed.
- `kronos_uncertainty_pct` — **forecast width**: `max` of path volatility
  scaled to horizon and dispersion across sampled paths (%). It is a
  width, not a statistical error bar.
- `kronos_path_dispersion_pct` — std across sampled paths of horizon return (%)
- `kronos_range_pct`, `kronos_exp_high_pct`, `kronos_exp_low_pct` — mean
  path high/low envelope vs current close
- `kronos_dd_pct` — max drawdown along the mean close path (%)
- `kronos_bull_frac` — fraction of forecast bars above current close
- `kronos_vol_ratio` — mean forecast volume / mean input volume
- `kronos_edge` — `exp_ret_pct / uncertainty_pct`

## 3. Decision rules

A candidate VP signal is approved when:

1. ML score `>= cfg.min_ml_score` (existing rule), and
2. with `use_kronos=True`:
   - a Kronos forecast exists (`kronos_required=True`),
   - expected move in the trade direction is positive and at least
     `max(kronos_min_expected_move_atr * ATR%, round-trip cost %)`,
   - path share in the trade direction `>= kronos_min_up_prob` (with a
     calibration map of 200+ evaluated forecasts, the calibrated
     probability replaces the path share),
   - forecast width `<= kronos_max_uncertainty_pct` (user filter),
   - `|edge| >= kronos_min_edge`.

The gate is a helper inside `decide_bar`. `build_decisions` (live cards)
and `run_backtest` call the same function with the same inputs, so the
backtest measures the live rule. Two flags split the layer:
`kronos_use_features` (12 columns in the LightGBM matrix) and
`kronos_use_gate` (gate in `decide_bar`). Both apply only when
`use_kronos=True`.

Otherwise the decision is `NO_TRADE` with the failed checks listed.
If LONG and SHORT are both approved, only the higher-ranked side is kept.
No VP signal -> one `NO_TRADE` decision ("No VP-level signal").

Position size = existing ML size (includes gate, correlation and
portfolio-risk scaling) multiplied by the Kronos factor
`clip(|edge|, kronos_min_size_factor, 1.0)` when approved, clipped to
`[0, 1]`. The factor is never above 1.0, so edge can only reduce the ML
size, never increase it. Rejected decisions have size 0.

Round-trip cost has one source of truth: `backtest_commission` (0.1% per
side) and `backtest_slippage_bps` (5 bps per side), so the round-trip
cost is **0.30%** (`ml_pipeline.cost_settings`). Labels, the backtest,
Kronos evaluation and the decision gate all read the same numbers. The
dashboard sliders "Commission per side (bps)" and "Slippage per side
(bps)" set these fields for every component.

## 4. Historical training features and cost

For training, `build_kronos_feature_matrix` runs Kronos once per
historical bar using only bars up to that bar, and caches every forecast
under `data/kronos_cache/<symbol>_<tf>/`. Cache keys (v3) include a cache
format version, model id, optional Hugging Face `revision`
(`KronosConfig.revision`), tokenizer id, max context, lookback, forecast
length, sample count, temperature, top-p, seed, the last bar timestamp,
a flag for a closed or open last candle, and a SHA-256 hash of the OHLCV
window. A change to the model, settings or input data therefore gives a
new key. An open last candle is dropped before the forecast and the UI
says so. Measured here on 2 CPU cores with Kronos-mini, 400-bar lookback,
10-bar forecast, **1 sample**: about **0.7 s per bar**. The cost scales
with the sample count (default 8, UI 8/16/32). 600 candles at 1 sample is
about 7 minutes the first time and near-instant afterwards; at 8 samples
it is about 8 times longer.

## 5. Automatic execution

Execution stays paper/testnet only (no live mode exists):

- Manual: an approved decision card has "Send to execution service".
- Automatic: enable "Auto-execute approved decisions" in the sidebar. It
  is active only when `VPOFA_AUTO_EXECUTE=YES`, `VPOFA_EXEC_URL` and
  `VPOFA_EXEC_TOKEN` are set. Each approved decision sends a
  `client_order_id` (symbol/timeframe/bar/action/level). The dashboard
  keeps a session-state fast path, and the execution service stores the
  key in its SQLite `trades` table with a unique index. A repeat request
  for the same key returns the existing trade with `duplicate: true`, even
  after a restart or from another session, so no second order is opened.
  `risk_fraction = size_mult`. All execution-service limits apply,
  including the kill switch, daily loss limit, symbol allow list and
  price deviation check.

## 6. Continuous evaluation

Every live forecast is stored in SQLite (`kronos_forecasts`, unique per
symbol/timeframe/as-of/horizon/model/revision/lookback/samples/
temperature/top_p). When the horizon has passed,
`refresh_forecast_evaluations` fills the realized return. Evaluation runs
per settings key, so forecasts from different settings are never mixed.
The Kronos tab shows two separate reports:

1. **Forecast accuracy**: directional hit rate, Spearman IC, MAE. This is
   not strategy profit.
2. **Trading rule check (after costs, no SL/TP)**: each scored forecast is
   traded in its forecast direction, minus the round-trip cost. "Gated"
   metrics keep only forecasts that pass the decision-rule filters (move
   floor = round-trip cost, probability, edge, uncertainty).

Stop-loss, take-profit, position sizing and concurrent positions are not
modelled in report 2. The Walk-Forward Backtest tab covers the
SL/TP/sizing strategy for VPOFA + LightGBM with Kronos features. The
four-way comparison (A baseline / B Kronos only / C feature fusion /
D decision fusion) is not built yet. Small samples are noise; collect many
forecasts before judging the model.

## 7. How to run

```bash
# 1. Base + dev dependencies (v4.2) and optional Kronos dependencies
.venv/bin/pip install -r "VPOFA v4.0/requirements-dev.txt"
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r "VPOFA v4.0/requirements-kronos.txt"

# 2. Tests (fake predictor, no network)
.venv/bin/python -m pytest "VPOFA v4.0/tests" -q

# 3. Dashboard
.venv/bin/python -m streamlit run "VPOFA v4.0/ml_dashboard.py"
```

Kronos weights (`NeoQuasar/Kronos-mini` and its tokenizer) download from
Hugging Face on first use. Set `VPOFA_KRONOS_REPO` to use another Kronos
source folder and `VPOFA_KRONOS_CACHE` to change the cache folder.

## 8. Verification and limits

Verified in this environment (2026-12-26, v4.3.1):
- The full pytest suite passes: **75 tests**, in about 90 s on CPU. It
  includes the v4.2 tests, the v4.3 Kronos tests and new v4.3.1 tests for: shared decision rule (backtest == live,
  Kronos on and off), net PnL and equity reconciliation, bootstrap CI, no
  test fold in the early-stopping validation set, cache content hash and
  open-candle handling, storage settings key and migration, small-sample
  path share, Brier/log-loss/reliability, calibration fit (needs 200
  rows), fail-closed training, feature flags, grouped drift PSI, feature
  group report, model checksum and trusted path, order state machine under
  two threads, protective orders with a fake exchange, stop failure ->
  emergency close + kill switch, fill-risk close, partial fill, reconcile,
  metrics, and the old trades-table migration.
- A real `NeoQuasar/Kronos-mini` model downloaded and produced a 10-bar
  forecast on 2 CPU cores in about 0.7 s (first load about 2-4 s).
- Real KuCoin BTC/USDT 1h data (120 bars) through `KronosForecaster`: all 12
  forecast features finite; the decision layer returned `NO_TRADE` with
  reasons ("Kronos forecast points down", "probability 39% below 55%").
- Streamlit AppTest of the dashboard with a real KuCoin fetch: no
  exceptions with Kronos off or on; Kronos metrics, forecast path and
  decision cards rendered; the forecast was stored in SQLite.

Not verified: the testnet path of the execution service with a real
exchange (no keys; a fake ccxt client covers entry, protective orders,
failure paths, partial fills and reconcile), the
"Run Walk-Forward Training" and "Run Backtest" buttons with Kronos
features in a real browser (covered only through the pipeline tests and
the cached matrix code), the renamed cost sliders and the split
forecast/trading-rule report in the Kronos tab (AppTest smoke only), and
whether Kronos features improve the strategy. Independent reviews of
Kronos report weak or no tradeable directional signal, so expect the
measured edge after costs to be near zero until proven otherwise. Do not
use real funds based on this work.

## 9. Review follow-up (`proposal.md`)

| Proposal issue | Code evidence | Action |
| --- | --- | --- |
| 1. Cost mismatch between labels and backtest | Labels used `transaction_cost` / `slippage_factor`; backtest, gate and evaluation used `backtest_commission` / `backtest_slippage_bps`; dashboard sliders set only the label fields. | Fixed: `cost_settings()` is the single source; labels now use the same round-trip cost and per-side slippage; dashboard sliders set the shared fields. |
| 2. Forecast evaluation vs strategy evaluation | `evaluate_kronos_forecasts` scored forecasts only; the backtest measures the SL/TP strategy. | Partly fixed: separate "Forecast accuracy" and "Trading rule check (after costs, no SL/TP)" reports, with gated metrics. Full four-way A/B/C/D comparison not built. |
| 3. `kronos_edge` used for sizing | Factor is `clip(|edge|, 0.25, 1.0)` and the final size is clipped to `[0, 1]`. | Confirmed safe as a limiter only: the factor can never exceed 1.0, so edge never increases the ML size. The predictive value of edge is still unmeasured. |
| 4. Cache key / versioning | Key already held model, tokenizer, lookback, horizon, samples, temperature, top-p, seed, last timestamp and input data. | Fixed the gaps: added cache format version, `max_context` and optional Hugging Face `revision` (also passed to `from_pretrained`). |
| 5. Order idempotency only in session state | Dedup lived in `st.session_state["auto_executed"]`. | Fixed: `client_order_id` stored in SQLite with a unique index; duplicate requests return the existing trade. Migration added for old databases. |
| Minor: test count mismatch | Doc said 13 tests in one place, 15 in another. | Fixed; now 19 Kronos tests, 41 total. |

Still open (from the proposal): data-quality audit, full four-way
walk-forward comparison, long paper-trading run. None of these can be
replaced by unit tests.

## 10. Changes in v4.3.1 (phases 1–4 of the fix plan)

| Item | Change |
| --- | --- |
| C1 | `decide_bar` is the only decision rule for live cards and backtest. |
| C2, C3 | Trade `pnl` is net (gross minus entry and exit fee). Equity equals initial + sum(pnl) − funding. Backtest report says "simplified margin and flat funding". Bootstrap 95% CI and a <30-trade warning. |
| C4 | Testnet entry places reduce-only `STOP_MARKET` and `TAKE_PROFIT_MARKET` orders. Stop failure → emergency close + kill switch. |
| C5 | Paper fill = reference ± `VPOFA_EXEC_SLIPPAGE_BPS` (5). Size and risk use the estimated fill. Testnet checks real fill risk and closes if it is over the limit. |
| C6, C7 | Order states PENDING/OPEN/CLOSED/FAILED/CANCELLED/UNKNOWN. `reserve_order` in `BEGIN IMMEDIATE` holds the slot and the duplicate key before the exchange call. A process lock covers `place_order`. |
| H1–H4 | `kronos_up_prob` is a path share with Wilson CI, NaN under 8 samples. Width is not an error bar. Gate: sign, cost/ATR floor, edge, width, path share (or Platt map fitted on 200+ rows). Brier, log-loss and 5-bin reliability table. |
| H5, H6 | Cache key has the OHLCV hash and open-candle flag. `kronos_forecasts` key includes settings; evaluation per settings key. |
| H7 | Training with Kronos features fails closed when the matrix is missing or empty. |
| H8 | Early stopping and Optuna use an inner validation slice of the training fold. The test fold never enters `valid_sets`. |
| H9 | Drift PSI averaged per feature group, fixed threshold 0.20, no Bonferroni cut. RETIRE needs group PSI > 0.50 and accuracy drop > 0.10. |
| H10 | Feature group report: available / missing / constant. |
| M1 | Rule report renamed "forecast rule check — no size, no SL/TP, not account profit". |
| M2 | Models: `.sha256` sidecar checked on load; load only from `vpofa_models/` or an explicit trusted folder. |
| M3 | Keys from environment only; UI shows last 4 characters. |
| M4, M5 | Margin/funding labels in the backtest report. |
| M7 | `GET /metrics`: orders, rejects, duplicates, reconcile mismatches, forecast count. Decision reasons counted in the Decisions tab. |
| M8, M9 | Partial fill handling (update qty, UNKNOWN blocks the symbol). Reconcile at start and `GET/POST /reconcile`. |
| L1–L5 | README (no model shipped, timing, keys), docstring fix, `constraints.txt`. |

## 11. Changes in v4.3.2

| Area | Change |
| --- | --- |
| Testnet exits | `/close` and `/kill close_all` now close the exchange position. Before, they only updated the database and cancelled the stop. |
| Conditional orders | Stop and target lookups and cancels send `trigger=True`. Binance keeps these orders in a separate API, so the old calls could not find them. |
| Reconcile | Detects target fills, protects recovered fills, ignores rows of another mode, and repeats every 30 s on testnet. |
| Timeouts | An entry timeout keeps the slot (PENDING) and is looked up by client id. It is no longer marked FAILED. |
| Emergency close | If it fails, the row becomes UNKNOWN (slot held) and the kill switch is set. |
| Validation | The gap before each test fold is at least the label horizon. Ensemble early stopping and the autoencoder no longer see test folds. |
| Dashboard training | The Label Horizon and CV Folds sliders now reach training. Before, it always used 10 bars and 5 folds. |
| Comparison | `compare_arms.py` runs arms A/B/C/D. |

Open: the real testnet exchange run (needs keys), long paper/testnet runs,
and arms B, C and D on real data (needs PyTorch and the Kronos weights).
