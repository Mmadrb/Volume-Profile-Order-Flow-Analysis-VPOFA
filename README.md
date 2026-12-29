# VPOFA v4.6 — Market Regime Intelligence & Research Platform

## About

VPOFA is an evidence-driven trading research platform. It detects the
current market regime from trailing data, gives that regime permission to
trade or not, tests a Volume Profile (VP) strategy with explicit rules,
and runs comparable experiments to find out whether machine learning adds
value.

**No profitability is promised. Live trading is disabled in this build.**
The v4.3 external forecast layer is removed completely.

## Quick start

```bash
# from the repository root
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt

# tests
.venv/bin/python -m pytest tests -q

# dashboard
.venv/bin/python -m streamlit run ml_dashboard.py
```

Optional exact tested versions are in `constraints.txt`; to install those pins instead, use
`.venv/bin/python -m pip install -r constraints.txt`.

## Modules

| File | Purpose |
|---|---|
| `data_layer.py` | OHLCV validation, raw vs processed storage, SHA-256 data version, order-flow provenance (`TRADE_DERIVED`, `OHLCV_PROXY`, `UNAVAILABLE`). |
| `engine_contracts.py` | Shared message shapes: `MarketSnapshot`, `RegimeContext`, `DecisionRecord`, `TradeOutcome`, paper stream list and one snapshot builder (CCXT or local). |
| `ml_engine.py` | ML Engine: `detect_regime(snapshot)` -> `RegimeContext` (fail-closed). Saves and loads regime model artifacts with a SHA-256 check. |
| `trading_runner.py` | Separate process: one cycle per closed bar and stream (data -> regime -> rule -> decision -> Execution Service -> outcomes). |
| `learning_jobs.py` | Scheduled jobs: paper evidence, challenger training, promotion gates (ECE, trade counts, weeks, shadow evidence), promotion requests, admin-only shadow start and activation. |
| `shadow_engine.py` | Shadow Mode numbers: fill, close PnL, per-arm summary, champion vs challenger comparison (no orders). |
| `run_baseline_backtest.py` | Baseline backtest on frozen real data (VP rule, no ML, cost levels 0 / 0.14 / 0.30%). |
| `ml_system.py` | Deprecated compatibility wrapper for the retired `ml_system.py` (ADR-001). No Yahoo Finance. |
| `exchange_gateway.py` | Read-only public market data and optional read-only account data. Live orders are blocked. |
| `fetch_binance_data.py` | Public Binance monthly kline downloader with checksums, frozen CSV and data hash. |
| `regime_engine.py` | Causal regime features, trailing labels, Rule / LightGBM / Gaussian HMM detectors, walk-forward evaluation, calibration and regime metrics. |
| `strategy_engine.py` | Explicit VP strategy rules, cost model, risk limits, fixed-fractional sizing, final decision combination. |
| `research_engine.py` | Backtester, arms A/B/C/D runner, cost sensitivity, multi-timeframe alignment, experiment summaries. |
| `research_agent.py` | AI research agent workflow, approval gates, markdown report. |
| `ml_dashboard.py` | Streamlit dashboard (8 pages; Equity page has Backtest, Paper and Shadow tabs). |
| `storage.py` | SQLite: users, paper trades, training runs, audit log, experiment registry, approvals, equity snapshots, shadow ledger. |
| `deploy/` | systemd service and timer files for the weekly Learning Job, with install notes. |
| `ml_pipeline.py` | Legacy LightGBM feature/label trainer and v4.3.1 backtest (kept for tests and tooling). |
| `decision_engine.py` | Legacy ML decision function and execution hand-off. |
| `execution_service.py` | Separate process: paper/testnet orders, protective orders, reconcile, metrics. |
| `STRATEGY_SPEC.md` | Exact strategy rules and the full look-ahead review. |
| `AUDIT.md` | Repository and strategy audit (Phase One). |

## Workflow

1. **Data** — download frozen data (kept out of Git):

   ```bash
   .venv/bin/python fetch_binance_data.py --symbols BTCUSDT ETHUSDT --timeframe 4h --start 2024-01
   ```

   Output: `data/binance/frozen/um/<SYMBOL>-<tf>.csv` with a `.json` meta
   file and SHA-256 data hash. Put a prepared dataset under
   `data/processed/binance/` with `DataLayer.save_processed` to load it in
   the dashboard. The dashboard can also fetch public data (read-only).

2. **Regime** — `regime_engine` builds 39 causal features (trend, volatility,
   momentum, volume, market structure, VP levels, order flow with
   provenance). Trailing heuristic labels (ADX, linear-regression R2, ATR
   rank) are the training target. Models:

   - `rule` — transparent baseline;
   - `lightgbm` — multiclass classifier with sigmoid calibration fitted on
     time-ordered inner folds only;
   - `hmm` — Gaussian HMM trained by EM, states mapped to regime names
     after fitting, forward filtering only.

   Low confidence returns `UNCERTAIN`, which means NO TRADE.

3. **Strategy** — `strategy_engine` sets LONG/SHORT conditions, entry, stop,
   take-profit, time exit and risk-based size. The regime only permits or
   blocks. The decision includes a reason for every check.

4. **Experiments** — `research_engine.run_research_experiment` compares:

   | Arm | Regime filter |
   |---|---|
   | A. baseline | none |
   | B. rule | rule-based |
   | C. lightgbm | LightGBM |
   | D. hmm | HMM |

   All arms share data, folds, costs, slippage, sizing and risk limits.
   Cost sensitivity: 0.00%, 0.14%, 0.30% round trip. Flat funding. A rule
   that loses at zero cost is rejected. `holdout_frac` keeps the last part
   of the data out of walk-forward tuning for one final check.

5. **Agent** — the research agent runs the 13-step workflow (data
   availability, quality, experiment selection, dataset version, features,
   training, walk-forward, backtests, analysis, history comparison,
   weaknesses, recommendations, report) and stores the full record.

## Cost model and claim rule

- 0.10% commission per side + 5 bps slippage per side = 0.30% round trip.
- Flat funding 0.0001 per 8 hours; simplified margin.
- Net PnL is in every trade. Equity reconciles with trade PnL.
- No edge claim without: 100+ trades, 95% expectancy range above zero, the
  same sign on both assets, and repetition across time. Win rate is not the
  success metric.

## Dashboard pages

1. **Overview** — simulated/paper balance, equity, PnL, drawdown, trades, current regime, strategy status.
2. **Equity & Drawdown** — three separate views: **Backtest Comparison** (all strategy arms on the same data, metrics table, equity by arm, then one-arm details, underwater chart, monthly returns), **Paper Equity** (continuous equity from the Trading Runner snapshots, net return, max drawdown, open positions, model ID) and **Shadow Comparison** (champion arm vs challenger arm on the same forward bars, no orders: metrics, net PnL and expectancy deltas, model version/training date, edge proven YES/NO).
3. **Regime Monitor** — current regime, probabilities, confidence, reasons, regime history, transitions, feature importance, HMM states, confusion matrix, market conditions, permitted strategies.
4. **Strategy Performance** — net profit, profit factor, expectancy, win rate, drawdown, Sharpe, Sortino, holding time, cost sensitivity, by regime/symbol/timeframe.
5. **Trade History** — entry/exit, direction, reasons, regime at entry, stop, target, size, gross PnL, fees, slippage, funding, net PnL, holding bars.
6. **ML Lab** — choose arms, dates, folds, costs, holdout, risk; run training; inspect confusion matrix, feature importance, HMM states, experiment history; request model promotion (needs approval).
7. **Agent Activity** — run the agent, see steps, findings, recommendations, full report, approvals, experiment history, audit trail.
8. **Risk Monitor** — configured limits, current drawdown/exposure, execution-service state and kill switch, open paper trades.

All pages use stored results or the loaded dataset. Empty pages say so.
Simulated results are labelled as simulated.

## Paper run and learning (v4.5)

The full architecture is in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md),
[DATA_API_CONTRACTS.md](DATA_API_CONTRACTS.md) and [ENGINE_CONTRACT.md](ENGINE_CONTRACT.md).

- **Execution Service** (paper only), ONE account-wide position slot, the
  same cap as the runner: `VPOFA_EXEC_MAX_OPEN_POSITIONS=1
  VPOFA_EXEC_MAX_POSITION_USD=10000 VPOFA_EXEC_MAX_RISK_USD=100` (risk per
  trade is 1% of 10000 USD = 100 USD). The runner warns when an Execution
  limit is below the strategy setting.
- **Trading Runner** (separate process): `trading_runner.py --once --source auto`
  or `--loop --source ccxt`. Default streams: BTC/USDT 1h, BTC/USDT 4h,
  ETH/USDT 1h, ETH/USDT 4h. Decisions are made at bar close; paper orders
  fill at the next bar close (the price visible when the cycle runs). The
  backtest uses the same next-bar-close entry. The entry bar is not used
  for stop/target. A signal needs 200 valid closed bars (default VP window).
  The runner keeps one account risk state for all streams: default caps are
  one open position for the whole account (`max_account_positions = 1`;
  `max_open_positions` is only an alias) and 2% total open risk. Regime
  only permits or blocks. After each cycle the runner saves one row to
  `equity_snapshots` (Paper Equity chart).
- **Shadow Mode**: `learning_jobs.py shadow <model_id> --by <admin> --role admin`
  puts one candidate model next to the champion. The runner then evaluates
  the champion arm and the challenger arm on the same forward bars, with
  the same rule, capital, risk config and cost model, and sends **no order**
  for the shadow arms. Trades are in `shadow_trades`; the dashboard shows
  them in Equity & Drawdown -> Shadow Comparison. Starting Shadow Mode is
  an admin action. It never changes the champion.
- **Learning Jobs** (scheduled, outside the trading loop): `learning_jobs.py run`,
  weekly with `deploy/vpofa-learning.timer` (see `deploy/README.md`).
  Promotion needs: purged walk-forward gains over the rule baseline,
  ECE <= 0.05 and <= 0.02 above the current model, at least 4 weeks of
  paper trading, 30 closed trades per stream and 100 in total, shadow
  evidence on forward bars (100 closed challenger shadow trades, 30
  champion-arm shadow trades, higher net PnL and expectancy after costs),
  and admin approval. `learning_jobs.py activate` needs an approved request
  and an admin role. The job never changes the champion itself. Until every
  gate passes, promotion stays blocked.
- **No live trading.** See `how to run.txt` for the exact commands.

## Safety and secrets

- **Live trading is disabled.** Paper and testnet orders go through
  `execution_service.py`. Testnet needs `VPOFA_EXEC_APPROVE_TESTNET=YES`
  and sandbox keys. The execution service enforces hard risk limits and a
  kill switch. In testnet mode a trade row closes only after the exchange
  confirms the protective stop/take-profit fill; candle high/low data
  never closes a testnet row in the database.
- Sensitive agent actions (production rule change, model deployment,
  trading-account connection, live trading, real-money orders) need
  explicit human approval. The agent creates a pending approval request and
  refuses the action.
- API keys come only from environment variables (`VPOFA_API_KEY`,
  `VPOFA_API_SECRET`, `VPOFA_EXEC_TOKEN`). Never put keys in files or in
  the UI. Withdrawal permission is never requested.
- Models load only from `vpofa_models/` with a matching SHA-256 sidecar.

## Baseline evidence on real data (v4.6)

`results/baseline_multi_year.json` holds the VP rule without ML on frozen
Binance USDT-M data from 2021-01 to 2026-11 (5 years, 4 datasets, zero gaps):

| Dataset | Bars | Trades (0 / 0.14 / 0.30%) | Net return (0 / 0.14 / 0.30%) |
|---|---|---|---|
| BTC/USDT 4h | 12,960 | 158 / 150 / 77 | -20.18% / -20.46% / -20.77% |
| BTC/USDT 1h | 51,840 | 2,334 / 231 / 209 | +100.30% / -5.27% / -14.92% |
| ETH/USDT 4h | 12,960 | 93 / 91 / 89 | -8.28% / -9.56% / -11.36% |
| ETH/USDT 1h | 51,840 | 371 / 74 / 69 | +11.47% / -15.37% / -14.91% |

Conclusion: the baseline rule shows **no edge after costs** on any of the
four datasets. Positive zero-cost results on 1h do not survive realistic
costs, and every 5-year run reaches the 20% drawdown halt. The sample is
long, but a negative result is a fact about this rule, not a promise about
other rules. Do not assume the baseline is profitable before training ML.

## Data warnings and limits

- Order flow from OHLCV is an estimate (`OHLCV_PROXY`), not real order flow.
  When Binance `taker_buy_volume` is present and valid, buy/sell volume is
  `TRADE_DERIVED`.
- Data validation reports errors and warnings; it does not silently repair
  data. Gaps are not filled.
- Weaknesses and limits of the strategy and backtest are listed in
  `STRATEGY_SPEC.md` sections 3 and 10.
