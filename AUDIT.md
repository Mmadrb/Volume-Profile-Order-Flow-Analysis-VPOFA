# VPOFA Repository and Strategy Audit (v4.4, 27 December 2026)

Scope: the whole `VPOFA v4.0/` folder after the v4.3.1 fixes and the v4.4
platform changes. This audit is the Phase One deliverable. It records what
exists, what was verified, what is weak and what is still a limitation.

## 1. Repository inventory (after v4.4)

| File | Role |
|---|---|
| `data_layer.py` | Central OHLCV data layer. Validation, raw vs processed storage, SHA-256 data version, order-flow provenance labels. |
| `exchange_gateway.py` | Read-only exchange access (public OHLCV, optional read-only account). Live trading blocked. |
| `fetch_binance_data.py` | Public Binance monthly kline downloader with checksum, gaps report, frozen CSV and data hash. |
| `ml_pipeline.py` | Legacy feature matrix, labels, walk-forward LightGBM training, drift monitor and v4.3.1 backtest. Kept for existing tests and legacy tooling. |
| `decision_engine.py` | Shared legacy ML decision function (`decide_bar`) and paper/testnet execution hand-off. |
| `regime_engine.py` | Causal regime features, trailing heuristic labels, Rule / LightGBM / Gaussian HMM detectors, walk-forward evaluation and metrics. |
| `strategy_engine.py` | Explicit strategy rules, cost model, risk limits, fixed-fractional sizing and the final decision combination. |
| `research_engine.py` | Backtester, arms A/B/C/D experiment runner, cost sensitivity, multi-timeframe alignment, experiment summaries. |
| `research_agent.py` | AI research agent workflow, approval gates and markdown report builder. |
| `storage.py` | SQLite: users, paper trades, training runs, audit log, experiment registry, approvals. |
| `execution_service.py` | Separate process for paper/testnet orders with hard risk limits. No live mode. |
| `ml_dashboard.py` | Streamlit dashboard with 8 pages. |
| `tests/` | Pytest suite (offline; fake exchange, synthetic data). |
| `STRATEGY_SPEC.md` | Exact strategy specification and leakage review. |

Removed in v4.4: the external forecast layer and its files, vendor code,
test file, requirement file and docs. `storage.init_db()` drops the old
forecast table on migration.

## 2. Architecture

- Streamlit dashboard talks to SQLite (storage) and computes or loads research data.
- Research data path: `data_layer` -> `regime_engine` -> `research_engine` -> `research_agent`.
- Strategy path: `strategy_engine` (rules, costs, risk) -> `research_engine.run_regime_backtest`.
- Execution path (separate process): `decision_engine.send_decision_to_execution` -> `execution_service` (paper/testnet only).
- API keys: environment variables only. No key is stored in source or config.

## 3. Existing data and provider integrations

- `fetch_binance_data.py`: public data files from data.binance.vision, monthly klines, SHA-256 checksum check per zip, gaps listed and not filled, frozen CSV plus meta JSON and data hash. Frozen files exist for BTCUSDT and ETHUSDT at 4h in `data/binance/frozen/um/`.
- `exchange_gateway.py`: ccxt public OHLCV (read-only), optional read-only account balance with keys from `VPOFA_API_KEY`/`VPOFA_API_SECRET`. Testnet orders remain in `execution_service.py` with `VPOFA_EXEC_APPROVE_TESTNET=YES`. Live stage raises `LiveTradingDisabled`.
- Data files include `taker_buy_volume` (Binance kline field). When present and valid, `data_layer.prepare_ohlcv` uses it for buy/sell volume and labels those order-flow fields `TRADE_DERIVED`. Without it, flow is estimated from candle shape and labelled `OHLCV_PROXY`. Missing fields are `UNAVAILABLE`. Estimates are never presented as real order flow.

## 4. Volume Profile and order flow audit

- Profile: 80 equal bins over the window's low-high range; each bar's volume spread uniformly across its range. POC = max-volume bin. Value area = 70% of volume expanding from POC by the larger neighbour. HVN = local peaks. VAH/VAL = value-area edges.
- Causal? Yes: window `[i-199..i]` only; same engine for live, labels, features and both backtests. Verified by causal tests.
- Order-flow features (delta, CVD, imbalance, absorption, stacked imbalance, divergence) are OHLCV proxies. They are not real trade-level order flow. Real buy/sell direction from Binance taker-buy data is available in frozen klines and is used when present.
- Weak point: uniform volume distribution inside a candle is an assumption. A more accurate profile needs trade or lower-timeframe data.

## 5. Strategy and risk audit

The exact rule is in `STRATEGY_SPEC.md`. Summary of findings:

1. The VP level rule trades every touch of VAL/VAH/POC/HVN within 1 ATR. It has no trend, volatility or cost context of its own.
2. Stops and targets are ATR and level based; the minimum R:R is 1.5, but the target is often the near POC/VA edge, so realised R:R is often low.
3. The earlier backtest report showed the rule lost money on BTC and ETH 4h after realistic costs, and even at zero cost (within a chance range). The platform does not assume the rule is profitable.
4. The legacy ML score is not a probability: labels are `tp_hit` (about 20% positive) and class balancing pushes scores toward 50%. The 0.55 cutoff rejects almost all signals. The old dashboard showed accuracy and IC as headline numbers; AUC is the right ranking metric for this label.
5. Empty/constant features (including groups that need external data) were fed to the legacy model. `feature_group_report` now reports them, but the legacy trainer does not drop them automatically.
6. Overfitting signal in the report: AUC 0.84-0.85 in-sample vs 0.59/0.56 out-of-sample; low volatility alone scored 0.64/0.61. A volatility baseline must be shown next to any model.
7. The regime layer is a new hypothesis. Rule labels are trailing heuristics. LightGBM learns a smoother version of them. HMM states are unsupervised and mapped to regime names after fitting. None of these is evidence of trading value by itself.

## 6. Leakage and execution audit

Guarded and covered by tests:

- Features at `t` use data at or before `t` (ML legacy and regime features). No centered windows.
- Walk-forward splits are chronological with an embargo gap; early stopping and calibration use inner slices only.
- HMM uses forward filtering only (past rows do not change).
- Higher-timeframe regime is attached only after the higher-timeframe bar closes.
- Open candles are flagged and dropped from prepared data.
- Backtest entry is the next bar close (the same rule as paper), net of fees, slippage and flat funding; the entry bar is not marked; equity reconciles with trade net PnL.

Remaining assumptions and limitations:

- Stop checked before target inside a bar (conservative); gap-through-stop fills at the stop price, not the gapped open.
- Uniform volume inside candles; order flow is a proxy unless taker-buy data is used.
- Flat funding and simplified margin; no liquidation-engine model (equity below 10% of initial closes the position).
- One position at a time, all-or-nothing fills in the research backtest.
- BTC and ETH are correlated; they are not independent evidence.
- Execution service paper/testnet path is tested with a fake exchange; the real testnet path needs keys and network.

## 7. Tests and known limitations

- The suite covers data integrity, provenance, causality, leakage, walk-forward, regime models, calibration, costs, PnL reconciliation, stop/target logic, sizing, risk limits, order lifecycle and dashboard rendering.
- The real exchange testnet path and long multi-year runs are not tested in this environment.
- Dashboard visual layout is checked by Streamlit AppTest for exceptions and page presence, not by a human visual review.
- Data quality: `data/` is runtime data and is not shipped.

## 8. Verdict carried into v4.4

- Do not trade the current rule as-is.
- Do not add a more complex model unless it beats the baseline out of sample, after costs, with enough trades.
- Test new entry rules at zero cost first and keep the last year of data as one final holdout.

## 9. Review round 3 (v4.6, 29 December 2026)

Scope: the reviewer's P0/P1 items after the 7.2/10 review. No new model or
agent was added. The trading rule did not change.

### Fixed in this round

| Item | Result |
|---|---|
| Shadow Mode did not exist | Built. One admin-started challenger runs in Shadow Mode next to the champion. The Trading Runner evaluates the champion arm and the challenger arm on the same forward bars, with the same rule, capital, risk config and cost model, in a separate ledger (`shadow_trades`). No order is sent. The `shadow_evidence` gate now reads this ledger and needs 100 closed challenger shadow trades, 30 closed champion-arm shadow trades, and higher net PnL and expectancy per trade after costs. |
| Paper equity history was not stored | The runner writes one row to `equity_snapshots` after every cycle. The dashboard draws the continuous Paper Equity chart from it. |
| Baseline profitability was weakly evidenced | 5 years of real Binance USDT-M data (2021-01..2026-11, BTC and ETH, 1h and 4h, zero gaps, checksums verified) were backtested with the baseline VP rule without ML. Result file: `results/baseline_multi_year.json`. |
| Position-count contract mismatch | One account-wide position cap: `StrategyRiskConfig.max_account_positions = 1`; `max_open_positions` is only a read-only alias. Docs and launch commands use `VPOFA_EXEC_MAX_OPEN_POSITIONS=1`, `VPOFA_EXEC_MAX_POSITION_USD=10000`, `VPOFA_EXEC_MAX_RISK_USD=100` (1% of 10000 USD = 100 USD). The runner warns when an Execution limit is below the strategy setting. |
| Training schedule outside the system | `deploy/vpofa-learning.service` and `.timer` run the Learning Job weekly (Sunday 02:00 UTC). Data collection stays continuous in the runner. |
| Full test run not confirmed | In this environment: `pip install -r requirements-dev.txt` then `pytest tests -q` gives **112 passed** in 71.98 s (all 15 test files, dashboard tests included). |

### Baseline result (no ML, costs 0 / 0.14 / 0.30% round trip)

| Dataset | Bars | Trades | Net return |
|---|---|---|---|
| BTC/USDT 4h | 12,960 | 158 / 150 / 77 | -20.18% / -20.46% / -20.77% |
| BTC/USDT 1h | 51,840 | 2,334 / 231 / 209 | +100.30% / -5.27% / -14.92% |
| ETH/USDT 4h | 12,960 | 93 / 91 / 89 | -8.28% / -9.56% / -11.36% |
| ETH/USDT 1h | 51,840 | 371 / 74 / 69 | +11.47% / -15.37% / -14.91% |

Reading: the baseline VP rule shows no net edge after realistic costs on
any of the four datasets. Zero-cost 1h results do not survive costs, the
4h datasets lose at every cost level, and every 5-year run reaches the 20%
drawdown halt. The sample is now long enough to stop treating the baseline
as profitable. The next decision is about the rule itself, not about ML.

### Not verified yet (honest limits)

- Shadow Mode was tested with a deterministic detector, synthetic bars and
  the local paper Execution Service. A real 24/7 CCXT paper loop and a real
  Binance testnet session were not run here. The forward 100-trade shadow
  evidence does not exist yet; it needs months of live paper bars.
- Paper and shadow fills still use the next bar close as the simulated
  price. Live/testnet fills can differ. Cost sensitivity and testnet fills
  are the intended check.
- The dashboard changes were checked by Streamlit AppTest (page presence,
  stored values, no exceptions), not by a human visual review.
- The legacy modules (`ml_pipeline.py`, `decision_engine.py`, `ml_system.py`)
  are still kept (P2). No cleanup was done in this round.
- Auto-rollback to the previous champion is not implemented; a retired
  champion artifact is kept and can be re-activated by an admin through a
  new approval.
