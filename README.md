# VPOFA v4.3.2

## About

VPOFA is a research and education platform for studying cryptocurrency market structure with volume profile, OHLCV-derived order-flow proxies, machine-learning filters, walk-forward validation, backtesting, and a Streamlit dashboard. It can also run a separate paper/testnet execution service with explicit risk controls.

The project is intended for research, testing, and learning. It does not promise profitability, does not ship a ready-made trading model, and must not be used for live-money trading. Train and evaluate models on your own data, inspect the validation reports, and keep automatic execution disabled until the paper and testnet paths have been independently verified.

## What is included

- **Dashboard:** `ml_dashboard.py` provides data loading, volume-profile signals, ML training, drift monitoring, paper-trade records, and backtests.
- **Research pipeline:** `ml_pipeline.py` contains features, labels, purged walk-forward training, model persistence, and cost-aware backtesting.
- **Decision layer:** `decision_engine.py` shares the decision rule between the live dashboard and backtester.
- **Forecast layer:** `kronos_engine.py` and `vendor/kronos/` provide the optional forecast integration documented in `KRONOS_INTEGRATION.md`.
- **Execution service:** `execution_service.py` is a separate HTTP service restricted to paper mode or Binance USDⓈ-M testnet. Live mode is rejected by the code.
- **Data tools:** `fetch_binance_data.py` downloads and freezes public Binance monthly klines with checksums.
- **Arm comparison:** `compare_arms.py` compares the configured research arms on frozen data and writes reports to `results/`.
- **Tests:** `tests/` contains offline tests for the pipeline, dashboard, storage, execution safety, data freezing, and forecast integration.

## Requirements

Use Python 3.12 when possible. The project requires the packages listed in `requirements-dev.txt`, which includes the dashboard, data, ML, and test dependencies. PyTorch and the additional forecast packages are listed separately in `requirements-kronos.txt`.

## Installation

Run commands from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements-dev.txt
```

For the optional forecast layer, install CPU PyTorch and the forecast dependencies:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-kronos.txt
```

For reproducible dependency versions, review `constraints.txt` before applying it to the environment. Do not install credentials or secrets from a file in the repository.

## Run the tests

```bash
.venv/bin/python -m pytest tests -q
```

The tests use temporary databases and fake exchange/predictor components. They do not place live orders. A warning is not the same as a passing performance claim; inspect the test output and research reports separately.

## Run the dashboard

```bash
.venv/bin/python -m streamlit run ml_dashboard.py
```

Open the local Streamlit URL shown in the terminal. On first launch, the dashboard asks you to create the owner account. User data is stored in SQLite; set `VPOFA_DB_PATH` if you need a different database location.

The dashboard can fetch public market data through its configured providers. It removes the open candle before analysis and uses the closed history for volume-profile features and decisions. Automatic execution is off by default.

## Freeze Binance data

The downloader writes under `data/binance/` and records checksums:

```bash
.venv/bin/python fetch_binance_data.py \
  --symbols BTCUSDT ETHUSDT \
  --timeframe 4h \
  --start 2024-01
```

The supplied repository includes frozen BTCUSDT and ETHUSDT 4-hour data and the associated manifests/checksums. Treat those files as research inputs, not as a guarantee that the strategy works in production.

## Compare research arms

Run the baseline arm without the optional forecast layer:

```bash
.venv/bin/python compare_arms.py --arms A
```

Run the configured comparison with frozen data:

```bash
.venv/bin/python compare_arms.py --arms A B C D --bars 1500
```

Arm availability depends on the installed optional packages and local forecast assets. Reports are written under `results/` and should be interpreted as research evidence only. The project documentation explicitly avoids making an edge or profit claim.

## Run the execution service safely

Start the service in paper mode, which is the default:

```bash
.venv/bin/python execution_service.py
```

The default bind address is `127.0.0.1:8787`. Check health without authentication:

```bash
curl http://127.0.0.1:8787/health
```

The service exposes read endpoints such as `/health`, `/state`, `/trades`, `/audit`, `/metrics`, and `/reconcile`. Mutating endpoints include `/orders`, `/mark`, `/close`, `/kill`, `/unlock`, and `/reconcile`; authenticated headers are required where documented in `execution_service.py`.

Paper-mode defaults include a maximum risk of `$50` per trade, a maximum position notional of `$500`, one open position, a `$100` daily loss limit, a 1% price-deviation limit, six orders per minute, 0.1% fee per side, and 5 bps adverse paper slippage. Review these values before any testnet use.

### Testnet mode

Testnet mode requires all of the following:

```bash
export VPOFA_EXEC_MODE=testnet
export VPOFA_EXEC_APPROVE_TESTNET=YES
export VPOFA_API_KEY='your-binance-testnet-key'
export VPOFA_API_SECRET='your-binance-testnet-secret'
export VPOFA_EXCHANGE=binanceusdm
.venv/bin/python execution_service.py
```

Use Binance USDⓈ-M testnet symbols such as `BTC/USDT`. Never put real keys in the repository, README, `.env` files committed to Git, issue comments, or shell history. Live mode is not supported and is rejected by the service.

## Environment configuration

Copy `.env.example` to a private deployment environment or export variables in the shell. The file is a reference only and contains no credentials. The execution service generates a local token in `data/execution_token.txt` when `VPOFA_EXEC_TOKEN` is not supplied; that file is ignored by Git.

Important variables include:

| Variable | Purpose | Safe default |
| --- | --- | --- |
| `VPOFA_EXEC_MODE` | `paper` or `testnet` | `paper` |
| `VPOFA_EXEC_HOST` / `VPOFA_EXEC_PORT` | Bind address and port | `127.0.0.1` / `8787` |
| `VPOFA_EXEC_TOKEN` | Client authentication token | Generated locally if absent |
| `VPOFA_EXEC_ADMIN_TOKEN` | Admin/kill-switch authentication | Empty; set privately |
| `VPOFA_DB_PATH` | Dashboard SQLite path | Project data directory |
| `VPOFA_EXEC_DB` | Execution-service SQLite path | `data/execution.db` |
| `VPOFA_EXEC_URL` | Dashboard execution-service URL | Unset |
| `VPOFA_AUTO_EXECUTE` | Dashboard execution switch | Off unless `YES` |
| `VPOFA_API_KEY` / `VPOFA_API_SECRET` | Testnet credentials | Unset |

## Limitations and safety boundaries

- Backtests use modeled fees, slippage, and simplified funding/margin assumptions; they are not exchange fills.
- Out-of-sample evidence depends on enough historical data, correct candle closure, and valid walk-forward splits.
- Small trade counts produce noisy results and wide uncertainty; no performance conclusion should be drawn from a small sample.
- The execution service is not a live trading system. It supports paper mode and a guarded Binance testnet path only.
- Keep auto-execution disabled until the dashboard, service, reconciliation, protective orders, and testnet behavior have been independently checked.
- Never commit API keys, secrets, databases, generated model files, or local execution tokens.

See `CODE_REVIEW.md`, `V4.3.1_FIX_PLAN.md`, and `KRONOS_INTEGRATION.md` for the supplied technical review and research notes.
