# VPOFA v4.3.1 (Kronos integration)

## About

VPOFA is a tool for studying cryptocurrency markets. It looks at trading
volume, price movement, and order-flow information to help identify possible
buy and sell setups. It also includes optional machine-learning forecasts,
backtesting, and a dashboard for viewing the results.

The project is intended for research and education. It does not guarantee
profits, and it does not include a ready-made trading model. You must train
your own model using your own data. The execution service supports paper
trading and Binance testnet only; live-money trading is not supported.

## Files

| File | Purpose |
| --- | --- |
| `ml_dashboard.py` | Streamlit dashboard (data, signals, ML training, backtest, Kronos, decisions, auto-execute). |
| `ml_pipeline.py` | Features, labels, walk-forward training, backtest, drift monitor, model save/load. |
| `decision_engine.py` | One shared decision rule (`decide_bar`) for live cards and backtest. |
| `kronos_engine.py` | Kronos forecasts, 12 forecast features, cache, evaluation, calibration. |
| `storage.py` | SQLite helpers (`kronos_forecasts` table and settings key). |
| `execution_service.py` | Separate process: paper/testnet orders, protective orders, reconcile, metrics. |
| `fetch_binance_data.py` | Binance monthly kline downloader with checksum and SHA-256 data hash. |
| `vendor/kronos/` | Kronos source (MIT license). |
| `tests/` | Pytest suite (fake Kronos predictor and fake exchange; no network). |

## Install and run

```bash
# from the workspace root
.venv/bin/pip install -r "VPOFA v4.0/requirements-dev.txt"
.venv/bin/pip install -r "VPOFA v4.0/requirements-kronos.txt"
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# optional: exact tested versions
.venv/bin/pip install -r "VPOFA v4.0/constraints.txt"

# tests
.venv/bin/python -m pytest "VPOFA v4.0/tests" -q

# dashboard
.venv/bin/python -m streamlit run "VPOFA v4.0/ml_dashboard.py"
```

Kronos is off by default (`use_kronos=False`). The default path behaves
like v4.2.

## Models and keys

- Trained models go to `vpofa_models/`. Each save writes `<file>.sha256`.
  `TrainedModel.load(path)` checks the SHA-256 and refuses a file outside
  `vpofa_models/` (or an explicit `trusted_dir`). Joblib files are still
  pickle-based: load only files you made.
- API keys come from environment variables only (`VPOFA_API_KEY`,
  `VPOFA_API_SECRET` for testnet, `VPOFA_EXEC_TOKEN` for the execution
  service). The dashboard shows only the last 4 characters. Never put keys
  in a file or in the UI.
- Execution stays paper/testnet only. Testnet needs
  `VPOFA_EXEC_APPROVE_TESTNET=YES`. There is no live-money mode.

## Kronos time and cache

Measured on 2 CPU cores with `Kronos-mini`, 400-bar lookback, 10-bar
forecast, 1 sample: about **0.7 s per bar**. The cost grows with the sample
count: 8 samples is about 8 times one sample. A first run over 600 candles
therefore takes minutes, not seconds. Forecasts are cached per bar under
`data/kronos_cache/`; the cache key includes a hash of the OHLCV window and
the forecast settings, so a cached run is near-instant. Do not forecast on
an open candle: the dashboard drops it and says so.

## Data

Download frozen Binance history (kept out of git):

```bash
.venv/bin/python "VPOFA v4.0/fetch_binance_data.py" --symbols BTCUSDT ETHUSDT --timeframe 4h --start 2024-01
```

Output goes to `VPOFA v4.0/data/binance/` with a SHA-256 data hash.
`data/` is ignored by git and is not in the code archive.

## Execution service

```bash
.venv/bin/python "VPOFA v4.0/execution_service.py"
```

HTTP API: `GET /health`, `/state`, `/trades`, `/audit`, `/metrics`,
`/reconcile`; `POST /orders`, `/mark`, `/kill`, `/unlock`, `/reconcile`.
Orders use the states PENDING, OPEN, CLOSED, FAILED, CANCELLED, UNKNOWN.
A PENDING row is written before the exchange call. Testnet entries place a
reduce-only stop and take-profit on the exchange. A stop failure closes the
position at once and sets the kill switch. `reconcile` runs at start and
compares rows with the exchange.

Supported testnet: Binance USDⓈ-M testnet (ccxt sandbox, symbol names like
`BTC/USDT:USDT`). The real-exchange path is not tested with live keys.

## Reports and limits

- Backtest PnL is net of entry and exit fees. The report says "simplified
  margin and flat funding": funding is not modelled from real history.
- Fewer than 30 trades gives a "small sample" warning and bootstrap 95%
  confidence intervals.
- The drift monitor uses PSI per feature group (fixed threshold 0.20).
- No edge claim is possible without many out-of-sample trades on real data.
  Read `V4.3.1_FIX_PLAN.md` section 2 for the full test plan.
