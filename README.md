# VPOFA

## About

VPOFA is a research and education platform for studying cryptocurrency market structure with volume profile, OHLCV-derived order-flow proxies, machine-learning filters, walk-forward validation, and a Streamlit dashboard. It helps inspect possible LONG and SHORT setups; it does not promise profitability or provide a ready-made trading edge.

The project supports paper trading and Binance testnet execution only. Live-money trading is deliberately not supported.

## Main components

| File | Purpose |
| --- | --- |
| `ml_dashboard.py` | Streamlit dashboard for data, signals, training, monitoring, paper trades, and backtests. |
| `ml_pipeline.py` | Volume profile, features, labels, walk-forward training, drift monitoring, and backtesting. |
| `decision_engine.py` | Shared LONG/SHORT/NO-TRADE decision logic used by the dashboard and backtester. |
| `storage.py` | SQLite storage for users, paper trades, training runs, and audit events. |
| `execution_service.py` | Separate paper/testnet execution service with risk controls and reconciliation. |
| `fetch_binance_data.py` | Frozen Binance kline download and checksum utilities. |
| `tests/` | Offline regression and safety tests. |

## Install and run

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q
python3 -m streamlit run ml_dashboard.py
```

Optional packages are checked at runtime for ensemble models, SHAP, online learning, and the autoencoder. The core VPOFA path remains usable without those optional components.

## Research limits

The strategy is not a claim of profitability. Backtests use next-bar-open entries, configurable commission and slippage, one position at a time, and simplified flat funding. Fewer than 30 trades produces a small-sample warning and bootstrap confidence intervals. The final model may fall back to in-sample scores when out-of-fold scores are unavailable; those results must not be treated as unbiased evaluation.

The exact current rules and audit findings are documented in [`STRATEGY_SPECIFICATION.md`](STRATEGY_SPECIFICATION.md). API keys are read from environment variables only; never commit credentials or local databases.
