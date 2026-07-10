# Installation

vpofa6 v7.0.0 requires Python 3.11 or 3.12.

## From source (recommended for development)

```bash
git clone https://github.com/vpofa6/vpofa6.git
cd vpofa6

# Create a virtualenv
python3.11 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install with all extras
pip install -e ".[dev,onnx,alerts,docs]"

# Install pre-commit hooks
pre-commit install
```

## From PyPI (when published)

```bash
pip install vpofa6[onnx,alerts]
```

## Docker

```bash
# Build the image
docker build -t vpofa6:7.0.0 .

# Run a backtest in research mode
docker compose --profile research run --rm vpofa6-research \
    backtest --symbol BTC/USDT --timeframe 1h --bars 5000

# Paper trading
docker compose --profile paper up vpofa6-paper

# Live trading (requires .env configured)
docker compose --profile live up vpofa6-live
```

## Verification

After installation, verify the install:

```bash
python -c "import vpofa6; print('vpofa6', vpofa6.__version__)"

# Run the test suite
pytest tests/ -v

# Smoke test the CLI
vpofa6 --help
vpofa6-monitor --help
vpofa6-paper --help
vpofa6-live --help
```

## Dependencies

Core:
- pandas, numpy, scipy, scikit-learn — data + ML
- catboost — gradient boosting
- optuna — hyperparameter optimization
- pyarrow — Parquet IO
- ccxt — exchange API client

v7 new:
- pydantic, pydantic-settings — typed config + validation
- structlog — structured logging
- tenacity — retry with backoff
- httpx — async HTTP for alerts
- websockets — WebSocket support (ccxt.pro)

Optional:
- onnx, onnxruntime, skl2onnx — ONNX model export/inference
- requests — for alert channels

## Configuration

Copy `.env.example` to `.env` and edit:

```bash
cp .env.example .env
# Edit .env — at minimum set VPOFA6_MODE and VPOFA6_EXCHANGE
```

See [docs/configuration.md](docs/configuration.md) for every setting.

## Troubleshooting

### `ModuleNotFoundError: ccxt`
Install ccxt: `pip install ccxt>=4.2`

### `pydantic_core._pydantic_core.ValidationError` on startup
A required env var is missing or invalid. Check the error message — it names
the field. For live mode, you must set `VPOFA6_CONFIRM_LIVE_TRADING=yes`,
`VPOFA6_API_KEY`, and `VPOFA6_API_SECRET`.

### `UnsafeModelLoadError` when loading a champion model
The model file's manifest is missing or doesn't verify. Either:
- Re-train the model so it gets a fresh signature: `vpofa6 train --symbol BTC/USDT --timeframe 1h`
- Or set `VPOFA6_MODEL_SIGNING_KEY` to the key used when the model was signed
- Or (DEV ONLY) set `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes` — never use in production

### Tests fail with "coverage of 80% not reached"
The CI gate requires 80% coverage. For local dev runs, use `--no-cov`:
```bash
pytest tests/ --no-cov -v
```
