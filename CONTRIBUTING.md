# Contributing

Contributions are welcome. This document explains the process.

## Development setup

```bash
git clone https://github.com/vpofa6/vpofa6.git
cd vpofa6
pip install -e ".[dev,onnx,alerts]"
pre-commit install
```

## Workflow

1. **Open an issue first** for non-trivial changes — discuss before coding.
2. **Fork the repo** and create a feature branch: `git checkout -b feat/my-feature`.
3. **Write tests** for every new behavior. Tests live in `tests/` mirroring the
   module structure (e.g. `vpofa6/live/risk_guard.py` → `tests/live/test_risk_guard.py`).
4. **Run the full test suite** before committing:
   ```bash
   pytest tests/ -v
   ```
5. **Ensure pre-commit passes**:
   ```bash
   pre-commit run --all-files
   ```
6. **Open a pull request** with a clear description of what + why.

## Code style

- **Line length**: 100 chars (enforced by black + ruff)
- **Formatting**: black
- **Linting**: ruff (E, W, F, I, B, C4, UP, N, SIM rules)
- **Type checking**: mypy (non-strict — we use it for catching obvious bugs, not enforcing annotations everywhere)
- **Imports**: isort (via ruff), `known-first-party = ["vpofa6"]`

## Testing requirements

- Every new module MUST have a test file in the corresponding `tests/` subdir.
- Every bug fix MUST have a regression test.
- Coverage gate is 80% (enforced in CI).
- Tests must be deterministic — no real network calls, no random seeds without
  explicit fixture.
- Use `@pytest.mark.live` for tests that need exchange access; these are
  skipped in CI by default.

## Commit conventions

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add OKX subaccount support
fix: prevent division by zero in size-dependent slippage
docs: add architecture diagram
test: cover reconciliation size-tolerance edge case
refactor: extract retry logic into helper
chore: bump catboost to 1.2.4
```

## Module organization

```
vpofa6/
├── __init__.py          # version + package docstring
├── settings.py          # pydantic-settings env config (v7)
├── config.py            # static constants (TF specs, fees, strategy)
├── universe.py          # point-in-time symbol universe
├── data.py              # OHLCV fetch (parquet cache)
├── funding.py           # funding rate fetch (live + historical)
├── features/            # causal feature engineering
│   ├── matrix.py
│   ├── vp_rolling.py
│   ├── orderflow.py
│   └── technical.py
├── labels.py            # triple-barrier labels
├── cv.py                # purged walk-forward CV
├── model.py             # CatBoost + calibration
├── train.py             # champion/challenger + drift-triggered retrain
├── costs.py             # fee + spread + slippage + funding model
├── backtest.py          # v6.1 backtester (backward compat)
├── backtest_v7.py       # v7 backtester (next-bar, full metrics)
├── portfolio.py         # portfolio risk manager
├── sizing.py            # realized-payoff Kelly sizing
├── ledger.py            # persistent trade ledger
├── monitor.py           # read-only state monitor CLI
├── cli.py               # main CLI (vpofa6)
├── live/                # live/paper execution (v7 NEW)
│   ├── exchange_client.py
│   ├── data_stream.py
│   ├── market_state.py
│   ├── realtime_features.py
│   ├── paper_broker.py
│   ├── broker.py
│   ├── order_manager.py
│   ├── position_manager.py
│   ├── reconciliation.py
│   ├── risk_guard.py
│   ├── execution_engine.py
│   ├── paper_cli.py     # vpofa6-paper
│   └── live_cli.py      # vpofa6-live
├── security/            # model + schema security (v7 NEW)
│   ├── schemas.py       # Pydantic models for everything
│   └── model_loader.py  # signed model loading
├── observability/       # logging + audit + metrics (v7 NEW)
│   ├── logging.py
│   ├── audit.py
│   └── metrics.py
└── alerts/              # alert channels (v7 NEW)
    └── notifier.py
```

## Adding a new exchange

1. Add the exchange name to `EXCHANGE_COSTS` in `config.py` (fees + funding cadence).
2. Add it to `DEFAULT_EXCHANGE_ORDER`.
3. Add the perp symbol mapping in `universe._venues()`.
4. Test via `vpofa6-paper --exchange <new> --symbols BTC/USDT`.

## Adding a new alert channel

1. Add a `send_<channel>` async function in `alerts/notifier.py`.
2. Add a `has_<channel>` flag to `AlertDispatcher.__init__`.
3. Wire it into `AlertDispatcher.dispatch()`.
4. Add env vars to `settings.py` and `.env.example`.
5. Test the alert flow with a test event.

## Release process

1. Update `__version__` in `vpofa6/__init__.py`.
2. Update `CHANGELOG.md` with the new version's changes.
3. Tag: `git tag v7.0.1`.
4. Build: `python -m build`.
5. Publish (when ready): `twine upload dist/*`.

## Questions?

Open a GitHub issue with the `question` label.
