"""
VPOFA v7 — production-grade ML trading system for crypto perpetual futures.

v7.0.0 takes the strong research/backtesting core of v6.1.0 and upgrades it
into a production-ready live + paper trading framework with conservative
safety defaults. See CHANGELOG.md for the full changelog.

Architecture overview (see docs/architecture.md for details):
  - vpofa6.config        — central config + pydantic-settings env loader
  - vpofa6.features      — causal feature engineering (no look-ahead)
  - vpofa6.labels        — cost-adjusted triple-barrier labels
  - vpofa6.cv            — purged walk-forward CV with in-fold feature selection
  - vpofa6.model         — calibrated CatBoost + fold metrics
  - vpofa6.train         — champion/challenger promotion + drift-triggered retrain
  - vpofa6.costs         — fee + spread + slippage + funding cost model
  - vpofa6.backtest      — honest backtester (next-bar execution, funding,
                            size-dependent slippage, liquidation, partial fills)
  - vpofa6.portfolio     — portfolio-level risk manager
  - vpofa6.sizing        — realized-payoff Kelly sizing (regime-conditioned)
  - vpofa6.ledger        — persistent trade ledger (Pydantic-validated)
  - vpofa6.funding       — live + historical funding rate fetch
  - vpofa6.universe      — point-in-time crypto perp universe
  - vpofa6.data          — point-in-time OHLCV fetch (parquet cache)
  - vpofa6.monitor       — read-only state monitor CLI
  - vpofa6.live          — live data / paper / real execution layer (NEW)
  - vpofa6.security      — model file security + Pydantic schemas (NEW)
  - vpofa6.observability — structured logging + audit trail + metrics (NEW)
  - vpofa6.alerts        — Telegram / Discord / Slack / email (NEW)

Operating modes (safest → most dangerous):
  - research   : backtests, training, offline analysis (default)
  - paper      : live data + simulated execution (no real orders)
  - testnet    : exchange testnet with real API keys (no real money)
  - live       : REAL MONEY — requires --live flag AND
                 VPOFA6_CONFIRM_LIVE_TRADING=yes env var

Safety invariants enforced everywhere:
  1. Default mode is research/paper. Live requires explicit confirmation.
  2. No real order may be sent without pre-trade risk checks.
  3. All orders use idempotent client order IDs.
  4. Reconciliation halts trading if internal ledger disagrees with exchange.
  5. Kill switch (manual + automatic) is always available.
  6. Stale data / stale model / volatility halts block new entries.
  7. Model files are checksummed + signed; untrusted loads require explicit flag.
"""

__version__ = "7.0.0"
