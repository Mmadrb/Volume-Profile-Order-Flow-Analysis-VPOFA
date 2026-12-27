# VPOFA Strategy Specification and Phase One Audit

## Scope and status

This document describes the current non-forecast VPOFA strategy after Phase One cleanup. It records implemented behavior, not a recommendation and not evidence of profitability. Results require frozen, multi-symbol, out-of-sample testing before any performance conclusion.

## Data and causality

The dashboard removes the open candle before analysis. A decision at closed bar `i` uses OHLCV and derived order-flow values through `i`. Historical volume profiles use the rolling window ending at `i`; future bars are not included in the profile used for that decision.

The default profile uses up to 200 bars and 80 price bins. Each candle's volume is allocated across the bins overlapped by its high-low range. POC is the center of the highest-volume bin. Value area expands from POC toward the higher-volume adjacent side until approximately 70% of profile volume is included; its boundaries are VAH and VAL. HVNs use scipy peak detection above the 60th percentile; HVZ bins are at or above the 90th percentile.

## Candidate rules

`generate_vp_signals` creates possible candidates when price is within one ATR of VAL, VAH, POC, or up to three HVNs. Near VAL, the direction is LONG; near VAH, SHORT; near POC, direction is LONG when price is above POC and SHORT otherwise; HVN direction is based on price relative to that level.

For LONG, the stop is normally one ATR beyond the level and is widened to 1.5 ATR from price when the level stop is too close. The target is the nearest qualifying POC or VAH above price, otherwise price plus 2.5 ATR. SHORT is symmetric using VAL/POC below price. Candidates require at least 0.5 ATR risk, at least 1 ATR reward, and an R:R between 1.5 and 8. The base signal size multiplier is 0.7.

`decision_engine.decide_bar` rejects invalid directions and, when a valid model exists, rejects scores below `min_ml_score` (default 0.55). Score buckets map to size multipliers of 0.50 at 0.55, 0.75 at 0.65, and 1.00 at 0.80, capped by the signal size. With no valid model, the VP signal's size is used. Conflicting approved LONG and SHORT candidates are ranked and only the stronger side is retained.

## Labels, training, and backtest

Labels choose the best-R:R VP signal for each closed bar; if none exists, they use a POC-side fallback with 1.5 ATR stop and 2.5 ATR target. The forward horizon is 10 bars. If stop and target are both touched in one bar, stop is checked first. Labels include TP-hit, soft, three-class, return, and direction variants.

Training uses purged expanding walk-forward splits with defaults of five folds, a ten-bar embargo, 200 minimum training bars, and 50 minimum test bars. Out-of-fold scores are preferred in backtests. If fewer than ten OOF scores exist, the implementation falls back to model predictions over the matrix; this is optimistic and must be reported as in-sample evaluation.

Backtests enter at the next bar open, use one position at a time, charge commission and slippage on both legs, apply flat timeframe-dependent funding, and close positions at stop, target, or liquidation threshold. Margin and funding are simplified; historical funding, maintenance margin, and exchange microstructure are not modeled.

## Sizing and execution

The decision layer produces a fractional size factor, not a direct quantity. Correlation and portfolio-risk controls can reduce it. The separate execution service applies max-risk, max-notional, symbol, price-deviation, rate, daily-loss, kill-switch, and protective-order checks. It is paper/testnet only.

## Leakage and unresolved limitations

The causal VP and label alignment are tested, but users must use closed candles. The autoencoder path can learn distributional information before fold splitting and needs separate leakage review. Ensemble metrics need independent validation. The in-sample fallback is not a valid OOS estimate. Sparse signals, simplified financing, paper-dashboard bookkeeping, and the absence of a frozen multi-symbol experiment remain limitations.

## Phase One storage migration

`storage.init_db()` creates the current unrelated tables and then executes `DROP TABLE IF EXISTS kronos_forecasts`. The operation is idempotent and intentionally narrow: users, paper trades, training runs, and audit events are preserved. Existing databases are therefore cleaned on the next normal initialization without deleting unrelated application data.
