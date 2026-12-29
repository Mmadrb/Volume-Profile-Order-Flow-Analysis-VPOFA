# VPOFA Strategy Specification (v4.4)

This document describes the strategy exactly as implemented before any new
ML research. It answers the audit questions from Phase One and lists every
known bias, leakage risk and unrealistic assumption.

The strategy is a Volume Profile level rule (VP) on OHLCV bars. The regime
layer and the ML filter only permit or block a signal. They do not change
the entry, stop or target.

---

## 1. What generates a LONG signal?

At the close of bar `i`:

0. There must be at least `vp_window_bars = 200` valid closed bars with a
   finite positive ATR. Before that, the rule returns no signal (NO_TRADE).
   The backtest and the Trading Runner use the same minimum.
1. Build a Volume Profile (VP) from the last `vp_window_bars = 200` bars,
   bars `[i-199 .. i]`, with 80 equal price bins.
2. Compute the current ATR: average true range over 14 bars, smoothed by a
   10-bar simple moving average (`atr_smoothed`). If smoothing is off, use
   the raw 14-bar ATR.
3. A candidate LONG signal appears when the close is within **1.0 ATR** of:
   - **VAL** (value-area low), or
   - **POC** (point of control) and the close is above POC, or
   - any of the top three **HVN** (high-volume nodes) and the close is
     above that node.

Each candidate gets a stop and target (section 7). A candidate is kept only
if the filters in section 3 pass. If several candidates remain, the one with
the highest reward-to-risk ratio (R:R) is used.

## 2. What generates a SHORT signal?

The mirror of LONG:

- Close within 1.0 ATR of **VAH** (value-area high); or
- Close within 1.0 ATR of **POC** and below POC; or
- Close within 1.0 ATR of a top-three **HVN** and below that node.

Same filters. Same best-R:R selection.

## 3. What conditions invalidate a signal?

Strategy rule filters (always applied):

- ATR is missing, not finite or not positive.
- Risk (`|price - stop|`) or reward (`|target - price|`) is below `1e-9`.
- Risk is below `0.5 ATR`.
- Reward is below `1.0 ATR`.
- R:R is below `1.5` or above `8.0`.

Decision layer filters (research platform, `strategy_engine.decide_trade`):

- Regime does not allow the direction (default permissions in section 6 of
  the README table below).
- Regime is `UNCERTAIN` or confidence is below the threshold.
- Reward must be at least `3.0 x` the round-trip cost (`min_reward_cost_ratio`).
- Risk limits: kill switch, drawdown limit, daily loss limit, max open
  positions, exposure limit, symbol exposure limit, account position cap
  (`max_account_positions`, default 1 for the whole account) and account
  dollar risk cap (`max_account_risk_pct`, default 2% of total capital).
- Legacy ML filter (`decision_engine.decide_bar`): ML score below
  `min_ml_score` (default 0.55), or conflicting LONG and SHORT signals at
  the same bar (higher score wins).

Default regime permissions (a research hypothesis, not a proven rule):

| Regime | Allowed directions |
|---|---|
| TRENDING_UP | LONG |
| TRENDING_DOWN | SHORT |
| RANGING | LONG, SHORT |
| HIGH_VOLATILITY | none |
| UNCERTAIN | none |

## 4. How are POC, VAH and VAL calculated?

For a window of bars:

1. `p_min = min(low)`, `p_max = max(high)` over the window. Create 80 equal
   bins between them.
2. Each bar's volume is spread **uniformly** over its high-low range and
   added to every bin it overlaps (weight = overlap length / bar range).
   This is an approximation: real volume is not uniform inside a candle.
3. **POC** = center of the bin with the largest volume.
4. **Value area** = start at POC and add the larger of the next bin up or
   the next bin down until the volume reaches 70% of the total. **VAH** and
   **VAL** are the upper and lower edges of that area.
5. **HVN** = local peaks in the profile (`scipy.signal.find_peaks` with
   height at the 60th percentile and distance 3 bins). **HVZ** = bins at or
   above the 90th percentile.

## 5. Is Volume Profile calculated without future information?

Yes. For bar `i`, the profile uses only bars `[i-199 .. i]`. The same
function is used in labels, features, backtest and the live cards. The
live path must pass closed candles only.

## 6. How are entries executed?

- The signal is computed at the **close** of bar `i`.
- Entry is at the **close of bar `i+1`** (the next bar). This is the same
  rule in the backtest and in paper: the price is only known when that bar
  closes. The entry bar is not used to check stop or target; the position is
  managed from bar `i+2` on.
- Adverse slippage is added: `abs(Normal(0, 5 bps * close))`. Add it for LONG,
  subtract it for SHORT.
- The entry is skipped if the fill is outside the stop-target range (gap).
- One position at a time in the research backtester.

## 7. How are SL and TP determined?

For LONG (SHORT mirrors the sign):

- Initial stop = `level_price - 1.0 ATR`.
  If that stop is `>= price - 0.5 ATR`, use `price - 1.5 ATR` instead.
- Target options:
  - POC, if `POC > price + 0.3 ATR`;
  - VAH, if `VAH > price + 0.3 ATR`;
  - `price + 2.5 ATR` (always present).
- Target = the **nearest** valid target option.
- The ATR rule (`atr_stop_signal`) is an alternative research rule: stop at
  1.5 ATR, target at 2.5 ATR.

## 8. How is position size calculated?

Research platform (`strategy_engine.position_size`):

- Fixed-fractional risk: `risk_amount = equity * risk_per_trade_pct`
  (default 1%).
- `qty = risk_amount / |entry - stop|`.
- `notional = qty * entry`, capped at `equity * max_exposure_pct` (default
  100%). The cap scales qty and risk down together.
- Model confidence is **not** an input. A higher confidence never increases
  size.

Legacy ML pipeline (`ml_pipeline.apply_ml_filter`) still has
`score_to_size` scaling and portfolio-risk scaling for older tests. The new
research path does not use it.

## 9. How are transaction costs and slippage modelled?

- Default: 0.10% commission per side + 5 bps slippage per side = **0.30%
  round trip**. Research cost levels: 0.00%, 0.14%, 0.30%.
- Entry fee: notional x commission, taken from cash at entry.
- Exit fee: exit notional x commission.
- Slippage: adverse on entry and exit. It is in the fill price, not charged
  twice.
- Funding: flat `0.0001` per 8 hours of holding (4h bars: every 2 bars; 1h
  bars: every 8 bars). Real funding history is not used.
- Margin is simplified. There is no maintenance-margin or liquidation price
  model. The backtester closes a position if equity falls below 10% of the
  initial capital.
- PnL in the trade log is net: `gross - entry_fee - exit_fee - funding`.
  `capital - initial_capital == sum(net_pnl)` (reconciliation checked in
  tests and in every result).

### Fill-price assumption (backtest, paper and Shadow Mode)

- Signal at the close of bar `i`; entry at the **close of bar `i+1`** in the
  backtest, in paper and in both shadow arms. Adverse entry slippage is
  applied. The entry bar is not used to mark stop or target.
- This is a simulation model. In live or testnet execution, the price that
  can actually be filled after a bar closes can differ from that close
  (spread, latency, partial fills). The paper Execution Service applies
  adverse entry slippage (`VPOFA_EXEC_SLIPPAGE_BPS`, default 5 bps) and
  charges no exit slippage; the backtest adds slippage on both legs.
- Evaluate every rule at the 0.00%, 0.14% and 0.30% round-trip cost levels
  and compare them with real testnet fills before any live decision.

## 10. Hidden assumptions, look-ahead and leakage review

| # | Item | Status | Note |
|---|---|---|---|
| 1 | VP features use future bars | Checked | Past-only window `[i-199..i]`; covered by causal tests. |
| 2 | ML labels use future bars | Expected | Labels need the next `label_horizon` bars. They are targets, never features. |
| 3 | Gap between train and test | Guarded | Purged walk-forward splits with a 10-bar embargo. |
| 4 | Early stopping sees test fold | Fixed | Inner validation slice is cut from the end of the training fold and purged. |
| 5 | Regime features use centered windows or future data | Guarded | All rolling windows end at `t`. Causal tests fail on any future change. |
| 6 | Regime scalers or calibrators fit on test data | Guarded | Fit happens inside each training fold only. Calibration uses time-ordered inner folds. |
| 7 | HMM look-ahead | Guarded | Forward filtering only: posterior at `t` uses observations up to `t`. Future rows do not change past probabilities (tested). |
| 8 | Multi-timeframe merge leaks an open higher-timeframe bar | Guarded | An HTF bar is visible only at or after its close time (`open time + duration`). |
| 9 | Open candle used in live features | Guarded | Data layer flags it; `fetch_validated_ohlcv` and the dashboard drop it. |
| 10 | Entry at the signal bar close | Fixed | Entry at the next bar close in both backtest and paper; the entry bar is not marked. |
| 11 | Stop and target both touched inside one bar | Assumption | Stop is checked first (conservative). |
| 12 | Gap through stop/target | Limitation | Fill is at the stop or target price plus slippage; a large opening gap is not filled at the gapped open. |
| 13 | Intrabar path | Limitation | Only high and low are known; the exact intrabar order of events is unknown. |
| 14 | Uniform volume inside each candle | Limitation | VP shape and order-flow features are estimates from OHLCV. They are marked `OHLCV_PROXY`, not real order flow. |
| 15 | Funding and margin | Limitation | Flat funding, simplified margin. |
| 16 | ML score is a probability | Limitation | `tp_hit` is a rare event (about 20%) and training balances classes, so the raw score sits near 50%. It is not calibrated and 0.55 is arbitrary. |
| 17 | Regime labels are heuristic | Limitation | They come from trailing ADX/R2/ATR rules. The supervised model learns a smoother version of the heuristic. Its value must come from out-of-sample trading results. |
| 18 | Single position, no partial fills | Limitation | The research backtester holds one position and fills all-or-nothing. |
| 19 | Live account data in the backtest | Not claimed | Backtest numbers are simulated. |
| 20 | Two correlated assets | Limitation | BTC and ETH tend to move together and are not independent evidence. |
| 21 | Fill at the next bar close in paper/shadow vs live executable price | Limitation | The next close is a simulation assumption; live/testnet fills can differ (spread, latency, partial fills). Cost levels and testnet fills are used to bound the difference. |
| 22 | Shadow arms and the paper account | By design | Shadow arms run on their own simulated ledger and never send an order. Both arms use the same forward bars, rule, capital, risk config and cost model. |

## Decision outputs

Every decision is `LONG`, `SHORT` or `NO_TRADE` and carries a list of
reasons: the strategy reason (level, stop, target, R:R), the cost check,
the regime permission and confidence, the risk checks and the sizing line.
