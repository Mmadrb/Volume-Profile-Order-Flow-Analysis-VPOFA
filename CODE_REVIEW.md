# VPOFA ML v4.0 — Code Review and Real-Money Readiness

Date: 2026-12-25
Scope: `ml_pipeline.py` (2605 lines) and `ml_dashboard.py` (1747 lines), read in full.
This review reports only what is in the code and what I ran. No profit claim is made.

## Verdict: do NOT use this app for real-money trading yet

The project is a research and decision-support dashboard. It does **not** place orders,
does **not** connect to an exchange with API keys, and has no account, position or risk
enforcement layer. It also has methodological problems that make its own validation
results too optimistic (look-ahead leakage and a label/signal mismatch, see below).
The original backtest lost money on its own data (-12.67% in my earlier run), and the
new out-of-sample backtest has only 6 trades. That is not evidence of an edge.

Update v4.2: the look-ahead and label-mismatch defects are fixed, and login, saved
data, tests and a separate paper/testnet execution service are added (section 5).
After the fixes the out-of-sample BTC/USDT 1h backtest is negative (6 trades, -2.02%).
The verdict for real money is still NO.

Using it with real funds now can lose money. "Commercial" also brings legal duties
(licensing, risk disclosure, data/vendor terms). Get professional legal advice before
selling signals or managing money for others.

---

## 1. Fixed in this update (verified)

Each item was reproduced before the fix and re-tested after it.

| # | Defect | Fix |
|---|--------|-----|
| 1 | Default Candle History = 400 could never train: 5 folds x 50 test bars need about 565 candles. Button said only "Training failed." | Default is now 600. `purged_walk_forward_splits` rewritten: every test block has a real embargo gap and fills the available bars. Failure now shows the reason and the needed candle count (`TrainedModel.error`). |
| 2 | SHAP Pruning crashed with `ValueError: The truth value of a DataFrame is ambiguous` (`st.session_state.get("X_train_sample") or X.tail(300)`). | Explicit `None`/`empty` check in `ml_dashboard.py`. Tested in browser: training with SHAP pruning succeeds. |
| 3 | Fold regime was always `UNKNOWN`: `train_model` looked for a `close` column in the feature matrix. | `train_model(..., close_prices=...)` receives real closes; folds now report `TRENDING_UP`, `TRENDING_DOWN`, `RANGING`. |
| 4 | Research Log tab was always empty: `training_log` was never written. | Each successful training appends symbol, timeframe, label type, folds, features, accuracy, IC. |
| 5 | Meta-labeling crash: `apply_ml_filter` called `trained_model.predict_meta()`, which did not exist. Any signal with a meta model would raise `AttributeError`. | `TrainedModel.predict_meta()` added (features + primary probability -> meta probability). |
| 6 | Portfolio risk check was dead: signals had no `symbol`, so VaR, max-risk breach and correlation damping never ran. | Symbol is attached from the single price series; risk code resolves it. Test shows VaR/CVaR and total risk now computed. |
| 7 | Live features did not match training features: `vol_trend` window, RSI (15 vs 14 diffs), `trend_strength` (13 vs 14 diffs), `add_rate_proxy` (5 vs 6 bars), regime flags (detect_regime vs VP rule). | `engineer_features` aligned to `build_feature_matrix`. Parity check passes for all tested features. |
| 8 | Backtest was in-sample (final model scored bars it trained on), exit slippage was computed but never used, short entry slipped in the favourable direction, funding assumed 5-minute bars. | Backtest now uses walk-forward out-of-fold scores (`TrainedModel.oof_scores`) when present, exits fill at stop/TP minus adverse slippage, short entry slips against the trade, funding period follows the timeframe. The UI states whether scores are out-of-sample. |
| 9 | Drift monitor compared a `tp_hit` model with `sign(y_return)`; drift label used the mean of returns vs 0.5. | `monitor_drift(..., y_recent_label, label_type)` scores accuracy and label drift against the model's own label column. IC still uses forward returns. |
| 10 | Ensemble weights were all zero when every member had non-positive IC, forcing every score to 0. | Falls back to equal weights. |
| 11 | `IncrementalVP.update` never removed expired bar volume from the profile. | Expired bar is subtracted. |
| 12 | Models were saved in the shell's working directory; a model trained for another symbol/timeframe stayed active after switching. | Model directory is anchored to the project folder. Switching symbol/timeframe clears or reloads the matching model. |
| 13 | Exchange fallback was skipped for non-geo `ExchangeNotAvailable` errors. | Fallback loop now always tries the remaining exchanges. |
| 14 | The UI gave no warning that it is simulation-only. | Sidebar now says: "Simulation and decision support only. No live orders are sent." |

Verification: `.tools/verify_changes.py` = ALL PASS; both files compile; dashboard loads
with 0 exceptions (Streamlit AppTest); browser run: training at default 600 candles
(acc 0.670, IC 0.2186), SHAP-pruned retrain, evaluation regimes, research log, drift check
and out-of-sample backtest (6 trades, +4.70%, max drawdown 0.77%) all ran without errors.

---

## 2. Critical issues that remain (must fix before real money)

### C1. Look-ahead leakage in volume-profile features (high) — FIXED in v4.2
`build_feature_matrix` computes **one** volume profile (`vp`) from the whole window and
uses it for every historical bar: `dist_poc_pct`, `dist_vah_pct`, `dist_val_pct`,
`in_value_area`, `va_width_atr`, `nearest_hvn_dist_pct`, `nearest_hvz_dist_pct`,
`profile_shape_enc`, `va_position`, `regime_persistence`, and the regime flags. A bar in
the past therefore "knows" POC/VAH/VAL built from future bars. Cross-validation accuracy
(0.67) and IC (0.22) are inflated by this. The live path also builds VP from all loaded
bars (including the current one), which is a different object from what a training bar saw.
**Fix:** compute a rolling/expanding VP per bar from past bars only (the `IncrementalVP`
class is a start), use the same window live and in training (e.g. last 200 bars), then
re-validate everything.

### C2. Label direction is not the signal direction (high) — FIXED in v4.2
`generate_labels` decides LONG/SHORT with a CVD + MA20 + imbalance heuristic. Live
signals (`_generate_signals`) decide direction from the VP level (VAL -> LONG, VAH ->
SHORT, POC/HVN -> side of price). So "will TP hit" is learned for one trade rule and
used to filter a different trade rule. The model score does not directly measure the
success probability of the trade shown on the Live tab.
**Fix:** generate labels per candidate signal direction, or make the live signal use the
same direction rule as the labels. Backtest must use the same rule too.

### C3. Backtest still does not mirror live trading (high) — FIXED in v4.2 (basic)
- Entries use `LONG if score > 0.55 else SHORT`; because entry also requires
  `score >= min_ml_score` (0.55), the short branch is almost never used.
- It enters at the same bar close that produced the features; live you can only act on
  the next bar.
- Liquidation is a stub; funding/capital accounting is simplified.
- After the C1 fix the model must be re-evaluated; current results are not tradable.
**Fix:** share one signal function for Live and Backtest, execute at next bar open, add
fee/slippage on both legs, treat funding and margin properly, report trade-level
out-of-sample statistics with confidence intervals.

### C4. No execution layer, no persistence, no security (blocker) — PARTLY FIXED in v4.2
- Docstring claims an "Exchange execution module (limit order placement)" — it is not in
  the code. There are no API keys, no order placement, no fills, no reconciliation.
- Paper trades live only in `st.session_state`; a page reload loses them.
- No login, no roles, no audit log, no rate limits. Anyone with the URL can run training
  and read everything (this preview is public).
- Models are `joblib`/pickle files; loading a model file from an untrusted source runs
  arbitrary code.
**Fix before touching real funds:** authenticated app, persistent database + audit trail,
separate order-execution service with least-privilege API keys (no withdrawal), explicit
confirm step, hard loss limits and a kill switch, dry-run/testnet first, secrets in a
secret manager.

### C5. Feature groups that never affect the model (medium)
`lob_real` (7), `vpofa_gates` (8) and `multi_tf` (12) are set to NaN in
`build_feature_matrix` (comment: "NaN during training"). The model has 54 usable
features, not 81. Enabling Real LOB WebSocket or Building MTF data changes live feature
values but the trained model gives them no weight. Either implement them in the training
matrix or hide the switches.

### C6. Validation still has minor leakage (medium)
- Early stopping and Optuna evaluate on the test fold. Use a validation slice inside the
  training fold.
- The autoencoder is trained on all rows before the fold split.
- The final model is trained on all rows (correct for deployment, but then the in-sample
  path must never be used for evaluation — fixed by OOF backtest).

### C7. Drift monitor always recommends RETIRE after training (medium)
PSI on three collinear VP-distance features (`dist_poc_pct`, `dist_vah_pct`,
`dist_val_pct`) exceeds the hard-coded 0.50 "critical" level when comparing the recent
200 bars with the last 300 bars of the same series. Result: action RETIRE and the
"Incremental Refit" button never appears, so that path is untested in the UI.
**Fix:** compare against a non-overlapping reference window, raise evidence
requirements for RETIRE, or expose thresholds. Decide the policy with data, not guesses.

### C8. No automated tests or CI (medium) — FIXED in v4.2
There is no test suite. Add unit tests for features/labels/splits/backtest and a smoke
test for the dashboard; run them before every change.

### C9. Signals are very rare, paper path untested (medium)
Across BTC, ETH, SOL, XRP, DOGE, BNB on several timeframes the Live tab found no signal
because price was more than 1 ATR from every VP level. `Log Paper Trade`, `TP` and `SL`
buttons could not be exercised. Add a test mode with fixed data, or unit tests for the
paper-trade state machine.

---

## 3. Commercial roadmap (suggested order)

P0 — correctness before money
1. Fix C1 (per-bar VP), C2 (labels = live rule), C3 (shared signal engine, next-bar fills).
2. Re-run walk-forward evaluation and backtest; accept that the edge may be zero.
3. Add tests + CI (C8).

P1 — product safety
4. Add auth, audit log, persistence for trades/models (C4).
5. Build a separate execution service with paper/testnet mode, hard risk limits, kill
   switch, alerts; never store withdrawal-enabled keys.
6. Fix drift policy (C7) and real LOB/MTF training features or hide them (C5).

P2 — commercial
7. Legal review (license, terms, disclaimers), privacy, billing if you sell access.
8. Monitoring (Prometheus is a stub), logging, backups, incident process.
9. Only after months of stable out-of-sample/paper results, start with very small size.

## 4. Honest expectation
Machine-learning signals with costs on 1h crypto data often have no positive edge. The
existing evidence here is weak: one in-sample loss and one 6-trade out-of-sample gain.
Do not promise returns. Build the validation and risk machinery first; let the results
decide whether the product has value.

---

## 5. v4.2 update — what changed and what was verified

### 5.1 C1 fixed: volume profile uses past bars only
- New shared VP engine in `ml_pipeline.py`: `compute_vp()`, `compute_vp_at()`,
  `_vp_arrays_at()`. One implementation is used by the Live tab,
  `build_feature_matrix`, `generate_labels` and `run_backtest`.
- `MLConfig.vp_window_bars = 200`. Bar i uses bars `[i-199 .. i]` (or fewer at the
  start). No future bar reaches a feature row.
- The Live tab calls `compute_vp(df, max_bars=vp_window_bars)`, so the last row of the
  training matrix and the live feature vector are identical (parity test checks 22
  features, including all VP features and regime flags).
- Test: changing the last 40 bars (price x1.4, volume x3) leaves every earlier feature
  row and label unchanged.

### 5.2 C2 fixed: one signal rule for labels, backtest and Live
- `generate_vp_signals(price, vp, atr)` moved from the dashboard into `ml_pipeline.py`.
  It is the only VP signal rule.
- `generate_labels` now builds a VP per bar and calls `generate_vp_signals`:
  - If a signal exists at bar i, the label uses the signal with the best R:R:
    same direction, same stop, same target as the Live tab.
  - If no signal exists, direction is LONG when close > POC and SHORT otherwise
    (the POC/HVN rule), with the 1.5/2.5 ATR distances (the live fallback target).
  - `y_tp_hit = 1` when the target is hit before the stop within `label_horizon`
    bars. The stop is checked first (conservative), and slippage is adverse.
- The CVD + MA20 + imbalance direction heuristic was removed.

### 5.3 C3 fixed (basic): backtest mirrors the Live rule
- `run_backtest` uses `generate_vp_signals` on a past-only VP per bar, filters with
  the ML score (`>= min_ml_score`), and enters at the OPEN of the next bar.
- Stop and target are the live signal levels; slippage is adverse; commission is
  charged on entry and exit; funding is charged every N bars by timeframe; one
  position at a time; a price gap beyond stop/target skips the entry.
- Sharpe is annualised with the bars-per-year of the timeframe (not 252 for all).
- Still simplified: liquidation is a capital stop, funding is a flat cost, and there
  are no confidence intervals yet.

### 5.4 C8 fixed: tests and CI
- `tests/` with 22 pytest tests:
  - `test_pipeline.py`: splits, no look-ahead, live/training parity, label rule,
    training + backtest mirror checks, small-data error message.
  - `test_storage.py`: users, login, lockout, paper trades, training runs, audit.
  - `test_execution_service.py`: HTTP API and every hard risk limit.
  - `test_dashboard_auth.py`: first-run setup form and sign-in form (Streamlit AppTest).
- `.github/workflows/vpofa-tests.yml` runs the tests on push and pull request.
- Run locally: `.venv/bin/python -m pytest "VPOFA v4.0/tests" -q` (22 passed).

### 5.5 C4 partly fixed: login, saved data, execution service
- `storage.py` (SQLite, default `data/vpofa.db`, override with `VPOFA_DB_PATH`):
  - Users with salted PBKDF2-SHA256 hashes (200,000 iterations), min 8-char password,
    login lockout after 10 failures in 15 minutes.
  - First-run setup: when no user exists, the dashboard asks to create the owner
    account. Later visits show the sign-in form.
  - Paper trades and training runs are saved per user, so they survive a page reload.
  - Audit log for user creation, logins, paper trades and training runs.
- `execution_service.py`: a separate process (default `127.0.0.1:8787`) with its own
  SQLite database. Paper mode by default; testnet mode needs
  `VPOFA_EXEC_APPROVE_TESTNET=YES` and sandbox API keys. There is NO live mode.
  - Every order needs a stop-loss on the correct side.
  - Hard limits: max risk per trade ($50), max position notional ($500), max open
    positions (1), daily realized loss limit ($100), price deviation vs reference
    (1%), symbol allow list, orders per minute (6).
  - Kill switch (`POST /kill`) blocks new orders; `POST /unlock` needs
    `VPOFA_EXEC_ADMIN_TOKEN`.
  - Token auth (`X-Auth-Token`); if `VPOFA_EXEC_TOKEN` is not set, a random token is
    written to `data/execution_token.txt` (mode 600).
  - `POST /mark` closes paper positions when the price crosses stop/target.
  - Optional: if `VPOFA_EXEC_URL` and `VPOFA_EXEC_TOKEN` are set for the dashboard,
    each open paper trade gets a "Send to execution service" button.
- Verified: the service was started as a real process; order validation, fill,
  stop-loss close, equity update, kill switch and unlock all worked over HTTP.
  The testnet path could not be tested here (no exchange keys, no network to a
  testnet). The dashboard paper-trade button path was not exercised in the browser
  because no Live signal appeared at the current price; storage is covered by tests.

### 5.6 New out-of-sample result after the fixes (BTC/USDT 1h, 600 candles)
- Walk-forward training: accuracy 0.561, IC -0.0688 (5 folds). The earlier 0.67 /
  0.22 was inflated by look-ahead leakage.
- Backtest with out-of-fold scores and the Live rule: 6 trades, win rate 16.7%,
  P&L -2.02%, max drawdown 2.32%, Sharpe -4.09. Commission $59.44, slippage $7.44,
  funding $1.98.
- Conclusion: on this data the strategy has no positive edge after costs. Do not
  present it as profitable. The same is likely on other symbols and timeframes until
  measured.

### 5.7 Still open before real money
- C5 (unused feature groups), C6 (early stopping / Optuna still see the test fold),
  C7 (drift check still recommends RETIRE on collinear VP features), C9 (live signals
  rare at the current price).
- Secrets: API keys must come from a secret manager, never from files or chat. Never
  use withdrawal-enabled keys. Start on testnet only after months of stable paper
  results.
- Legal: terms, risk disclosure, license review of the original code, data vendor
  terms, privacy for user data.

### 5.8 How to run
```bash
# tests
.venv/bin/python -m pytest "VPOFA v4.0/tests" -q

# dashboard (first visit: create the owner account)
.venv/bin/python -m streamlit run "VPOFA v4.0/ml_dashboard.py"

# execution service (paper mode, separate terminal)
.venv/bin/python "VPOFA v4.0/execution_service.py"
# token: VPOFA_EXEC_TOKEN or data/execution_token.txt
```
