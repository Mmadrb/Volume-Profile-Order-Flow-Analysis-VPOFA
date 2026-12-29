# VPOFA Architecture Decisions (ADR)

Status: **accepted**, 27 December 2026; ADR-011 and ADR-012 added 29 December 2026.
These decisions extend [ENGINE_CONTRACT.md](ENGINE_CONTRACT.md) and are
implemented by the data and API contracts in
[DATA_API_CONTRACTS.md](DATA_API_CONTRACTS.md).

In this build the **admin** is the owner account (role `owner`). A user
with role `admin` has the same rights. All other roles cannot approve.

| ID | Decision | Status |
|---|---|---|
| ADR-001 | Retire `ml_system.py` gradually through a compatibility wrapper. | accepted |
| ADR-002 | The Trading Runner is a separate process. | accepted |
| ADR-003 | The Execution Service is an independent service for exchange connectivity, orders and trade state. | accepted |
| ADR-004 | Learning Jobs run on a schedule, outside the trading loop. | accepted |
| ADR-005 | Only an admin can approve model promotion. | accepted |
| ADR-006 | First paper run: BTC/USDT and ETH/USDT at 1h and 4h (4 streams). | accepted |
| ADR-007 | Paper trading runs for at least 4 weeks. | accepted |
| ADR-008 | Promotion needs 30 closed trades per stream and 100 in total. Evaluation starts at 30 trades in total. | accepted |
| ADR-009 | ECE must be at most 0.05, and at most 0.02 above the current model. | accepted |
| ADR-010 | No live orders. Promotion is never automatic; live trading needs its own approval. | accepted |
| ADR-011 | Shadow Mode: the challenger arm runs next to the champion arm on the same forward bars, without orders. | accepted |
| ADR-012 | The Trading Runner saves a paper equity snapshot after every cycle. | accepted |

---

## ADR-001 — Retire `ml_system.py`, keep a compatibility wrapper

**Decision.** `ml_system.py` is retired. A small `ml_system.py` wrapper
remains for one migration period. Old names (`LiveInferenceEngine`,
`TradingSystem`, `RefitEngine`, `PaperTrader`) forward to the new modules
and emit a `DeprecationWarning`. No wrapper method uses Yahoo Finance,
places an order directly, or promotes a model.

**Why.** Old callers keep working while the legacy paths are removed. The
old file is not in this workspace, so the wrapper defines the old names on
top of the new engines.

**Consequences.** The wrapper has no logic of its own. Removing it later
does not change behavior.

---

## ADR-002 — Trading Runner as a separate process

**Decision.** `trading_runner.py` is a separate process. One cycle does:
1. get `MarketSnapshot` from the Data Engine;
2. get `RegimeContext` from the ML Engine;
3. run the strategy rule, cost check, risk limits and sizing;
4. send `TradeDecision` to the Execution Service;
5. read closed trades back and save `TradeOutcome`.

It supports `--once` (one cycle) and `--loop` (24/7 on bar close).

**Why.** A runner crash or restart must not touch the execution service or
the model files. The runner holds no secrets for live orders.

**Consequences.** The runner keeps its risk state in storage and the
execution service. A restart rebuilds state from saved outcomes and open
trades.

---

## ADR-003 — Execution Service as an independent service

**Decision.** `execution_service.py` remains an independent HTTP service.
It owns exchange connectivity, order life cycle, protective orders, hard
risk limits and paper/testnet trade state. It accepts an optional `stream`
tag so the four paper streams can each hold one position, even when two
streams use the same symbol.

**Why.** Hard limits must stay in one place, close to orders. The Trading
Runner can only ask; the service can reject or reduce.

**Consequences.** Without `stream`, the old one-position-per-symbol rule
stays. Live mode stays blocked.

---

## ADR-004 — Learning Jobs run on a schedule

**Decision.** `learning_jobs.py` runs as scheduled jobs, never inside the
Trading Runner loop. A job:
1. reads outcomes and decision records;
2. checks paper evidence (weeks, trades per stream, total trades);
3. trains and evaluates a challenger with purged walk-forward;
4. applies the promotion gates;
5. writes a `PromotionRequest` when all gates pass.

**Why.** Training is slow and must not delay an order. A crash in training
must not stop trading.

**Consequences.** Learning uses its own data snapshots and records data
versions with each result.

---

## ADR-005 — Promotion approval by admin only

**Decision.** Only an admin (owner account or role `admin`) can approve or
reject a promotion request. A promotion is reported to the `approvals`
table as action `deploy_production_model`. Activation
(`learning_jobs.activate_promotion`) checks the role and the approved
record, then sets the champion model and keeps the old model for rollback.

**Why.** The model must not promote itself. One clear accountable role is
enough for a small team.

---

## ADR-006 — First paper run: four streams

**Decision.** The first paper run has four streams:
`BTC/USDT 1h`, `BTC/USDT 4h`, `ETH/USDT 1h`, `ETH/USDT 4h`.
All streams share ONE paper account (10000 USD by default) and ONE account
risk state. There is ONE position cap for the whole account: **one open
position at a time** across all four streams (`StrategyRiskConfig.max_account_positions = 1`;
total open risk at most 2% of capital). `max_open_positions` is only a
read-only alias of that cap. The same symbol cannot be held in two streams
at once. No live orders are placed.

**Consequences.** The Execution Service must use the same single cap:
`VPOFA_EXEC_MAX_OPEN_POSITIONS=1`. Because one position can use the whole
account, set `VPOFA_EXEC_MAX_POSITION_USD=10000` and
`VPOFA_EXEC_MAX_RISK_USD=100` (risk per trade is 1% of 10000 USD = 100 USD;
the Execution Service rejects any order above its USD caps). The runner
prints a warning when an Execution limit is below the strategy setting.
The earlier four-slot values (`MAX_OPEN_POSITIONS=4`, `MAX_POSITION_USD=2600`,
`MAX_RISK_USD=50`) belonged to per-stream 2500 USD capital and are no
longer used. See the launch command in `DATA_API_CONTRACTS.md`.

---

## ADR-007 — Paper trading for at least 4 weeks

**Decision.** The paper run lasts at least 4 weeks before a promotion
decision. If the trade minimums (ADR-008) are not met by then, the run is
extended until they are met.

**Why.** Short windows do not cover enough market conditions. Trade counts
alone do not measure time in the market.

---

## ADR-008 — Trade minimums: evaluation vs promotion

**Decision.**

| Stage | Minimum |
|---|---|
| Start of initial evaluation | 30 closed trades in total |
| Model promotion | 30 closed trades in each of the four streams **and** 100 closed trades in total |
| Time | at least 4 weeks of paper trading for promotion |

If either promotion minimum is not met after 4 weeks, the paper run
continues and the promotion stays blocked.

**Why.** 30 trades are enough to look at results, but not enough to promote
a model. Per-stream minimums stop one busy stream from hiding weak results
in another.

---

## ADR-009 — ECE limits

**Decision.** A challenger passes the calibration gate only when:
- **absolute**: its out-of-sample ECE is at most **0.05**; and
- **relative**: its ECE is at most **0.02** above the current model's ECE.

ECE = expected calibration error = weighted average of |confidence −
accuracy| over probability bins. It is computed from the reliability table
returned by `regime_engine.regime_metrics`.

**Why.** A fixed 0.02 absolute cap is too tight. It depends on sample size
and on the bin method. The relative cap keeps the current model as the
reference.

---

## ADR-010 — Human control stays

**Decision.**
- No live orders in this build.
- No automatic promotion. The job stops at `awaiting_approval`.
- `enable_live_trading`, `connect_trading_account`, `place_real_money_order`
  and `change_production_rules` still need separate human approval.
- The regime model never sets size, stop, target or entry.

**Why.** The model may research and propose. A person decides what uses
real money.

---

## ADR-011 — Shadow Mode for a challenger model

**Decision.** A candidate model can run in Shadow Mode next to the
champion model on the same forward closed bars, without sending any order.
Each arm (champion, challenger) keeps its own simulated ledger in SQLite
(`shadow_trades`). Both arms use the same VP rule, the same risk config,
the same capital and the same cost model as paper: entry at the close of
the next bar with adverse entry slippage, fees on both legs, no exit
slippage, no funding; the entry bar is not marked; stop is checked before
the target. The trading rule stays fixed; the model only permits or
blocks.

Only an admin starts Shadow Mode for one candidate model
(`learning_jobs.py shadow <model_id> --by <name> --role admin`). Only one
model is in Shadow Mode at a time. Shadow Mode never changes the champion
and never sends an order. The `shadow_evidence` gate passes only with at
least 100 closed challenger shadow trades, at least 30 closed champion-arm
shadow trades, and higher net PnL and higher expectancy per trade for the
challenger after costs.

**Why.** Walk-forward regime metrics are not trading evidence. The
challenger must prove a forward, after-cost trading edge on the same bars
as the champion before an admin can approve it. If the regime filter adds
no value over the baseline, the evidence will show it and the filter can
be dropped.

---

## ADR-012 — Paper equity history

**Decision.** After every Trading Runner cycle the runner writes one row
to `equity_snapshots` (time, mode, equity, balance, realized and
unrealized PnL, open positions, open risk, model ID, execution equity).
The dashboard draws the continuous Paper Equity chart from these rows.

**Why.** A single current balance cannot show whether the paper run is
stable or degrading. A stored history makes the runner's real simulated
performance visible and comparable with the backtest and the shadow
comparison.
