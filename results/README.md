# Research results

Experiment outputs are stored in the SQLite experiment registry
(`data/vpofa.db`, table `experiments`) by `research_engine.run_research_experiment`
and `research_agent`. Each record holds the data version, config snapshot,
costs, arm metrics, regime metrics, trade logs and report.

To export one experiment to JSON and Markdown:

```python
import json, storage
rec = storage.get_experiment("exp-...")
res = json.loads(rec["results_json"])
open(f"results/{rec['experiment_id']}.json", "w").write(rec["results_json"])
open(f"results/{rec['experiment_id']}.md", "w").write(res.get("report", ""))
```

Real research results are not shipped with the code. The included frozen
sample under `data/binance/frozen/um/` has 360 bars per coin and is too
short for a 5-fold walk-forward claim. Download longer history with
`fetch_binance_data.py` before any research run.

## Shipped result files

### `baseline_real_data.json` (short sample, 2 months)

Baseline VP rule without ML on 360 bars per symbol (BTC/USDT and ETH/USDT
4h, 2024-01-01..2024-02-29). Negative after costs on both symbols.
Superseded by the longer run below.

### `baseline_multi_year.json` (5 years, 4 datasets)

Produced by `run_baseline_backtest.py` on frozen Binance USDT-M data
2021-01-01..2026-11-30 (data downloaded with `fetch_binance_data.py`,
zip checksums verified, zero missing bars). Baseline = VP rule without ML:
signal at bar close, entry at next bar close, entry bar not marked, stop
before target, one position at a time, costs 0.00% / 0.14% / 0.30% round
trip with flat funding. 10,000 USD initial capital per dataset.

| Dataset | Bars | Trades (0 / 0.14 / 0.30%) | Net return (0 / 0.14 / 0.30%) |
|---|---|---|---|
| BTC/USDT 4h | 12,960 | 158 / 150 / 77 | -20.18% / -20.46% / -20.77% |
| BTC/USDT 1h | 51,840 | 2,334 / 231 / 209 | +100.30% / -5.27% / -14.92% |
| ETH/USDT 4h | 12,960 | 93 / 91 / 89 | -8.28% / -9.56% / -11.36% |
| ETH/USDT 1h | 51,840 | 371 / 74 / 69 | +11.47% / -15.37% / -14.91% |

Reading: the baseline rule has no proven edge after realistic costs. At
zero cost the 1h datasets are positive, but the 0.14% and 0.30% levels turn
them negative, and the 4h datasets are negative at every cost level. Every
5-year run reaches the 20% drawdown halt. Do not assume the baseline is
profitable before training ML; first decide whether the VP rule itself
should change. The cost-dependent trade counts come from the
`min_reward_cost_ratio=3` filter: higher costs reject more signals.
