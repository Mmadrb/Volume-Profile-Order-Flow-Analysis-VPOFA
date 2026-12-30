# Arm comparison, 4h, 2026-12-27T08:00:50+00:00

- BTCUSDT: 8580 bars, 2023-01-01 00:00:00 to 2026-11-30 20:00:00, data 6fcda5ed0183
- ETHUSDT: 8580 bars, 2023-01-01 00:00:00 to 2026-11-30 20:00:00, data a7f4111a6043

Round-trip cost 0.30%. Net % is per trade, on notional, after fees, slippage and flat funding.

| Arm | Trades | Win rate | Net % per trade | 95% CI | R | Profit factor | Verdict |
|---|---|---|---|---|---|---|---|
| A | 76 | 35.5% | -0.222 | [-0.672, +0.326] | -0.165 | 0.815 | not enough data (76 trades, need 100) |

## By asset

| Arm | Asset | Trades | per 1,000 bars | Net % | Return % | Max DD % | Model IC | Signals / bars scanned | Rejects |
|---|---|---|---|---|---|---|---|---|---|
| A | BTCUSDT | 17 | 2.1 | +0.149 | +1.19 | 1.84 | -0.011 | 3032 / 8161 | ml_score_low 3015 |
| A | ETHUSDT | 59 | 7.1 | -0.328 | -9.64 | 13.24 | -0.023 | 3270 / 7926 | ml_score_low 3211 |

## Halves and cost sensitivity (net % per trade)

| Arm | First half | Second half | Cost 0.20% | Cost 0.30% | Cost 0.50% |
|---|---|---|---|---|---|
| A | +0.291 (n=23) | -0.444 (n=53) | -0.122 (n=76) | -0.222 (n=76) | -0.421 (n=76) |
