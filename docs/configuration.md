# Configuration Reference

vpofa6 v7 is configured entirely via environment variables (loaded from `.env`
if present). Every setting has a safe default; only override what you need.

## Loading order

1. Built-in defaults (in `vpofa6/settings.py`)
2. `.env` file (if present in the working directory)
3. Actual environment variables (override `.env`)

Use `.env.example` as a template:
```bash
cp .env.example .env
```

## All settings

### Operating mode

| Env var                          | Default    | Values                           | Description                          |
|----------------------------------|------------|----------------------------------|--------------------------------------|
| `VPOFA6_MODE`                    | research   | research / paper / testnet / live | Operating mode                       |
| `VPOFA6_CONFIRM_LIVE_TRADING`    | no         | yes / no                         | Required for live mode (safety gate) |
| `VPOFA6_KILL_SWITCH`             | no         | yes / no                         | Manual kill switch (halts all trading) |

### Logging

| Env var                | Default | Values                        | Description                          |
|------------------------|---------|-------------------------------|--------------------------------------|
| `VPOFA6_LOG_LEVEL`     | INFO    | DEBUG / INFO / WARNING / ERROR| Log level                            |
| `VPOFA6_LOG_JSON`      | true    | true / false                  | Emit structured JSON logs            |
| `VPOFA6_LOG_DIR`       | ./vpofa6_logs | path                    | Audit log + app log directory        |

### Directories

| Env var                | Default                | Description                          |
|------------------------|------------------------|--------------------------------------|
| `VPOFA6_DATA_DIR`      | ./vpofa6_data          | Cached OHLCV + feature Parquet files |
| `VPOFA6_MODEL_DIR`     | ./vpofa6_models        | Champion + challenger model artifacts|
| `VPOFA6_PLAN_DIR`      | ./vpofa6_plans         | Daily trade plan CSV files           |
| `VPOFA6_LEDGER_PATH`   | ./vpofa6_data/fills.csv | Trade ledger (CSV)                  |

### Exchange

| Env var                | Default  | Values                          | Description                          |
|------------------------|----------|---------------------------------|--------------------------------------|
| `VPOFA6_EXCHANGE`      | binance  | binance / bybit / okx / kucoin  | Primary exchange                     |
| `VPOFA6_API_KEY`       | (empty)  | string                          | API key (trade-only, no withdrawal)  |
| `VPOFA6_API_SECRET`    | (empty)  | string                          | API secret                           |
| `VPOFA6_API_PASSPHRASE`| (empty)  | string                          | OKX passphrase                       |
| `VPOFA6_SUBACCOUNT_ID` | (empty)  | string                          | Subaccount ID (Bybit / OKX)          |

### Risk limits

| Env var                                    | Default  | Description                                    |
|--------------------------------------------|----------|------------------------------------------------|
| `VPOFA6_MAX_RISK_PER_TRADE`                | 0.01     | Max fraction of equity risked per trade (1%)   |
| `VPOFA6_MAX_GROSS_EXPOSURE`                | 2.0      | Max sum(|position|) / equity (200%)            |
| `VPOFA6_MAX_NET_BIAS`                      | 0.80     | Max |longs - shorts| / gross                  |
| `VPOFA6_MAX_VAR_95`                        | 0.03     | Max 1-day 95% historical VaR as equity fraction|
| `VPOFA6_DAILY_LOSS_LIMIT`                  | 0.02     | Daily realized loss → halt (2%)                |
| `VPOFA6_WEEKLY_LOSS_LIMIT`                 | 0.05     | Weekly realized loss → halt (5%)               |
| `VPOFA6_TRAILING_30D_DRAWDOWN_LIMIT`       | 0.10     | Trailing 30d drawdown → halt (10%)             |
| `VPOFA6_MAX_OPEN_POSITIONS`                | 10       | Max simultaneous open positions                |
| `VPOFA6_MAX_ORDER_NOTIONAL`                | 50,000   | Max notional per order (USD)                   |
| `VPOFA6_MAX_LEVERAGE`                      | 3.0      | Max position size as fraction of equity        |
| `VPOFA6_MAX_SPREAD`                        | 0.001    | Max acceptable spread (10 bps)                 |
| `VPOFA6_MAX_SLIPPAGE`                      | 0.002    | Max acceptable estimated slippage (20 bps)     |
| `VPOFA6_PER_SYMBOL_EXPOSURE_CAP`           | 0.30     | Max exposure per single symbol (30%)           |
| `VPOFA6_PER_CATEGORY_EXPOSURE_CAP`         | 0.60     | Max exposure per category (major/l1/defi/...)  |
| `VPOFA6_STALE_DATA_SECONDS`                | 60       | Signal invalidation threshold (60s)            |
| `VPOFA6_STALE_MODEL_HOURS`                 | 168      | Model age threshold (7 days)                   |

### Model security

| Env var                            | Default           | Description                              |
|------------------------------------|-------------------|------------------------------------------|
| `VPOFA6_TRUSTED_MODEL_DIR`         | ./vpofa6_models   | Directory containing trusted model files |
| `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD`   | no                | Bypass model verification (DEV ONLY)     |
| `VPOFA6_MODEL_SIGNING_KEY`         | (env, not in .env)| HMAC signing key for model manifests     |

> **NEVER** set `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes` in production.
> Set `VPOFA6_MODEL_SIGNING_KEY` to a random 32+ character string in your
> environment (NOT in `.env` — keep it out of any file).

### Alerts (all optional)

| Env var                            | Default | Description                          |
|------------------------------------|---------|--------------------------------------|
| `VPOFA6_TELEGRAM_BOT_TOKEN`        | (empty) | Telegram bot token for alerts        |
| `VPOFA6_TELEGRAM_CHAT_ID`          | (empty) | Telegram chat ID to send alerts to   |
| `VPOFA6_DISCORD_WEBHOOK_URL`       | (empty) | Discord webhook URL                  |
| `VPOFA6_SLACK_WEBHOOK_URL`         | (empty) | Slack incoming webhook URL           |
| `VPOFA6_SMTP_HOST`                 | (empty) | SMTP server hostname                 |
| `VPOFA6_SMTP_PORT`                 | 587     | SMTP server port                     |
| `VPOFA6_SMTP_USER`                 | (empty) | SMTP username                        |
| `VPOFA6_SMTP_PASSWORD`             | (empty) | SMTP password                        |
| `VPOFA6_ALERT_EMAIL_FROM`          | (empty) | From: address for email alerts       |
| `VPOFA6_ALERT_EMAIL_TO`            | (empty) | To: address for email alerts         |

### Metrics (Prometheus)

| Env var                    | Default | Description                              |
|----------------------------|---------|------------------------------------------|
| `VPOFA6_METRICS_PORT`      | 9090    | Port for Prometheus metrics endpoint     |
| `VPOFA6_METRICS_ENABLED`   | false   | Enable Prometheus metrics exporter       |

## Programmatic access

```python
from vpofa6.settings import get_settings, Settings

s = get_settings()
print(s.mode)               # OperatingMode.RESEARCH
print(s.exchange)           # "binance"
print(s.max_risk_per_trade) # 0.01

# Safe dict (secrets redacted) — for logging
print(s.safe_dict())

# Check if any alert channel is configured
print(s.has_alert_channel())

# Force re-read env vars (test helper)
from vpofa6.settings import reset_settings
reset_settings()
```

## Validation

The `Settings` model validates on construction:
- `mode` must be one of the enum values
- `exchange` must be in the supported set
- `max_risk_per_trade` must be in [0, 1]
- `max_gross_exposure` must be in [0, 20]
- etc.

For live mode specifically:
- `confirm_live_trading` must be True
- `api_key` must be non-empty
- `api_secret` must be non-empty

If validation fails, `Settings()` raises `ValidationError` with a clear message.

## Docker configuration

When running in Docker, set env vars in `docker-compose.yml` or via `-e`:

```yaml
services:
  vpofa6-paper:
    image: vpofa6:7.0.0
    environment:
      VPOFA6_MODE: paper
      VPOFA6_EXCHANGE: binance
      VPOFA6_LOG_LEVEL: INFO
    volumes:
      - ./vpofa6_data:/app/vpofa6_data
      - ./vpofa6_models:/app/vpofa6_models
```

For live mode, use `env_file: .env` to load secrets from `.env` (which is
in `.dockerignore` — never baked into the image).

## Secret hygiene

- **NEVER** commit `.env` to git (it's in `.gitignore`).
- **NEVER** put secrets in code or static config files.
- **NEVER** log secrets — the structlog processor redacts known secret fields,
  but be careful not to introduce new secret-bearing fields without adding
  them to `_REDACT_KEYS` in `observability/logging.py`.
- **DO** use a secrets manager (Vault, AWS Secrets Manager, etc.) for production.
- **DO** rotate API keys regularly.
- **DO** set IP whitelist on the exchange if available.
